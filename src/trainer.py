import os
from logging import getLogger
import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
import getpass

from src.optim import get_optimizer
from src.utils import move_file_to_s3, move_file_from_s3
from src.dataset import data_gen

logger = getLogger()


class Trainer:
    def __init__(self, model, params):
        self.model = model
        self.params = params

        reloaded = self.reload_checkpoint()

        if reloaded:
            self.reload_model()

        self.optimizer = get_optimizer(self.model.parameters(), self.params)
        self.scaler = None
        if self.params.amp:
            self.scaler = torch.amp.GradScaler("cuda", enabled=(self.params.dtype == torch.float16))
        if reloaded:
            self.reload_optimizer_scaler()

        self.epoch = 0
        self.n_total_iter = 0
        self.keep_doing = True
        if reloaded:
            self.reload_stats()

        if reloaded:
            del self.data

        self.stats = {}
        self.stats["loss"] = []
        if self.params.amp:
            self.stats["scaler"] = []

        self.dataset = data_gen(self.params, train_eval_test_type="train")

        self.memory_usage = None

    def optimize(self, loss):
        # TODO: is this enough for the NaN?
        if (loss != loss).data.any():
            logger.warning("NaN detected")
            self.keep_doing = False
            return

        if not self.params.amp:
            self.optimizer.zero_grad()
            loss.backward()
            if self.params.clip_grad_norm > 0:
                clip_grad_norm_(self.model.parameters(), self.params.clip_grad_norm)
            self.optimizer.step()
        else:
            self.scaler.scale(loss).backward()
            if self.params.clip_grad_norm > 0:
                self.scaler.unscale_(self.optimizer)
                clip_grad_norm_(self.model.parameters(), self.params.clip_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.stats["scaler"].append(self.scaler.get_scale())
            self.optimizer.zero_grad()

        if self.memory_usage is None:
            self.memory_usage = torch.cuda.mem_get_info()
            logger.info(f"The current memory usage is {self.memory_usage[0] / 2**30} GB, the total memory usage is {self.memory_usage[1] / 2**30} GB")

    def save_checkpoint(self):
        name = f"checkpoint_{self.params.rank}.pth"
        path = os.path.join(self.params.output_dir, name)
        logger.info("Saving %s to %s" % (name, path))

        data = {
            "epoch": self.epoch,
            "n_total_iter": self.n_total_iter,
            "keep_doing": self.keep_doing,
            "params": {k: v for k, v in self.params.__dict__.items()},
        }

        data["model"] = self.model.state_dict()
        data["optimizer"] = self.optimizer.state_dict()
        if self.scaler is not None:
            data["scaler"] = self.scaler.state_dict()

        torch.save(data, path)
        moved_file = path
        if self.params.use_s3:
            moved_file = move_file_to_s3(path)
            os.remove(path)

        paths = {f"checkpoint_path_{self.params.rank}": moved_file}
        torch.save(paths, os.path.join(self.params.output_dir, f"checkpoint_path_{self.params.rank}.pth"))

    def reload_checkpoint(self):
        original_username = None
        # here the file either exists (requeue) or trained from scratch
        checkpoint_path_txt = os.path.join(self.params.output_dir, f"checkpoint_path_{self.params.rank}.pth")
        if os.path.isfile(checkpoint_path_txt):
            paths = torch.load(checkpoint_path_txt, map_location="cpu", weights_only=False)
        else:
            return False

        if os.path.isfile(paths[f"checkpoint_path_{self.params.rank}"]):
            new_file = paths[f"checkpoint_path_{self.params.rank}"]
        else:
            new_file = move_file_from_s3(
                paths[f"checkpoint_path_{self.params.rank}"], original_username=original_username, current_username=getpass.getuser()
            )

        logger.warning(f"Reloading checkpoint from {new_file}")
        self.data = torch.load(new_file, map_location="cpu", weights_only=False)

        if self.params.use_s3:
            os.remove(new_file)
        return True

    def reload_model(self):
        self.model.load_state_dict(self.data["model"], strict=False)

    def reload_optimizer_scaler(self):
        logger.warning("Reloading checkpoint optimizer")
        self.optimizer.load_state_dict(self.data["optimizer"])
        if self.params.amp:
            logger.warning("Reloading gradient scaler")
            self.scaler.load_state_dict(self.data["scaler"])
        else:
            assert self.scaler is None and "scaler" not in self.data

    def reload_stats(self):
        self.epoch = self.data["epoch"] + 1
        self.n_total_iter = self.data["n_total_iter"]
        self.keep_doing = self.data["keep_doing"]

    def end_epoch(self):
        if self.params.logging_saving:
            self.save_checkpoint()
        self.epoch += 1

    def train_epoch(self):
        self.model.train()

        self.dataset.dataset.epoch = self.epoch
        steps = 0

        while self.keep_doing:
            for x, s_k, distribution, y in self.dataset:
                x, s_k, distribution, y = (
                    x.to(device=f"cuda:{self.params.rank}"),
                    s_k.to(device=f"cuda:{self.params.rank}"),
                    distribution.to(device=f"cuda:{self.params.rank}"),
                    y.to(device=f"cuda:{self.params.rank}"),
                )
                with torch.amp.autocast("cuda", enabled=self.params.amp):
                    _, loss, _, _, _ = self.model(x, s_k, y)

                loss = loss.mean()

                self.stats[f"loss"].append(loss.item())

                self.optimize(loss)

                self.n_total_iter += 1
                if self.n_total_iter % self.params.log_every == 0:
                    s_iter = "%7i - " % self.n_total_iter
                    s_stat = " || ".join(
                        [
                            "{}: {:7.4f}".format(k.upper().replace("_", "-"), np.mean(v))
                            for k, v in self.stats.items()
                            if type(v) is list and len(v) > 0
                        ]
                    )

                    for k in self.stats.keys():
                        if type(self.stats[k]) is list:
                            del self.stats[k][:]

                    s_lr = (" || LR: ") + " / ".join("{:.4e}".format(group["lr"]) for group in self.optimizer.param_groups)

                    logger.info(s_iter + s_stat + s_lr)

                steps += 1
                if not self.keep_doing:
                    return
                if steps >= self.params.steps_per_epoch:
                    return
