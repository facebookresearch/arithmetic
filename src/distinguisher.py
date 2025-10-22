from logging import getLogger
import numpy as np
import torch
import os
import pickle
import math

from src.dataset import data_gen
from src.utils import to_angle


logger = getLogger()


def mod_diff(f_x, f_x_i, Q):
    assert f_x.shape == f_x_i.shape
    diff = torch.abs(f_x - f_x_i)
    diff = torch.minimum(diff, Q - diff)
    return diff.sum(dim=-1).view(-1, 1)


class Distinguisher:
    def __init__(self, params, trainer):
        self.params = params
        self.model = trainer.model
        self.results = {}

    def inference(self, x, s_k, y=None):
        # Get integer preds and loss from model
        self.model.eval()
        output, _, loss, _, embeddings = self.model(x, s_k, y)
        if self.params.loss_type == "CE":
            preds = output.argmax(dim=-1)
        else:
            preds = (torch.round(to_angle(output) * self.params.Q / (2 * torch.pi))) % self.params.Q
        print(preds / self.params.Q)
        return preds, loss, embeddings

    def get_inputs(self, x):
        # Prepare the random values to add to each coordinate of A. The first half in
        # (0.3q, 0.4q), the second half in (0.6q, 0.7q)
        add_rand = torch.randint(low=3 * self.params.Q // 10, high=2 * self.params.Q // 5, size=(x.shape[0] // 2,), dtype=torch.int64)
        add_rand = torch.concat((add_rand, -add_rand)).to(device=f"cuda:{self.params.rank}")

        for i in range(self.params.N):
            xi = x.clone().to(device=f"cuda:{self.params.rank}")
            xi[:, i] = (xi[:, i] + add_rand) % self.params.Q
            yield xi

    def compute_outputs(self, x, s_k, f_x, f_xi):
        current_f_x, _, _ = self.inference(x, s_k)
        current_f_xi = []
        for xi in self.get_inputs(x):
            preds, _, _ = self.inference(xi, s_k)
            current_f_xi.append(preds)

        if f_x is None:
            f_x = current_f_x
        else:
            f_x = torch.cat([f_x, current_f_x], dim=-1)
        if f_xi is None:
            f_xi = current_f_xi
        else:
            for i in range(len(f_xi)):
                f_xi[i] = torch.cat([f_xi[i], current_f_xi[i]], dim=-1)
        return f_x, f_xi

    def std_secret(self, guess):
        # Calculate std of a secret guess
        guess = np.array(guess).astype(int)
        err_pred_all = []
        for x, _, _, y in data_gen(self.params, train_eval_test_type="orig"):
            x = x.numpy()
            y = y.numpy()
            err_pred = (x @ guess - y) % self.params.Q
            err_pred[err_pred > self.params.Q // 2] -= self.params.Q
            err_pred_all.extend(err_pred)
        return np.std(err_pred_all).item()

    def process_scores(self, binary_model_scores, scores, prev_result):
        indices = self.params.cruel_indices
        hamming = self.params.hamming_weight_cruel

        secret_indices = np.flatnonzero(self.params.secret.astype(bool) & indices)
        idx = np.flatnonzero(indices)

        sorted_idx = idx[np.argsort(-binary_model_scores[idx])]
        pos_array = np.full(len(binary_model_scores), -1)
        pos_array[sorted_idx] = np.arange(len(sorted_idx))
        most_challenging = secret_indices[np.flatnonzero(binary_model_scores[secret_indices] == np.min(binary_model_scores[secret_indices]))[-1]]
        relative_pos_lowest = pos_array[most_challenging] - hamming + 1
        scores[f"cruel_scores_lowest_pos"] = int(relative_pos_lowest)
        scores[f"cruel_scores_right_pos"] = int((pos_array[secret_indices] < hamming).sum())
        # this is the code to calculate the number of attempts to recover the secret, ASSUMING THE COOL REGION CAN BE RECOVERED WITH STEPWISE REGRESSION
        seq = np.sort(pos_array[secret_indices])
        scores[f"attempts_scores"] = sum(math.comb(s_i, i + 1) for i, s_i in enumerate(seq)) + 1

        # standard attack
        sorted_score = sorted(enumerate(binary_model_scores), key=lambda i: i[1], reverse=True)
        scores[f"binary_model_scores"] = binary_model_scores
        standard_guess = np.zeros(self.params.N)
        for i, _ in sorted_score[: self.params.hamming_weight_cruel if "no_cool" in self.params.b_type else self.params.hamming_weight]:
            standard_guess[i] = 1

        standard_bit_recovered = len(np.intersect1d(np.where(self.params.secret), np.where(standard_guess)))

        if self.std_secret(standard_guess) < 2 * self.params.sigma:
            standard_secret_recovered = True
        else:
            standard_secret_recovered = False

        scores[f"standard_recovered"] = standard_secret_recovered
        scores[f"standard_num_bits_recovered"] = standard_bit_recovered
        if prev_result.get(f"standard_recovered_epoch", -1) != -1:
            scores[f"standard_recovered_epoch"] = prev_result[f"standard_recovered_epoch"]
        else:
            scores[f"standard_recovered_epoch"] = scores["epoch"] if standard_secret_recovered else -1

    def recover(self, scores, prev_result):
        f_x, f_xi = None, None
        for x, s_k, _, _ in data_gen(self.params, train_eval_test_type="test"):
            x, s_k = x.to(device=f"cuda:{self.params.rank}"), s_k.to(device=f"cuda:{self.params.rank}")
            f_x, f_xi = self.compute_outputs(x, s_k, f_x, f_xi)
        binary_model_scores = torch.cat([mod_diff(f_x, f_x_i, Q=self.params.Q) for f_x_i in f_xi]).view(-1)
        if getattr(self.params, "secret_type", "binary") == "ternary":
            binary_model_scores = binary_model_scores.abs()

        self.process_scores(binary_model_scores.numpy(force=True), scores, prev_result)

    def evaluate(self, scores):
        all_loss, all_acc = None, None
        all_frequencies, all_norms = None, None
        for x, s_k, _, y in data_gen(self.params, train_eval_test_type="test"):
            x, s_k, y = x.to(device=f"cuda:{self.params.rank}"), s_k.to(device=f"cuda:{self.params.rank}"), y.to(device=f"cuda:{self.params.rank}")
            pred_int, loss, embeddings = self.inference(x, s_k, y)
            # TODO: modify definition of accuracy (threshold MSE?)
            acc = (pred_int == y).float()
            argmaxes = torch.argmax(embeddings, dim=-2)
            argmaxes = argmaxes.reshape(1, -1).cpu().numpy()
            frequencies = np.array([np.bincount(row, minlength=self.params.N) for row in argmaxes])
            norms = torch.linalg.norm(embeddings.mean(dim=-3), dim=-1).cpu().numpy()
            if all_loss is None and all_acc is None and all_frequencies is None and all_norms is None:
                all_loss = loss
                all_acc = acc
                all_frequencies = frequencies
                all_norms = norms
            else:
                all_loss = torch.cat([all_loss, loss], dim=-1)
                all_acc = torch.cat([all_acc, acc], dim=-1)
                all_frequencies = np.concatenate((all_frequencies, frequencies))
                all_norms = np.concatenate((all_norms, norms))

        all_loss = all_loss.mean(dim=-1)
        all_acc = all_acc.mean(dim=-1)
        # all_frequencies = np.sum(all_frequencies, axis=-1)
        # all_norms = np.mean(all_norms, axis=-1)

        scores[f"test_loss"] = all_loss.item()
        scores[f"test_acc"] = all_acc.item()
        scores[f"test_emb_argmax"] = all_frequencies
        scores[f"test_emb_norm"] = all_norms

    def run_all_evals(self, epoch):
        if os.path.isfile(os.path.join(self.params.output_dir, f"results_{self.params.rank}.pkl")):
            with open(os.path.join(self.params.output_dir, f"results_{self.params.rank}.pkl"), "rb") as file:
                previous_results = pickle.load(file)
        else:
            previous_results = {}

        if len(previous_results) > 0:
            prev_result = previous_results[max(previous_results.keys())]
        else:
            prev_result = {}

        scores = {}
        scores["epoch"] = epoch
        with torch.no_grad():
            self.evaluate(scores)
            self.recover(scores, prev_result)

        previous_results[epoch] = scores
        with open(os.path.join(self.params.output_dir, f"results_{self.params.rank}.pkl"), "wb") as file:
            pickle.dump(previous_results, file)
        logger.warning(
            {k: v for k, v in scores.items() if k == "epoch" or k.startswith("cruel_") or k.startswith("attempts_") or k.startswith("standard_")}
        )
        logger.info(f"============ Ending epoch {epoch} ============")
        self.results = previous_results
