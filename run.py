import argparse
import os
import uuid
from pathlib import Path
import getpass
import torch
import main
from src.utils import get_cluster_name, get_base_folder, bool_flag

import submitit
import json
import itertools
import copy
import shutil
import subprocess
import time


def gpu_parse_args():
    parser = argparse.ArgumentParser("")
    parser.add_argument("--ngpus", default=1, type=int, help="Number of gpus to request on each node")
    parser.add_argument("--ncpus", default=1, type=int, help="Number of cpus to request on each node")
    parser.add_argument("--nodes", default=1, type=int, help="Number of nodes to request")
    parser.add_argument("--sweep", default=None, type=str, help="JSON file to perform sweep")
    parser.add_argument("--exp_name", default=None, type=str, help="folder name for the experiment")
    parser.add_argument("--dry_run", default=False, type=bool_flag, help="dry run to check the number of experiments")
    return parser.parse_args()


def get_init_file(shared_folder):
    os.makedirs(str(shared_folder), exist_ok=True)
    while True:
        init_file = shared_folder / f"{uuid.uuid4().hex}_init"
        if not init_file.exists():
            break
    return init_file


def copy_dir(input_dir, output_dir):
    assert os.path.isdir(input_dir)
    assert os.path.isdir(output_dir)
    rsync_cmd = (
        f"rsync -ar --copy-links "
        f"--exclude='.git/' "
        f"--exclude __pycache__ "
        f"--exclude .ipynb_checkpoints "
        f"--exclude '*.pth' "
        f"--exclude '*.txt' "
        f"--exclude '*.h5' "
        f"--exclude .gitignore "
        f"--exclude '.mypy_cache/' "
        f"{input_dir}/ {output_dir}"
    )
    subprocess.call([rsync_cmd], shell=True)


def parse_json(grid):
    subsweep_keys = [k for k in grid.keys() if k.startswith("SUBSWEEP")]
    if len(subsweep_keys) > 0:
        commands = []
        subsweep_grids = itertools.product(*[grid[k].values() for k in subsweep_keys])
        for k in subsweep_keys:
            del grid[k]
        for subsweep in subsweep_grids:
            new_grid = copy.deepcopy(grid)
            for v1 in subsweep:
                for k2, v2 in v1.items():
                    new_grid[k2] = v2
            commands.extend(parse_json(new_grid))
        return commands

    perms = list(itertools.product(*grid.values()))
    commands = []

    for p in perms:
        argstr = ""
        grid_params = {}
        swept_params = {}
        for i, k in enumerate(grid.keys()):
            if p[i] is None:  # to avoid setting optional parameters
                continue
            grid_params[k] = p[i]
            if len(grid[k]) > 1:
                swept_params[k] = p[i]
            if isinstance(p[i], (bool, int, float)):
                v = str(p[i])
            elif type(p[i]) is list or type(p[i]) is dict:
                v = f"'{json.dumps(p[i])}'"
            else:
                assert '"' not in p[i]
                v = f"{p[i]}"
            argstr += f" --{str(k)} {v}"
        commands.append((grid_params, swept_params, argstr))
    return commands


def sweep(sweep_file):
    with open(sweep_file, "r") as f:
        if sweep_file.endswith(".json"):
            grid = json.loads(f.read())
    sweep_commands = parse_json(grid)
    return sweep_commands


class Submitter(object):
    def __init__(self, params):
        self.params = params
        assert self.params.sweep is not None, "Add --sweep with the file name"
        assert self.params.exp_name is not None, "Add --exp_name with the experiment name"
        self.initialize_executor()

    def initialize_executor(self):
        self.date = time.strftime("%Y_%m_%d_%H_%M_%S")
        folder = get_base_folder(f"{self.params.exp_name}/{self.date}")
        os.makedirs(folder)
        copy_dir(self.params.old_folder, str(folder))
        os.chdir(folder)
        self.job_dir = folder / "%j"

        self.executor = submitit.AutoExecutor(folder=self.job_dir, slurm_max_num_timeout=30)

        kwargs = {}
        exclude = ""
        cluster = get_cluster_name()
        if cluster == "fair":
            partition = "learnlab,learnfair,scavenge"
        else:
            partition = "learn"
        if cluster == "fair":
            kwargs["slurm_constraint"] = ""
            exclude = ""
        elif cluster == "aws":
            exclude = ""
            kwargs["slurm_account"] = "ai4crypto"
            kwargs["slurm_qos"] = "lowest"
        self.cluster = cluster

        self.executor.update_parameters(
            name=self.params.exp_name,
            mem_gb=80 * self.params.ngpus,
            gpus_per_node=self.params.ngpus,
            tasks_per_node=self.params.ngpus,
            cpus_per_task=self.params.ncpus,
            nodes=self.params.nodes,
            timeout_min=72 * 60,
            slurm_partition=partition,
            slurm_signal_delay_s=120,
            slurm_exclude=exclude,
            **kwargs,
        )  # max is 60 * 72


class Trainer(object):
    def __init__(self, exp_name, parameter, grid_params, swept_params, sweep_file, date):
        self.exp_name = exp_name
        self.parameter = parameter
        self.grid_params = grid_params
        self.swept_params = swept_params
        self.sweep_file = sweep_file
        self.date = date

        # train scenario
        # TODO: please add the fp and bf for AWS
        parser = main.get_scratch_parser(parameter.split())
        self.params, _ = parser.parse_known_args(parameter.split())

        if self.params.amp:
            self.params.dtype = torch.float16 if get_cluster_name() == "fair" else torch.bfloat16
        else:
            self.params.dtype = torch.float32

        assert not self.params.reduced or os.path.isdir(self.params.data_folder)

        self.params.output_dir = get_base_folder(f"{self.exp_name}/{self.date}") / "%j"
        self.params.use_s3 = True if getpass.getuser() in ["albealfa", "eshika"] else False

    def __call__(self):
        self._setup_gpu_args()
        main.main(self.params)

    def checkpoint(self):
        self.params.dist_url = get_init_file(get_base_folder(f"{self.exp_name}/{self.date}")).as_uri()
        self.params.auto_resume = True
        print("Requeuing ", self.params)
        empty_trainer = type(self)(self.exp_name, self.parameter, self.grid_params, self.swept_params, self.sweep_file, self.date)
        return submitit.helpers.DelayedSubmission(empty_trainer)

    def _setup_gpu_args(self):
        job_env = submitit.JobEnvironment()
        self.params.output_dir = Path(str(self.params.output_dir).replace("%j", str(job_env.job_id)))
        self.params.gpu = job_env.local_rank
        self.params.rank = job_env.global_rank
        self.params.world_size = job_env.num_tasks
        print(f"Process group: {job_env.num_tasks} tasks, rank: {job_env.global_rank}")
        print(f"__grid_params__: {self.grid_params}")
        print(f"__swept_params__: {self.swept_params}")

        if "_" in job_env.job_id:
            unified_repo = "_".join(str(self.params.output_dir).split("_")[:-1])
        else:
            unified_repo = self.params.output_dir

        if not os.path.isfile(os.path.join(unified_repo, "SWEEP.json")):
            shutil.copyfile(src=self.sweep_file, dst=os.path.join(unified_repo, "SWEEP.json"))


if __name__ == "__main__":
    params = gpu_parse_args()
    params.old_folder = os.getcwd()
    sweep_commands = sweep(params.sweep)
    print(
        f"Sweep file: {params.sweep}, number of experiments: {len(sweep_commands)}, number of gpus: {len(sweep_commands) * params.ngpus * params.nodes}"
    )
    idx = 0
    while True:
        current_sweep_commands = sweep_commands[idx : idx + 256]
        if len(current_sweep_commands) == 0:
            break
        submitter = Submitter(params)
        with submitter.executor.batch(allow_implicit_submissions=True):
            for grid_params, swept_params, argstr in current_sweep_commands:
                trainer = Trainer(submitter.params.exp_name, argstr, grid_params, swept_params, submitter.params.sweep, submitter.date)
                if not submitter.params.dry_run:
                    submitter.executor.submit(trainer)
        if submitter.cluster == "fair" and not submitter.params.dry_run:
            print(f'# folders += ["/checkpoint/{getpass.getuser()}/dumped/{submitter.params.exp_name}/{submitter.date}"]')
        elif submitter.cluster == "aws" and not submitter.params.dry_run:
            print(f'# folders += ["/fsx-checkpoints/{getpass.getuser()}/dumped/{submitter.params.exp_name}/{submitter.date}"]')
        idx += 256
        time.sleep(1)
