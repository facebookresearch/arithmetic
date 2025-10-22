import argparse
import os
import uuid
from pathlib import Path

import experimental.generate_synthetic_data as generate_synthetic_data
from src.utils import get_cluster_name, get_base_folder

import submitit
import json
import itertools
import copy
import shutil
import subprocess
import time
import getpass


def run_parse_args():
    """
    To know exactly your account and qos, please run:
    sacctmgr show assoc user=<YOUR_USERNAME> format=User,Account%40,QOS%100

    sweep is the json file to run all experiments
    exp_name is the folder name of the experiment
    """
    parser = argparse.ArgumentParser("Submitit for Physics")
    parser.add_argument("--ngpus", default=1, type=int, help="Number of gpus to request on each node")
    parser.add_argument("--ncpus", default=1, type=int, help="Number of cpus to request on each node")
    parser.add_argument("--nodes", default=1, type=int, help="Number of nodes to request")
    parser.add_argument("--account", default="scaling_data_pruning", type=str, help="Account where to submit")
    parser.add_argument("--qos", default="lowest", type=str, help="QOS where to submit")
    parser.add_argument("--sweep", default="", type=str, help="JSON file to perform sweep")
    parser.add_argument("--exp_name", default="", type=str, help="folder name for the experiment")
    return parser.parse_args()


def get_init_file(shared_folder):
    os.makedirs(str(shared_folder), exist_ok=True)
    while True:
        init_file = shared_folder / f"{uuid.uuid4().hex}_init"
        if not init_file.exists():
            break
    return init_file


def copy_dir(input_dir, output_dir):
    """
    This function copies the current directory to the checkpoint folder.
    This ensures that you can change your current directory safely, while the experiments are running.
    """
    assert os.path.isdir(input_dir)
    assert os.path.isdir(output_dir)
    rsync_cmd = (
        f"rsync -ar --copy-links "
        f"--exclude='.git/' "
        f"--exclude __pycache__ "
        f"--exclude .ipynb_checkpoints "
        f"--exclude tests "
        f"--exclude wandb "
        f"--exclude '*.pth' "
        f"--exclude '*.txt' "
        f"--exclude .gitignore "
        f"--exclude '.mypy_cache/' "
        f"{input_dir}/ {output_dir}"
    )
    subprocess.call([rsync_cmd], shell=True)


def parse_json(grid):
    """
    This parser allows to run different sweeps. For example
    {
        "SUBSWEEP_a": {
            "1": {"embed_dim": [256], "num_layers": [8]},
            "2": {"embed_dim": [512], "num_layers": [12]}
        },
        "lr": [1, 2, 3, 4]
    }
    creates 8 combinations.
    """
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
        for i, k in enumerate(grid.keys()):
            if p[i] is None:  # to avoid setting optional parameters
                continue
            if isinstance(p[i], (bool, int, float)):
                v = str(p[i])
            elif type(p[i]) is list or type(p[i]) is dict:
                v = f"'{json.dumps(p[i])}'"
            else:
                assert '"' not in p[i]
                v = f"{p[i]}"
            argstr += f" --{str(k)} {v}"
        commands.append(argstr)
    return commands


def sweep(sweep_file):
    with open(sweep_file, "r") as f:
        if sweep_file.endswith(".json"):
            grid = json.loads(f.read())
    sweep_commands = parse_json(grid)
    return sweep_commands


class Submitter(object):
    def __init__(self, args):
        self.args = args
        self.initialize_executor()

    def initialize_executor(self):
        self.date = time.strftime("%Y_%m_%d_%H_%M_%S")
        folder = get_base_folder(f"{self.args.exp_name}/{self.date}")
        # this creates a codebase copy, so avoid copying large files
        os.makedirs(folder)
        copy_dir(self.args.old_folder, str(folder))
        os.chdir(folder)
        self.job_dir = folder / "%j"

        self.executor = submitit.AutoExecutor(folder=self.job_dir, slurm_max_num_timeout=30)

        kwargs = {}
        exclude = ""
        cluster = get_cluster_name()
        if cluster == "fair":
            partition = "learnfair,learnlab,scavenge"
        else:
            partition = "learn"

        # if some nodes are in bad state, you can add in the exclude
        if cluster == "fair":
            kwargs["slurm_constraint"] = "volta32gb"
            exclude = ""
        else:
            exclude = ""
            kwargs["slurm_account"] = self.args.account
            kwargs["slurm_qos"] = self.args.qos
        self.cluster = cluster

        self.executor.update_parameters(
            name=self.args.exp_name,
            mem_gb=40 * self.args.ngpus,
            gpus_per_node=self.args.ngpus,
            tasks_per_node=self.args.ngpus,
            cpus_per_task=self.args.ncpus,
            nodes=self.args.nodes,
            timeout_min=3 * 24 * 60,  # 3 days of timeout
            slurm_partition=partition,
            slurm_signal_delay_s=120,
            slurm_exclude=exclude,
            **kwargs,
        )


class Trainer(object):
    def __init__(self, exp_name, parameter, sweep_file, date):
        self.exp_name = exp_name
        self.parameter = parameter
        self.sweep_file = sweep_file
        self.date = date

        # in main you parse the parameters
        parser = generate_synthetic_data.get_parser()
        self.args, _ = parser.parse_known_args(parameter.split())
        self.args.output_dir = get_base_folder(f"{self.exp_name}/{self.date}") / "%j"

    def __call__(self):
        self._setup_gpu_args()
        generate_synthetic_data.main(self.args)

    def checkpoint(self):
        """
        This function requeues after timeout, so no need to handle it later.
        """
        self.args.dist_url = get_init_file(get_base_folder(f"{self.exp_name}/{self.date}")).as_uri()
        self.args.auto_resume = True
        empty_trainer = type(self)(self.exp_name, self.parameter, self.sweep_file, self.date)
        return submitit.helpers.DelayedSubmission(empty_trainer)

    def _setup_gpu_args(self):
        job_env = submitit.JobEnvironment()
        self.args.output_dir = Path(str(self.args.output_dir).replace("%j", str(job_env.job_id)))
        self.args.gpu = job_env.local_rank
        self.args.rank = job_env.global_rank
        self.args.world_size = job_env.num_tasks

        # if you submit one job only, job_id doesn't have "_". For two or more jobs, an array job is created
        if "_" in job_env.job_id:
            unified_repo = "_".join(str(self.args.output_dir).split("_")[:-1])
        else:
            unified_repo = self.args.output_dir

        if not os.path.isfile(os.path.join(unified_repo, "SWEEP.json")):
            shutil.copyfile(src=self.sweep_file, dst=os.path.join(unified_repo, "SWEEP.json"))


if __name__ == "__main__":
    args = run_parse_args()
    args.old_folder = os.getcwd()
    sweep_commands = sweep(args.sweep)
    idx = 0
    while True:
        # this ensures the submission of 256 concurrent jobs in the same array job
        current_sweep_commands = sweep_commands[idx : idx + 256]
        if len(current_sweep_commands) == 0:
            break
        submitter = Submitter(args)
        with submitter.executor.batch(allow_implicit_submissions=True):
            for argstr in current_sweep_commands:
                trainer = Trainer(submitter.args.exp_name, argstr, submitter.args.sweep, submitter.date)
                submitter.executor.submit(trainer)
        # we may have additional clusters later
        if submitter.cluster == "fair":
            print(f'# directories += ["/checkpoint/{getpass.getuser()}/dumped/{submitter.args.exp_name}/{submitter.date}"]')
        elif submitter.cluster == "a100":
            print(f'# directories += ["/fsx-checkpoints/{getpass.getuser()}/dumped/{submitter.args.exp_name}/{submitter.date}"]')
        else:
            assert False, "come back when we have GPUs on other clusters"
        idx += 256
        # this is required so the date formatted in Y/M/D/H/M/S is always unique
        time.sleep(1)
    print(f"Sweep file: {args.sweep}, number of experiments: {len(sweep_commands)}, number of gpus: {len(sweep_commands) * args.ngpus}")
