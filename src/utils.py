import os
import numpy as np
import pickle
import getpass
import argparse
import json

from src.logger import create_logger

import torch
import socket
from pathlib import Path
import boto3
import subprocess
import traceback
import time
import random
import builtins

FALSY_STRINGS = {"off", "false", "0"}
TRUTHY_STRINGS = {"on", "true", "1"}


def to_angle(xy):
    return (torch.atan2(xy[..., 1], xy[..., 0]) + 2 * torch.pi) % (2 * torch.pi)


def calculate_generator(Q):
    for g in range(1, Q):
        seen = set()
        for i in range(1, Q):
            x = pow(g, i, Q)
            if x in seen:
                break
            seen.add(x)
        if len(seen) == Q - 1:
            return g


def calculate_discrete_logarithm(Q):
    g = calculate_generator(Q)
    log_tensor = torch.zeros(Q, dtype=torch.long)
    for i in range(1, Q):
        x = pow(g, i, Q)
        log_tensor[x] = i
    return log_tensor.cuda()


def build_secret(params):
    if params.reduced:
        # super temporary stuff to run albealfa data, will modify later
        if "albealfa" not in params.data_folder:
            if params.b_type in ["b", "b_no_error", "bfull", "bzero"]:
                params.secret = np.load(
                    os.path.join(params.data_folder, params.data_subfolder, f"secret_{params.hamming_weight}_{params.secret_seed}.npy")
                )
            else:
                params.secret = np.load(
                    os.path.join(params.data_folder, params.data_subfolder, f"secret_no_cool_{params.hamming_weight}_{params.secret_seed}.npy")
                )
        else:
            if params.b_type in ["b", "b_no_error", "bfull", "bzero"]:
                params.secret = np.load(
                    os.path.join(
                        params.data_folder, f"secret_hw_{params.hamming_weight}_hwc_{params.hamming_weight_cruel}_seed_{params.secret_seed}.npy"
                    )
                )
            else:
                params.secret = np.load(
                    os.path.join(
                        params.data_folder,
                        f"secret_no_cool_hw_{params.hamming_weight}_hwc_{params.hamming_weight_cruel}_seed_{params.secret_seed}.npy",
                    )
                )

        # let's compute the cruel_indices
        arr = np.load(os.path.join(params.data_folder, "train_A.npy"), mmap_mode="r")[:1_000_000].copy()
        orig_dat = np.load(os.path.join(params.data_folder, "orig_A.npy"))
        arr[arr > params.Q / 2] -= params.Q
        orig_dat[orig_dat > params.Q / 2] -= params.Q
        std_reduced = arr.std(axis=0)
        std_orig = orig_dat.std()
        cruel_indices = std_reduced > std_orig / 2
        last_true_idx = np.max(np.where(cruel_indices)[0])
        params.cruel_indices = np.arange(len(cruel_indices)) <= last_true_idx

    else:
        logq = int(np.ceil(np.log2(params.Q)))
        if logq <= 31:
            dtype = np.int32
        else:
            dtype = np.int64

        rng = np.random.default_rng(params.secret_seed)
        indices = np.arange(params.N)
        rng.shuffle(indices)
        indices = indices[: params.hamming_weight]
        params.secret = np.zeros(params.N, dtype=dtype)
        params.secret[indices] = 1
        params.cruel_indices = np.ones(params.N, dtype=dtype)
        params.hamming_weight_cruel = params.hamming_weight


def bool_flag(s):
    """
    Parse boolean arguments from the command line.
    """
    if s.strip().lower() in FALSY_STRINGS:
        return False
    elif s.strip().lower() in TRUTHY_STRINGS:
        return True
    else:
        raise argparse.ArgumentTypeError("Invalid value for a boolean flag!")


def initialize_exp(params):
    """
    Initialize the experience:
    - dump parameters
    - create a logger
    """
    if params.logging_saving:
        # dump parameters
        pickle.dump(params, open(os.path.join(params.output_dir, f"params_{params.rank}.pkl"), "wb"))
    # create a logger
    logger = create_logger(os.path.join(params.output_dir, "train.log"), rank=getattr(params, "rank", 0))
    logger.info("============ Initialized logger ============")
    logger.info("\n".join("%s: %s" % (k, str(v)) for k, v in sorted(dict(vars(params)).items())))
    logger.info("The experiment will be stored in %s\n" % params.output_dir)
    return logger


def fix_randomness(params):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(params.model_seed)


def get_cluster_name():
    if "devfair" in socket.gethostname() or "learnfair" in socket.gethostname():
        return "fair"
    else:
        return "aws"


def get_super_base_folder(username=None):
    if username is None:
        username = getpass.getuser()
    cluster = get_cluster_name()
    if cluster == "fair":
        base_folder = f"/checkpoint/{username}/dumped/"
    elif cluster == "aws":
        base_folder = f"/fsx-checkpoints/{username}/dumped/"
    else:
        assert False
    return base_folder


def get_base_folder(exp_name) -> Path:
    super_base_folder = get_super_base_folder()
    base_folder = f"{super_base_folder}{exp_name}"
    return Path(base_folder)


def get_grid_params(experiment):
    job_id = str(Path(experiment)).split("/")[-1]
    experiment_file = os.path.join(experiment, f"{job_id}_0_log.out")
    if os.path.exists(experiment_file):
        with open(experiment_file, "r") as open_file:
            for line in open_file:
                if line.find("__grid_params__: ") > -1:
                    return json.loads(line[len("__grid_params__: ") :].strip().replace("'", '"').replace("True", "true").replace("False", "false"))
        return None
    return None


# [bla1, bla2]+ [None, None] =>[blal, bla2]+ [blal, bla2]
def distributed_broadcast(items, src=0):
    torch.distributed.broadcast_object_list(items, src=src)


def move_file_to_s3(filename):
    max_retries = 5
    retry_delay = 30
    command = f"saml2aws login -s --disable-keychain --skip-prompt"
    cluster = get_cluster_name()

    for i in range(max_retries):
        try:
            if cluster == "aws":
                session = boto3.Session(profile_name="fbfairglobal")
                bucket = "fairusersglobal"
            else:
                subprocess.run(command, shell=True)
                session = boto3.Session(profile_name="saml")
                bucket = "fairusersglobal"
            remote_file = filename.replace(get_super_base_folder(), f"users/AROAZVFNDK3MPX5WVK24S:{getpass.getuser()}/")
            s3 = session.client("s3")
            s3.upload_file(filename, bucket, remote_file)
            return remote_file
        except Exception as e:
            print(f"Upload failed (Attempt {i+1}/{max_retries})")
            print(f"Error: {str(e)}")
            traceback.print_exc()  # Print the stack trace
            if i < max_retries - 1:
                print(f"Retrying in {retry_delay} seconds")
                time.sleep(retry_delay)
            else:
                print("Max retries exceeded. Upload failed.")
                raise


def check_file_exists_s3(filename, username=None):
    if username is None:
        username = getpass.getuser()
    cluster = get_cluster_name()
    max_retries = 5
    retry_delay = 30
    command = f"saml2aws login -s --disable-keychain --skip-prompt"
    filename = str(filename)
    for i in range(max_retries):
        try:
            if cluster == "aws":
                session = boto3.Session(profile_name="fbfairglobal")
                bucket = "fairusersglobal"
            else:
                subprocess.run(command, shell=True)
                session = boto3.Session(profile_name="saml")
                bucket = "fairusersglobal"

            remote_file = (
                filename.replace(get_super_base_folder(username), f"users/AROAZVFNDK3MPX5WVK24S:{username}/").replace("'", "").replace('"', "")
            )
            s3 = session.client("s3")
            response = s3.list_objects_v2(Bucket=bucket, Prefix=remote_file)
            found = False
            for obj in response.get("Contents", []):
                if obj["Key"] == remote_file:
                    found = True
            return found
        except Exception as e:
            if isinstance(e, builtins.FileNotFoundError):
                return False
            print(f"Error: {str(e)}")
            traceback.print_exc()  # Print the stack trace
            if i < max_retries - 1:
                print(f"Retrying in {retry_delay} seconds")
                time.sleep(retry_delay)
            else:
                print("Max retries exceeded. Download failed.")
                raise


def move_file_from_s3(filename, original_username=None, current_username=None):
    if original_username is None:
        original_username = getpass.getuser()
    assert current_username is not None
    cluster = get_cluster_name()
    rname = f"{random.randint(100000,999999)}"
    if "SLURM_ARRAY_JOB_ID" in os.environ:
        rname = f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ['SLURM_ARRAY_TASK_ID']}/" + rname
    elif "SLURM_JOB_ID" in os.environ:
        rname = str(os.environ["SLURM_JOB_ID"]) + "/" + rname
    rrand = random.Random(rname).randint(100000, 999999)

    max_retries = 5
    retry_delay = 30
    command = f"saml2aws login -s --disable-keychain --skip-prompt"
    for i in range(max_retries):
        try:
            if cluster == "aws":
                session = boto3.Session(profile_name="fbfairglobal")
                bucket = "fairusersglobal"
            else:
                subprocess.run(command, shell=True)
                session = boto3.Session(profile_name="saml")
                bucket = "fairusersglobal"
            remote_file = (
                filename.replace(get_super_base_folder(original_username), f"users/AROAZVFNDK3MPX5WVK24S:{original_username}/")
                .replace("'", "")
                .replace('"', "")
            )
            s3 = session.client("s3")
            response = s3.list_objects_v2(Bucket=bucket, Prefix=remote_file)
            found = False
            for obj in response.get("Contents", []):
                if obj["Key"] == remote_file:
                    found = True
            if not found:
                print(f"my_s3_download FileNotFound: {filename}")
                raise builtins.FileNotFoundError(f"S3 object '{remote_file}' not found.")
            if found and torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
                newname = [None]
                distributed_broadcast(newname)
                return newname[0]
            # primary GPU node
            newname = filename.replace(original_username, current_username).replace(".pth", f".pth.{rrand}seed").replace("'", "").replace('"', "")
            os.makedirs(os.path.dirname(newname), exist_ok=True)
            s3.download_file(bucket, remote_file, newname)
            print(f"my_s3_download successful: {newname}")
            newname = [newname]
            if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
                distributed_broadcast(newname)
            return newname[0]
        except Exception as e:
            if isinstance(e, builtins.FileNotFoundError):
                raise
            print(f"Download failed (Attempt {i+1}/{max_retries})")
            print(f"Error: {str(e)}")
            traceback.print_exc()  # Print the stack trace
            if i < max_retries - 1:
                print(f"Retrying in {retry_delay} seconds")
                time.sleep(retry_delay)
            else:
                print("Max retries exceeded. Download failed.")
                raise
