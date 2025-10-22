import numpy as np
from argparse import Namespace
import os
import itertools
import shutil
from tqdm import tqdm
from numpy.lib.format import open_memmap
import argparse


def centered(arr, q):
    arr = arr.copy()
    arr[arr > q // 2] -= q
    return arr


def initialize_files(params, test_size, train_size, cruel_bits, cool_bits, secret_shape, dtype):
    # Create output directory
    os.makedirs(params.new_path, exist_ok=True)

    # Initialize main arrays
    test_A = open_memmap(f"{params.new_path}/test_A.npy", dtype=dtype, mode="w+", shape=(test_size, cruel_bits + cool_bits))
    test_error = open_memmap(f"{params.new_path}/test_error.npy", dtype=dtype, mode="w+", shape=(test_size, 1))
    train_A = open_memmap(f"{params.new_path}/train_A.npy", dtype=dtype, mode="w+", shape=(train_size, cruel_bits + cool_bits))
    train_error = open_memmap(f"{params.new_path}/train_error.npy", dtype=dtype, mode="w+", shape=(train_size, 1))

    # Initialize secret files and b arrays
    secret = np.load(f"{params.path}/secret.npy")
    orig_A = np.load(f"{params.path}/orig_A.npy")
    orig_b = np.load(f"{params.path}/orig_b.npy")

    np.save(f"{params.new_path}/orig_A.npy", orig_A)
    np.save(f"{params.new_path}/orig_b.npy", orig_b)

    # Precompute secret indices and create b files
    secret_info = []
    hamming_secret_pairs = itertools.product(
        range(params.min_hamming, params.max_hamming + 1, params.hamming_step),
        range(params.num_secret_seeds),
        range(params.min_hamming_cruel, params.max_hamming_cruel + 1),
    )

    for h, seed_i, cruel in hamming_secret_pairs:
        secret_i = (
            ((h - params.min_hamming) // params.hamming_step * params.num_secret_seeds + seed_i) * (params.max_hamming_cruel - params.min_hamming_cruel + 1)
            + cruel
            - params.min_hamming_cruel
        )
        secret_info.append((h, seed_i, cruel, secret_i))

        # Create memory-mapped files for each secret variant
        for prefix in ["test_b", "train_b", "secret"]:
            path = f"{params.new_path}/{prefix}_hw_{h}_hwc_{cruel}_seed_{seed_i}.npy"
            if prefix == "secret":
                if not os.path.exists(path):
                    shutil.copy(f"{params.path}/{prefix}_hw_{h}_hwc_{cruel}_seed_{seed_i}.npy", path)
            else:
                size = test_size if prefix.startswith("test") else train_size
                arr = open_memmap(path, dtype=dtype, mode="w+", shape=(size, 1) if prefix != "secret" else secret_shape)
                del arr

    return secret_info, secret.shape[1]


def generate(params, base_seed=42):
    logq = int(np.ceil(np.log2(params.Q)))
    if logq <= 31:
        dtype = np.int32
    else:
        dtype = np.int64

    test_size = 10_000
    train_size = params.new_data - test_size
    batch_size = 10_000_000  # Adjust based on memory constraints

    # Load original data and calculate statistics
    train_A_old = np.load(f"{params.path}/train_A.npy", mmap_mode="r")[:1_000_000]
    train_A_old_std = centered(train_A_old, params.Q).std(axis=0)
    orig_A_std = centered(np.load(f"{params.path}/orig_A.npy"), params.Q).std()

    cruel_bits = (train_A_old_std > 0.5 * orig_A_std).sum()
    cool_bits = (train_A_old_std <= 0.5 * orig_A_std).sum()
    cool_old_sigma = train_A_old_std[train_A_old_std <= 0.5 * orig_A_std].mean()

    residual = (np.load(f"{params.path}/train_b.npy")[:1_000_000] - (train_A_old @ np.load(f"{params.path}/secret.npy"))) % params.Q
    residual = centered(residual, params.Q)
    error_old_sigma = residual.std()

    # Initialize files and get secret metadata
    secret_info, num_secrets = initialize_files(
        params, test_size, train_size, cruel_bits, cool_bits, np.load(f"{params.path}/secret.npy").shape, dtype
    )

    rng = np.random.default_rng(base_seed)

    print("starting the loop!")
    # Batch generation loop
    current_train_pos = 0
    for batch_idx in tqdm(range((params.new_data + batch_size - 1) // batch_size)):

        batch_start = batch_idx * batch_size
        batch_end = min((batch_idx + 1) * batch_size, params.new_data)
        actual_batch_size = batch_end - batch_start

        # Generate batch components
        cruel = rng.integers(0, params.Q, (actual_batch_size, cruel_bits))
        cool = rng.normal(0, cool_old_sigma, (actual_batch_size, cool_bits)).round()
        A_batch = np.concatenate([cruel, cool % params.Q], axis=1).astype(dtype)

        error_batch = rng.normal(0, error_old_sigma, (actual_batch_size, 1)).round()
        error_batch %= params.Q

        # Handle test/train split for first batch
        if batch_idx == 0:
            test_A = A_batch[:test_size]
            test_error = error_batch[:test_size]
            train_A_chunk = A_batch[test_size:]
            train_error_chunk = error_batch[test_size:]
        else:
            train_A_chunk = A_batch
            train_error_chunk = error_batch

        # Write to memory-mapped arrays
        if batch_idx == 0:
            # Write test data
            mm_test_A = open_memmap(f"{params.new_path}/test_A.npy", dtype=dtype, mode="w+", shape=(test_size, A_batch.shape[1]))
            mm_test_A[:] = test_A
            mm_test_A.flush()

            mm_test_error = open_memmap(f"{params.new_path}/test_error.npy", dtype=dtype, mode="w+", shape=(test_size, 1))
            mm_test_error[:] = test_error
            mm_test_error.flush()

            # Write initial train data
            train_write_size = train_A_chunk.shape[0]
            mm_train_A = open_memmap(f"{params.new_path}/train_A.npy", dtype=dtype, mode="w+", shape=(train_size, A_batch.shape[1]))
            mm_train_A[:train_write_size] = train_A_chunk

            mm_train_error = open_memmap(f"{params.new_path}/train_error.npy", dtype=dtype, mode="w+", shape=(train_size, 1))
            mm_train_error[:train_write_size] = train_error_chunk
        else:
            # Write subsequent train data
            train_write_size = actual_batch_size
            mm_train_A = open_memmap(f"{params.new_path}/train_A.npy", dtype=dtype, mode="r+", shape=(train_size, A_batch.shape[1]))
            mm_train_A[current_train_pos : current_train_pos + train_write_size] = train_A_chunk

            mm_train_error = open_memmap(f"{params.new_path}/train_error.npy", dtype=dtype, mode="r+", shape=(train_size, 1))
            mm_train_error[current_train_pos : current_train_pos + train_write_size] = train_error_chunk

        # Update position tracker
        if batch_idx == 0:
            current_train_pos += train_write_size
        else:
            current_train_pos += actual_batch_size

        # Calculate b values for all secrets
        b_batch = (A_batch @ np.load(f"{params.path}/secret.npy") + error_batch) % params.Q

        # Write b values to secret-specific files
        for h, seed_i, cruel, secret_idx in secret_info:
            prefix = f"hw_{h}_hwc_{cruel}_seed_{seed_i}"
            if batch_idx == 0:
                # Handle test split
                test_b_values = b_batch[:test_size, secret_idx].reshape(-1, 1)
                mm_test_b = open_memmap(f"{params.new_path}/test_b_{prefix}.npy", dtype=dtype, mode="w+", shape=(test_size, 1))
                mm_test_b[:] = test_b_values
                mm_test_b.flush()

                # Handle initial train split
                train_b_values = b_batch[test_size:, secret_idx].reshape(-1, 1)
                mm_train_b = open_memmap(f"{params.new_path}/train_b_{prefix}.npy", dtype=dtype, mode="w+", shape=(train_size, 1))
                mm_train_b[:train_write_size] = train_b_values
            else:
                # Handle subsequent train data
                train_b_values = b_batch[:, secret_idx].reshape(-1, 1)
                mm_train_b = open_memmap(f"{params.new_path}/train_b_{prefix}.npy", dtype=dtype, mode="r+", shape=(train_size, 1))
                mm_train_b[current_train_pos - actual_batch_size : current_train_pos] = train_b_values

            mm_train_b.flush()

        print(f"{batch_idx} done!")


def parameter_choose(run):
    if run == 1:
        Q = 842779
        path = "/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n256_logq20/all_data/binary_secrets_hw_29_52_hwc_4_7"
        new_data = 400_010_000
        new_path = f"/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n256_logq20/binary_synthetic_data/{new_data}"
        hamming_step = 1

    if run == 2:
        Q = 842779
        path = "/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n256_logq20/all_data/binary_secrets_hw_53_72_hwc_7_10"
        new_data = 400_010_000
        new_path = f"/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n256_logq20/binary_synthetic_data/{new_data}"
        hamming_step = 1

    if run == 3:
        Q = 179067461
        path = "/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n512_logq28/all_data/binary_secrets_hw_8_20_hwc_4_8"
        new_data = 500_010_000
        new_path = f"/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n512_logq28/binary_synthetic_data/{new_data}"
        hamming_step = 1

    if run == 4:
        Q = 3329
        path = "/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n256_logq12/all_data/binary_secrets_hw_6_12_hwc_3_6"
        new_data = 400_010_000
        new_path = f"/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n256_logq12/binary_synthetic_data/{new_data}"
        hamming_step = 1

    if run == 4.5:
        Q = 3329
        path = "/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n256_logq12/all_data/binary_secrets_hw_9_15_hwc_3_9"
        new_data = 400_011_000
        new_path = f"/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n256_logq12/binary_synthetic_data/{new_data}"
        hamming_step = 1

    if run == 5:
        Q = 2199023255531
        path = "/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n512_logq41/all_data/binary_secrets_hw_56_95_hwc_5_8"
        new_data = 200_010_000
        new_path = f"/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n512_logq41/binary_synthetic_data/{new_data}"
        hamming_step = 1

    if run == 5.5:
        Q = 2199023255531
        path = "/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n512_logq41/all_data/binary_secrets_hw_56_75_hwc_3_10"
        new_data = 200_011_000
        new_path = f"/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n512_logq41/binary_synthetic_data/{new_data}"
        hamming_step = 1

    if run == 6:
        Q = 41223389
        path = "/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n1024_logq26/all_data/binary_secrets_hw_6_18_hwc_3_6"
        new_data = 200_011_000
        new_path = f"/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n1024_logq26/binary_synthetic_data/{new_data}"
        hamming_step = 1

    if run == 21:
        Q = 842779
        path = "/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n256_logq20/all_data/ternary_secrets_hw_30_70_hwc_4_8"
        new_data = 400_010_000
        new_path = f"/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n256_logq20/ternary_synthetic_data/{new_data}"
        hamming_step = 5

    if run == 23:
        Q = 179067461
        path = "/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n512_logq28/all_data/ternary_secrets_hw_8_16_hwc_3_6"
        new_data = 300_010_000
        new_path = f"/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n512_logq28/ternary_synthetic_data/{new_data}"
        hamming_step = 2

    if run == 24:
        Q = 3329
        path = "/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n256_logq12/all_data/ternary_secrets_hw_8_16_hwc_3_6"
        new_data = 400_010_000
        new_path = f"/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n256_logq12/ternary_synthetic_data/{new_data}"
        hamming_step = 2

    if run == 25:
        Q = 2199023255531
        path = "/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n512_logq41/all_data/ternary_secrets_hw_60_75_hwc_4_8"
        new_data = 200_010_000 
        new_path = f"/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n512_logq41/ternary_synthetic_data/{new_data}"
        hamming_step = 5


    num_secret_seeds = 0
    for filename in os.listdir(path):
        src_path = os.path.join(path, filename)
        if "secret_hw" in src_path:
            num_secret_seeds = max(int(filename.split(".")[0].split("_")[6]) + 1, num_secret_seeds)

    other_params = path.split("/")[-1].split("_")
    min_hamming = int(other_params[3])
    max_hamming = int(other_params[4])
    min_hamming_cruel = int(other_params[6])
    max_hamming_cruel = int(other_params[7])

    d = dict(
        Q=Q,
        path=path,
        new_data=new_data,
        new_path=new_path,
        min_hamming=min_hamming,
        max_hamming=max_hamming,
        hamming_step=hamming_step,
        num_secret_seeds=num_secret_seeds,
        min_hamming_cruel=min_hamming_cruel,
        max_hamming_cruel=max_hamming_cruel,
    )
    params = Namespace(**d)
    seed = 42
    os.makedirs(params.new_path, exist_ok=True)
    generate(params, base_seed=seed)

    # COPY orig and secret files from the BKZ folder
    for filename in os.listdir(path):
        if filename.startswith("orig_") or filename.startswith("secret_"):
            src_file = os.path.join(path, filename)
            dst_file = os.path.join(new_path, filename)
            if os.path.isfile(src_file):
                shutil.copy2(src_file, dst_file)
                print(f"Copied {src_file} to {dst_file}")

    logq = int(new_path.split("logq")[1].split("/")[0])
    training_shape = int(new_path.split("/")[-1]) - 10_000

    if logq <= 31:
        dtype = np.int32
    else:
        dtype = np.int64

    # CHECK IF ALL FILES ARE GENERATED CORRECTLY
    for filename in os.listdir(new_path):
        dst_file = os.path.join(new_path, filename)
        if dst_file.endswith(".npy"):
            try:
                a = np.load(dst_file, mmap_mode="r")
                print(f"{dst_file} good")
            except:
                try:
                    with open(dst_file, "rb") as f:
                        raw_data = f.read()
                    arr = np.frombuffer(raw_data, dtype=dtype)
                    if filename == "train_A.npy":
                        shape = (training_shape, -1)
                    elif filename == "test_A.npy":
                        shape = (10_000, -1)
                    elif filename == "train_error.npy":
                        shape = (training_shape, 1)
                    elif filename == "test_error.npy":
                        shape = (10_000, 1)
                    else:
                        shape = (-1,)
                    arr = arr.reshape(shape)
                    np.save(dst_file, arr)
                    b = np.load(dst_file, mmap_mode="r")
                    print(f"{dst_file} saved")
                except:
                    print(f"{dst_file} failed")


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=int, default=1)
    return parser


def main(args):
    parameter_choose(args.run)


if __name__ == "__main__":
    for run in [6]:
        parameter_choose(run)

# python -m experimental.run_synthetic --sweep experimental/data.json --exp_name lwe_data_generation_synthetic 