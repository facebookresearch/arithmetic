from argparse import Namespace
import glob
import itertools
import json
import os
import numpy as np
import copy
from tqdm import tqdm
import sys
import argparse

sys.path.append(".")


def centered(arr, q):
    arr = arr.copy()
    arr[arr > q // 2] -= q
    return arr


def save_and_log(path, arr):
    np.save(path, arr)
    print(f"Saved {os.path.basename(path)} at {path}")


def human(i):
    # Makes a number human readable by appending B, M, or K to it.
    for limit, suffix in [(1e12, "G"), (1e9, "B"), (1e6, "M"), (1e3, "K")]:
        if i > limit:
            return f"{i / limit:.1f}{suffix}"

    if i < 1:
        return f"{i:.2g}"

    return f"{i:.1f}"


def mod_mult_torch(mat1, mat2, Q):
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mat1 = torch.from_numpy(mat1).double().to(device)
    mat2 = torch.from_numpy(mat2).double().to(device)
    if int(np.ceil(np.log2(Q))) <= 31:
        out = torch.tensordot(mat1, mat2, dims=1) % Q
        dtype = torch.int32

    else:
        # Use 64-bit floats and scale the matrix slightly
        frac = 10_000
        out = torch.tensordot((mat1 // frac), (mat2 * frac % Q), dims=1)
        out += torch.tensordot((mat1 % frac), mat2, dims=1)
        out %= Q
        dtype = torch.int64
    return out.to(dtype).cpu().numpy()


def read(data_prefix_path, m, dtype):
    with open(data_prefix_path) as fd:
        A, RT = [], []
        for i, line in enumerate(tqdm(fd)):
            if not line:
                breakpoint()
                continue

            a, r = line.strip().split(";")
            A.append(np.array(a.split(), dtype=dtype))
            RT.append(np.array(r.split(), dtype=dtype))

            if len(A) == m:
                # assert (i + 1) % m == 0
                yield np.array(A), np.array(RT).T
                A, RT = [], []


def remove_redundant_rows(path, m, dtype):
    # Create a dictionary to store unique A vectors and their corresponding R matrices
    data_dict = {}
    for a, R in read(path, m, dtype):
        a = np.squeeze(a)
        assert a.ndim == 1, f"a of shape {a.shape} should be a 1d array of indices!"
        a = tuple(a)
        if a in data_dict:
            data_dict[a].append(R)
        else:
            data_dict[a] = [R]

    # Remove redundant rows in R for each A
    for a, rs in data_dict.items():
        r = np.vstack(rs)
        _, index = np.unique(r, axis=0, return_index=True)
        data_dict[a] = r[index]
    # return the unique A vectors and their corresponding R matrices to the outfile
    lines = []
    for a, r in data_dict.items():
        for k in range(len(a)):
            r_str = " ".join(r.T[k].astype(str))
            lines.append(f"{a[k]};{r_str}\n")
    return lines


class Factory:
    def __init__(self, rng, type="binary"):
        self.rng = rng
        self.type = type

    def new(self, N, min_h, max_h, h_step, num_secret_seeds, min_hamming_cruel=-1, max_hamming_cruel=-1, cruel_size=-1, dtype=np.int32):
        num_secrets = num_secret_seeds * ((max_h - min_h) // h_step + 1) * (max_hamming_cruel - min_hamming_cruel + 1)
        full = self._fill(shape=(N, num_secrets), dtype=dtype)
        secret = self._sparsify(full, N, min_h, max_h, h_step, num_secret_seeds, min_hamming_cruel, max_hamming_cruel, cruel_size)
        return secret

    def _fill(self, shape, dtype):
        return np.zeros(shape, dtype=dtype)

    def _sparsify(self, full, N, min_h, max_h, h_step, num_secret_seeds, min_hamming_cruel, max_hamming_cruel, cruel_size):
        for h in range(min_h, max_h + 1, h_step):
            for seed_id in range(num_secret_seeds):
                for hw_cruel in range(min_hamming_cruel, max_hamming_cruel + 1):
                    column = (
                        ((h - min_h) // h_step * num_secret_seeds + seed_id) * (max_hamming_cruel - min_hamming_cruel + 1) + hw_cruel - min_hamming_cruel
                    )
                    cruel_idxs = self.rng.choice(cruel_size, size=hw_cruel, replace=False)
                    bit = 2 * self.rng.integers(0 if self.type == "ternary" else 1, 2, size=(hw_cruel)) - 1
                    full[cruel_idxs, column] = bit
                    bit = 2 * self.rng.integers(0 if self.type == "ternary" else 1, 2, size=(h - hw_cruel)) - 1
                    cool_idxs = self.rng.choice(N - cruel_size, size=h - hw_cruel, replace=False) + cruel_size
                    full[cool_idxs, column] = bit

        return full

    def error(self, sigma, shape, dtype):
        return self.rng.normal(0, sigma, size=shape).round().astype(dtype)


def generate(params, rng):
    test_size = 10000
    data_sample_to_calculate_cruel_region = 1_000_000

    # Find the data.prefix file
    data_prefix_path = os.path.join(params.dump_path, "data.prefix")
    if not os.path.isfile(data_prefix_path):
        print(f"Copying all data_*.prefix to {data_prefix_path}")
        paths = glob.glob(f"{params.dump_path}/*/data_*.prefix")
        with open(data_prefix_path, "w") as outfile:
            for path in tqdm(paths, desc="Copying data.prefix"):
                for line in remove_redundant_rows(path, params.m, params.dtype):
                    outfile.write(line)

    print(f"Loading data from {data_prefix_path}")

    params.orig_A_path = f"/checkpoint/albealfa/dumped/lwe_consolidated_datasets/orig/n{params.N}_logq{params.logq}_orig_A.npy"
    assert os.path.isfile(params.orig_A_path), params.orig_A_path
    print(f"Loading from {params.orig_A_path}")
    tiny_A = np.load(params.orig_A_path, allow_pickle=True)
    full_R_A = np.zeros(
        (data_sample_to_calculate_cruel_region, params.N), dtype=params.dtype
    )  # just sampling 100_000 samples to calculate the cruel region

    n_matrices, n_pairs = 0, 0
    for A, R in read(data_prefix_path, params.m, params.dtype):
        # Remove any rows of R that are all zeros
        # https://stackoverflow.com/a/11188955
        R = R[~np.all(R == 0, axis=1)]

        idxs = list(A.flatten())
        A = tiny_A[idxs]
        assert A.shape == (params.m, params.N)

        # Compute RA and check if it's too big.
        batch_R_A = mod_mult_torch(R, A, params.Q)
        assert batch_R_A.dtype == params.dtype, (batch_R_A.dtype, batch_R_A[0][0])
        new_pairs, _ = batch_R_A.shape
        end = n_pairs + new_pairs
        if (n_pairs > 0) and (end > data_sample_to_calculate_cruel_region):
            print(f"About to exceed {data_sample_to_calculate_cruel_region}. Terminating.")
            break

        full_R_A[n_pairs:end] = batch_R_A
        n_pairs += new_pairs
        n_matrices += 1
        if n_matrices % 500 == 0:
            print(f"Processed {human(n_matrices)} matrices from the disk, {human(n_pairs)} samples.")

    full_R_A = full_R_A[:n_pairs]

    std_reduced = centered(full_R_A, params.Q).std(axis=0)
    std_orig = centered(tiny_A, params.Q).std()
    cruel_indices = std_reduced > std_orig / 2
    last_true_idx = np.max(np.where(cruel_indices)[0])
    cruel_indices = np.arange(len(cruel_indices)) <= last_true_idx

    if params.compute_no_cool_as_well:
        tiny_A_no_cool = copy.deepcopy(tiny_A)
        tiny_A_no_cool[..., ~cruel_indices] = 0

    secret_factory = Factory(rng=rng, type=params.secret_type)
    print(f"Creating {secret_factory.type} secret")
    secret = secret_factory.new(
        params.N,
        params.min_hamming,
        params.max_hamming,
        params.hamming_step,
        params.num_secret_seeds,
        params.min_hamming_cruel,
        params.max_hamming_cruel,
        np.sum(cruel_indices),
        params.dtype,
    )

    num_secrets = ((params.max_hamming - params.min_hamming) // params.hamming_step + 1) * params.num_secret_seeds * (params.max_hamming_cruel - params.min_hamming_cruel + 1)

    A_dot_s = tiny_A @ secret % params.Q
    if params.compute_no_cool_as_well:
        A_dot_s_no_cool = tiny_A_no_cool @ secret % params.Q
    tiny_e = secret_factory.error(1.0 * params.sigma, A_dot_s.shape, params.dtype)
    tiny_b = (A_dot_s + tiny_e) % params.Q
    if params.compute_no_cool_as_well:
        tiny_b_no_cool = (A_dot_s_no_cool + tiny_e) % params.Q
    full_R_b = np.zeros((params.max_samples, num_secrets), dtype=params.dtype)
    if params.compute_no_cool_as_well:
        full_R_b_no_cool = np.zeros((params.max_samples, num_secrets), dtype=params.dtype)

    if params.compute_all_errors:
        tiny_double_e = secret_factory.error(2.0 * params.sigma, A_dot_s.shape, params.dtype)
        tiny_half_e = secret_factory.error(0.5 * params.sigma, A_dot_s.shape, params.dtype)
        tiny_zero_e = secret_factory.error(0.0, A_dot_s.shape, params.dtype)

        tiny_double_b = (A_dot_s + tiny_double_e) % params.Q
        tiny_half_b = (A_dot_s + tiny_half_e) % params.Q
        tiny_zero_b = (A_dot_s + tiny_zero_e) % params.Q

        full_R_double_b = np.zeros((params.max_samples, num_secrets), dtype=params.dtype)
        full_R_half_b = np.zeros((params.max_samples, num_secrets), dtype=params.dtype)
        full_R_zero_b = np.zeros((params.max_samples, num_secrets), dtype=params.dtype)

    full_R_A = np.zeros((params.max_samples, params.N), dtype=params.dtype)
    n_matrices, n_pairs = 0, 0

    for A, R in read(data_prefix_path, params.m, params.dtype):
        # Remove any rows of R that are all zeros
        # https://stackoverflow.com/a/11188955
        R = R[~np.all(R == 0, axis=1)]

        idxs = list(A.flatten())
        A = tiny_A[idxs]
        assert A.shape == (params.m, params.N)

        b = tiny_b[idxs]
        if params.compute_no_cool_as_well:
            b_no_cool = tiny_b_no_cool[idxs]
        if params.compute_all_errors:
            double_b = tiny_double_b[idxs]
            half_b = tiny_half_b[idxs]
            zero_b = tiny_zero_b[idxs]

        assert b.shape == (params.m, num_secrets)

        # Compute RA and check if it's too big.
        batch_R_A = mod_mult_torch(R, A, params.Q)
        assert batch_R_A.dtype == params.dtype, (batch_R_A.dtype, batch_R_A[0][0])
        new_pairs, _ = batch_R_A.shape
        end = n_pairs + new_pairs
        if (n_pairs > 0) and (end > params.max_samples):
            print(f"About to exceed {params.max_samples}. Terminating.")
            break

        batch_R_b = mod_mult_torch(R, b, params.Q)
        if params.compute_no_cool_as_well:
            batch_R_b_no_cool = mod_mult_torch(R, b_no_cool, params.Q)
        if params.compute_all_errors:
            batch_R_double_b = mod_mult_torch(R, double_b, params.Q)
            batch_R_half_b = mod_mult_torch(R, half_b, params.Q)
            batch_R_zero_b = mod_mult_torch(R, zero_b, params.Q)

        assert batch_R_b.dtype == params.dtype, (batch_R_b.dtype, batch_R_b[0][0])

        full_R_A[n_pairs:end] = batch_R_A
        full_R_b[n_pairs:end] = batch_R_b
        if params.compute_no_cool_as_well:
            full_R_b_no_cool[n_pairs:end] = batch_R_b_no_cool
        if params.compute_all_errors:
            full_R_double_b[n_pairs:end] = batch_R_double_b
            full_R_half_b[n_pairs:end] = batch_R_half_b
            full_R_zero_b[n_pairs:end] = batch_R_zero_b

        n_pairs += new_pairs
        n_matrices += 1
        if n_matrices % 500 == 0:
            print(f"Processed {human(n_matrices)} matrices from the disk, {human(n_pairs)} samples.")

    # Truncate arrays to n_pairs
    full_R_A = full_R_A[:n_pairs]
    full_R_b = full_R_b[:n_pairs]
    if params.compute_no_cool_as_well:
        full_R_b_no_cool = full_R_b_no_cool[:n_pairs]
    if params.compute_all_errors:
        full_R_double_b = full_R_double_b[:n_pairs]
        full_R_half_b = full_R_half_b[:n_pairs]
        full_R_zero_b = full_R_zero_b[:n_pairs]

    test_R_A, train_R_A = full_R_A[:test_size], full_R_A[test_size:]
    test_R_b, train_R_b = full_R_b[:test_size], full_R_b[test_size:]
    if params.compute_no_cool_as_well:
        test_R_b_no_cool, train_R_b_no_cool = full_R_b_no_cool[:test_size], full_R_b_no_cool[test_size:]
    if params.compute_all_errors:
        test_R_double_b, train_R_double_b = full_R_double_b[:test_size], full_R_double_b[test_size:]
        test_R_half_b, train_R_half_b = full_R_half_b[:test_size], full_R_half_b[test_size:]
        test_R_zero_b, train_R_zero_b = full_R_zero_b[:test_size], full_R_zero_b[test_size:]

    # Write to disk.
    # Save the entire secret and orig_b if we want experiments on the same secrets.
    # We assume this is a unix system. I don't use os.path.join because of this.
    save_and_log(f"{params.secret_dir}/orig_b.npy", tiny_b)
    if params.compute_no_cool_as_well:
        save_and_log(f"{params.secret_dir}/orig_b_no_cool.npy", tiny_b_no_cool)
    if params.compute_all_errors:
        save_and_log(f"{params.secret_dir}/orig_double_b.npy", tiny_double_b)
        save_and_log(f"{params.secret_dir}/orig_half_b.npy", tiny_half_b)
        save_and_log(f"{params.secret_dir}/orig_zero_b.npy", tiny_zero_b)

    save_and_log(f"{params.secret_dir}/orig_A.npy", tiny_A)
    save_and_log(f"{params.secret_dir}/test_A.npy", test_R_A)
    save_and_log(f"{params.secret_dir}/train_A.npy", train_R_A)

    # Since we dump the secrets down a directory.
    save_and_log(f"{params.secret_dir}/secret.npy", secret)
    save_and_log(f"{params.secret_dir}/test_b.npy", test_R_b)
    save_and_log(f"{params.secret_dir}/train_b.npy", train_R_b)
    if params.compute_no_cool_as_well:
        save_and_log(f"{params.secret_dir}/test_b_no_cool.npy", test_R_b_no_cool)
        save_and_log(f"{params.secret_dir}/train_b_no_cool.npy", train_R_b_no_cool)
    if params.compute_all_errors:
        save_and_log(f"{params.secret_dir}/test_double_b.npy", test_R_double_b)
        save_and_log(f"{params.secret_dir}/train_double_b.npy", train_R_double_b)
        save_and_log(f"{params.secret_dir}/test_half_b.npy", test_R_half_b)
        save_and_log(f"{params.secret_dir}/train_half_b.npy", train_R_half_b)
        save_and_log(f"{params.secret_dir}/test_zero_b.npy", test_R_zero_b)
        save_and_log(f"{params.secret_dir}/train_zero_b.npy", train_R_zero_b)

    b_types = ["b"]
    if params.compute_all_errors:
        b_types += ["double_b", "half_b", "zero_b"]
    if params.compute_no_cool_as_well:
        b_types += ["b_no_cool"]

    for b_type in b_types:
        if b_type == "b":
            orig, test, train = tiny_b, test_R_b, train_R_b
        elif b_type == "double_b":
            orig, test, train = tiny_double_b, test_R_double_b, train_R_double_b
        elif b_type == "half_b":
            orig, test, train = tiny_half_b, test_R_half_b, train_R_half_b
        elif b_type == "zero_b":
            orig, test, train = tiny_zero_b, test_R_zero_b, train_R_zero_b
        if b_type == "b_no_cool":
            orig, test, train = tiny_b_no_cool, test_R_b_no_cool, train_R_b_no_cool

        hamming_secret_pairs = itertools.product(
            range(params.min_hamming, params.max_hamming + 1, params.hamming_step),
            range(params.num_secret_seeds),
            range(params.min_hamming_cruel, params.max_hamming_cruel + 1),
        )
        for h, seed_i, cruel in tqdm(list(hamming_secret_pairs)):
            secret_i = (
                ((h - params.min_hamming) // params.hamming_step * params.num_secret_seeds + seed_i) * (params.max_hamming_cruel - params.min_hamming_cruel + 1)
                + cruel
                - params.min_hamming_cruel
            )

            if b_type == "b":
                np.save(f"{params.secret_dir}/secret_hw_{h}_hwc_{cruel}_seed_{seed_i}.npy", secret[..., secret_i])
            np.save(f"{params.secret_dir}/orig_{b_type}_hw_{h}_hwc_{cruel}_seed_{seed_i}.npy", orig[..., secret_i])
            np.save(f"{params.secret_dir}/test_{b_type}_hw_{h}_hwc_{cruel}_seed_{seed_i}.npy", test[..., secret_i])
            np.save(f"{params.secret_dir}/train_{b_type}_hw_{h}_hwc_{cruel}_seed_{seed_i}.npy", train[..., secret_i])

    print(f"Saved secret, orig_b, train_b, test_b, and diff for each h/seed at {params.dump_path}")


def parameter_choose(run):
    sigma = 3
    if run == 1:
        secret_type = "binary"
        num_secret_seeds = 2
        m = 224
        N = 256
        Q = 842779
        min_hamming = 53
        max_hamming = 72
        hamming_step = 1
        min_hamming_cruel = 7
        max_hamming_cruel = 10
        max_samples = 440_000_000
        data = "all_data"

    if run == 3:
        secret_type = "binary"
        num_secret_seeds = 2
        m = 448
        N = 512
        Q = 179067461
        min_hamming = 10
        max_hamming = 18
        hamming_step = 1
        min_hamming_cruel = 4
        max_hamming_cruel = 7
        max_samples = 221_000_000
        data = "all_data"

    if run == 5:
        secret_type = "binary"
        num_secret_seeds = 2
        m = 224
        N = 256
        Q = 3329
        min_hamming = 9
        max_hamming = 15
        hamming_step = 1
        min_hamming_cruel = 3
        max_hamming_cruel = 9
        max_samples = 10_000_000
        data = "all_data"

    if run == 6:
        secret_type = "binary"
        num_secret_seeds = 2
        m = 448
        N = 512
        Q = 2199023255531
        min_hamming = 56
        max_hamming = 95
        hamming_step = 1
        min_hamming_cruel = 5
        max_hamming_cruel = 8
        max_samples = 10_000_000
        data = "all_data"

    if run == 6.5:
        secret_type = "binary"
        num_secret_seeds = 2
        m = 448
        N = 512
        Q = 2199023255531
        min_hamming = 56
        max_hamming = 75
        hamming_step = 1
        min_hamming_cruel = 3
        max_hamming_cruel = 10
        max_samples = 10_000_000
        data = "all_data"

    if run == 7:
        secret_type = "binary"
        num_secret_seeds = 2
        m = 1624
        N = 1024
        Q = 41223389
        min_hamming = 6
        max_hamming = 18
        hamming_step = 1
        min_hamming_cruel = 3
        max_hamming_cruel = 6
        max_samples = 50_000_000
        data = "all_data"

    if run == 11:
        secret_type = "ternary"
        num_secret_seeds = 3
        m = 224
        N = 256
        Q = 842779
        min_hamming = 30
        max_hamming = 70
        hamming_step = 5
        min_hamming_cruel = 4
        max_hamming_cruel = 8
        max_samples = 440_000_000
        data = "all_data"

    if run == 13:
        secret_type = "ternary"
        num_secret_seeds = 3
        m = 448
        N = 512
        Q = 179067461
        min_hamming = 8
        max_hamming = 16
        hamming_step = 2
        min_hamming_cruel = 3
        max_hamming_cruel = 6
        max_samples = 121_000_000
        data = "all_data"

    if run == 15:
        secret_type = "ternary"
        num_secret_seeds = 3
        m = 224
        N = 256
        Q = 3329
        min_hamming = 8
        max_hamming = 16
        hamming_step = 2
        min_hamming_cruel = 3
        max_hamming_cruel = 6
        max_samples = 10_000_000
        data = "all_data"

    if run == 16:
        secret_type = "ternary"
        num_secret_seeds = 3
        m = 448
        N = 512
        Q = 2199023255531
        min_hamming = 60
        max_hamming = 75
        hamming_step = 5
        min_hamming_cruel = 4
        max_hamming_cruel = 8
        max_samples = 10_000_000
        data = "all_data"

    logq = int(np.ceil(np.log2(Q)))
    if logq <= 31:
        dtype = np.int32
    else:
        dtype = np.int64

    dump_path = f"/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n{N}_logq{logq}/{data}"

    d = dict(
        sigma=sigma,
        m=m,
        N=N,
        Q=Q,
        logq=logq,
        max_samples=max_samples,
        num_secret_seeds=num_secret_seeds,
        min_hamming=min_hamming,
        max_hamming=max_hamming,
        hamming_step=hamming_step,
        min_hamming_cruel=min_hamming_cruel,
        max_hamming_cruel=max_hamming_cruel,
        dump_path=dump_path,
        compute_all_errors=False,
        compute_no_cool_as_well=False,
        dtype=dtype,
        secret_type=secret_type,
    )
    params = Namespace(**d)

    seed = 42
    os.makedirs(params.dump_path, exist_ok=True)
    rng = np.random.default_rng(seed)
    params.secret_dir = os.path.join(
        params.dump_path, f"{secret_type}_secrets_hw_{params.min_hamming}_{params.max_hamming}_hwc_{params.min_hamming_cruel}_{params.max_hamming_cruel}"
    )
    os.makedirs(params.secret_dir, exist_ok=True)
    print(params.dump_path)

    generate(params, rng)
    with open(os.path.join(params.secret_dir, "params.json"), "w") as fd:
        del params.dtype
        json.dump(vars(params), fd)


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=int, default=1)
    return parser


def main(args):
    parameter_choose(args.run)


if __name__ == "__main__":
    for run in [6]:
        parameter_choose(run)

# python -m experimental.run --sweep experimental/data.json --exp_name lwe_data_generation 