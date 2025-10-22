from argparse import Namespace
import numpy as np
import os
import torch
from copy import deepcopy


def center(x, q):
    x = (x + q // 2) % q - q // 2
    return x


@torch.inference_mode()
def _run_one_step_linear_regression(a, b, params, guess, active_mask, size, column_mask=None, use_dual=False, alpha=0.0):
    n_features = active_mask.sum().item()
    xtx = torch.zeros((n_features, n_features), dtype=torch.float32, device="cuda")
    xty = torch.zeros(n_features, dtype=torch.float32, device="cuda")

    batch_size = 1_000_000
    num_batches = (min(size, a.shape[0]) + batch_size - 1) // batch_size

    for i in range(num_batches):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, size, a.shape[0])

        if start_idx >= end_idx:
            break

        a_batch = a[start_idx:end_idx]
        b_batch = b[start_idx:end_idx]

        if column_mask is not None:
            a_batch = a_batch * column_mask

        if use_dual:
            b_batch = (params.Q + a_batch.sum(dim=1) - b_batch) % params.Q

        a_uncruel = a_batch[:, active_mask]
        y = center((b_batch - a_batch @ guess) % params.Q, params.Q)
        x = center(a_uncruel, params.Q)

        xtx += torch.matmul(x.T, x)
        xty += torch.matmul(x.T, y)

    identity = torch.eye(n_features, device="cuda")
    xtx = xtx + alpha * identity

    try:
        coefs = torch.linalg.solve(xtx, xty)
    except RuntimeError:
        coefs = torch.matmul(torch.linalg.pinv(xtx), xty)

    max_coef = torch.max(torch.abs(coefs))
    coefs = coefs / max_coef
    return coefs


@torch.inference_mode()
def linear_secret_backward_reduction(a, b, params, guess, secret, size, use_dual_algo):
    active_mask = torch.ones_like(secret, dtype=torch.bool)
    bad = 0

    current_ones = params.hw_cool
    current_zeros = params.N - params.cruel_bits - params.hw_cool

    column_mask = torch.ones(params.N - params.cruel_bits, dtype=torch.float32, device="cuda")

    while (use_dual_algo and active_mask.sum() > 0) or (not use_dual_algo and active_mask.sum() > params.hw_cool):
        use_dual = (current_ones > current_zeros) and use_dual_algo
        coefs = _run_one_step_linear_regression(a, b, params, guess, active_mask, size, column_mask, use_dual)

        idx_local_min = torch.argmin(torch.abs(coefs)).item()
        global_idx_to_remove = torch.where(active_mask)[0][idx_local_min]
        column_mask[global_idx_to_remove] = 0
        active_mask[global_idx_to_remove] = False

        if use_dual:
            b = (b - a[:, global_idx_to_remove] + params.Q) % params.Q
            if secret[global_idx_to_remove].item() == 0:
                bad += 1
            current_ones -= 1
        else:
            if secret[global_idx_to_remove].item() == 1:
                bad += 1
            current_zeros -= 1

    return bad


@torch.inference_mode()
def linear(a, b, params, guess, secret, size):
    active_mask = torch.ones_like(secret, dtype=torch.bool)
    coefs = _run_one_step_linear_regression(a, b, params, guess, active_mask, size).round().to(torch.int32)
    return (secret != coefs).sum().item()


def parameter_choose(run, size):
    if run == 1:
        N = 256
        Q = 3329
        data_folder = "/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n256_logq12/all_data/binary_secrets_hw_6_12_hwc_3_6"
        cruel_bits = 143

    if run == 2:
        N = 256
        Q = 842779
        data_folder = "/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n256_logq20/all_data/binary_secrets_hw_29_52_hwc_4_7"
        cruel_bits = 34

    if run == 3:
        N = 512
        Q = 179067461
        data_folder = "/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n512_logq28/all_data/binary_secrets_hw_8_20_hwc_4_8"
        cruel_bits = 224

    if run == 4:
        N = 512
        Q = 2199023255531
        data_folder = "/checkpoint/albealfa/dumped/lwe_consolidated_datasets/n512_logq41/all_data/binary_secrets_hw_56_95_hwc_5_8"
        cruel_bits = 46

    other_params = data_folder.split("/")[-1].split("_")
    hamming_weight = int(other_params[3])
    hamming_weight_cruel = int(other_params[6])

    d = dict(N=N, Q=Q, data_folder=data_folder, cruel_bits=cruel_bits)
    params = Namespace(**d)

    a = np.load(os.path.join(params.data_folder, "train_A.npy"), mmap_mode="r")[:size].copy()
    b = np.load(os.path.join(params.data_folder, f"train_b_hw_{hamming_weight}_hwc_{hamming_weight_cruel}_seed_0.npy"), mmap_mode="r")[:size].copy()
    secret = np.load(os.path.join(params.data_folder, f"secret_hw_{hamming_weight}_hwc_{hamming_weight_cruel}_seed_0.npy"))
    err = b - a @ secret
    a = a[..., cruel_bits:]
    a = torch.from_numpy(a).to(torch.float32).cuda()
    err = torch.from_numpy(err).to(torch.float32).cuda()

    for rng_seed in range(5):
        for hw_cool in [60, 70, 80]:
            params.hw_cool = hw_cool
            rng = np.random.default_rng(rng_seed)
            secret = torch.zeros(params.N - params.cruel_bits, dtype=torch.float32, device="cuda")
            guess = deepcopy(secret)

            cool_idxs = rng.choice(params.N - cruel_bits, size=hw_cool, replace=False)
            secret[cool_idxs] = 1
            b = a @ secret + err

            linear_bad = linear(a, b, params, guess, secret, size)
            stepwise_standard_bad = linear_secret_backward_reduction(a, b, params, guess, secret, size, use_dual_algo=False)
            stepwise_dual_bad = linear_secret_backward_reduction(a, b, params, guess, secret, size, use_dual_algo=True)
            with open("log_file_v3.txt", "a") as f:
                print(N, Q, hw_cool, rng_seed, size, linear_bad, stepwise_standard_bad, stepwise_dual_bad, file=f)


if __name__ == "__main__":
    for size in [1_000_000, 2_000_000, 4_000_000]:
        parameter_choose(run=4, size=size)
