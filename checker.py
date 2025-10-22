import numpy as np
import os

# path = "/large_experiments/ai4science/ai4crypto/data/icml2024/A_b_512_41_omega10_verde/binary_45_70"
# subpath = "secrets"
# N = 512
# Q = 2199023255531
# n_cruel = 46
# h_we_care = 63

path = "/large_experiments/ai4science/ai4crypto/data/afterverde/A_b_256_20_omega10"
subpath = "binary"
N = 256
Q = 842779
n_cruel = 40
h_we_care = 33

# DO NOT USE IT!
# path = "/checkpoint/ewenger/cathy_files/afterverde/A_b_256_12_fast"
# N = 256
# Q = 3329
# n_cruel = 144

# DO NOT USE IT!
# path = "/large_experiments/ai4science/ai4crypto/data/icml2024/A_b_512_41_omega10_different_tinyA/binary_45_75"
# N = 512
# Q = 2199023255531
# n_cruel = 75

# DO NOT USE IT!
# path = "/large_experiments/ai4science/ai4crypto/data/icml2024/A_b_512_41_omega10/binary_45_70"
# N = 512
# Q = 2199023255531
# n_cruel = 75

################################################
################################################
##############  USE IT!  #######################
################################################
################################################
path = "/large_experiments/ai4science/ai4crypto/data/afterverde/A_b_256_12_omega10"
N = 256
Q = 3329
n_cruel = 143

################################################
################################################
##############  USE IT!  #######################
################################################
################################################
path = "/large_experiments/ai4science/ai4crypto/data/icml2024/A_b_512_41_omega10_verde/binary_45_70"
N = 512
Q = 2199023255531
n_cruel = 46

n_cruel = None


def centered(arr, q):
    arr = arr.copy()
    arr[arr > q // 2] -= q
    return arr


if n_cruel is None:
    train_A_old = np.load(f"{path}/train_A.npy", mmap_mode="r")[:1000000]
    orig_A = np.load(f"{path}/orig_A.npy")
    train_A_old_std = centered(train_A_old, Q).std(axis=0)
    orig_A_std = centered(orig_A, Q).std()
    cruel_bits = train_A_old_std > 0.5 * orig_A_std
    print(",".join(map(str, train_A_old_std.tolist())))
    print(orig_A_std)
    print(cruel_bits.sum())
else:
    cruel_bits = np.array([1 for _ in range(n_cruel)] + [0 for _ in range(N - n_cruel)])

    for file in os.listdir(f"{path}/{subpath}"):
        if file.startswith(f"secret_{h_we_care}"):
            secret = np.load(f"{path}/{subpath}/{file}")
            print((secret * cruel_bits).sum())
