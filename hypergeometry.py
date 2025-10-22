import math
import numpy as np


def log_comb(h: int, k: int) -> float:
    if k < 0 or k > h:
        return float("-inf")
    if k == 0 or k == h:
        return 0.0
    k = min(k, h - k)
    return sum(math.log(h - i) for i in range(k)) - sum(math.log(i + 1) for i in range(k))


def hypergeom_pmf(k: int, cruel_size: int, h: int, N: int) -> float:
    if not all(isinstance(x, int) for x in [k, cruel_size, h, N]):
        raise ValueError("All parameters must be integers")
    if N < 0 or cruel_size < 0 or h < 0 or k < 0:
        raise ValueError("All parameters must be non-negative")
    if cruel_size > N:
        raise ValueError("cruel_size cannot be greater than N")
    if h > N:
        raise ValueError("h cannot be greater than N")
    if k > cruel_size or k > h or h - k > N - cruel_size:
        return 0.0
    log_p = log_comb(cruel_size, k) + log_comb(N - cruel_size, h - k) - log_comb(N, h)
    return np.exp(log_p).round(3)


def hypergeom_pmf_vectorized(cruel_size: int, h: int, N: int) -> np.ndarray:
    # print(f"{N=}, {cruel_size=}, {h=}")
    print(",".join(map(str, [hypergeom_pmf(k, cruel_size, h, N) for k in range(0, cruel_size + 1)])))
    # print("---")


if __name__ == "__main__":
    # N = 256, logQ = 12
    # hypergeom_pmf_vectorized(N=256, cruel_size=143, h=10)
    # hypergeom_pmf_vectorized(N=256, cruel_size=143, h=12)
    # hypergeom_pmf_vectorized(N=256, cruel_size=143, h=14)

    # N = 256, logQ = 20
    # hypergeom_pmf_vectorized(N=256, cruel_size=34, h=33)
    # hypergeom_pmf_vectorized(N=256, cruel_size=34, h=30)
    # hypergeom_pmf_vectorized(N=256, cruel_size=34, h=35)
    # hypergeom_pmf_vectorized(N=256, cruel_size=34, h=40)
    # hypergeom_pmf_vectorized(N=256, cruel_size=34, h=45)
    # hypergeom_pmf_vectorized(N=256, cruel_size=34, h=50)
    # hypergeom_pmf_vectorized(N=256, cruel_size=34, h=55)
    # hypergeom_pmf_vectorized(N=256, cruel_size=34, h=60)
    # hypergeom_pmf_vectorized(N=256, cruel_size=34, h=65)
    # hypergeom_pmf_vectorized(N=256, cruel_size=34, h=70)
    # hypergeom_pmf_vectorized(N=256, cruel_size=34, h=75)
    # hypergeom_pmf_vectorized(N=256, cruel_size=34, h=80)

    # N = 512, logQ = 28
    # hypergeom_pmf_vectorized(N=512, cruel_size=224, h=10)
    # hypergeom_pmf_vectorized(N=512, cruel_size=224, h=12)
    # hypergeom_pmf_vectorized(N=512, cruel_size=224, h=14)

    # N = 512, logQ = 41
    # hypergeom_pmf_vectorized(N=512, cruel_size=46, h=60)
    # hypergeom_pmf_vectorized(N=512, cruel_size=46, h=63)
    # hypergeom_pmf_vectorized(N=512, cruel_size=46, h=65)
    # hypergeom_pmf_vectorized(N=512, cruel_size=46, h=70)
    # hypergeom_pmf_vectorized(N=512, cruel_size=46, h=75)
    # hypergeom_pmf_vectorized(N=512, cruel_size=46, h=80)
    # hypergeom_pmf_vectorized(N=512, cruel_size=46, h=85)

    # N = 1024, logQ = 26
    hypergeom_pmf_vectorized(N=1024, cruel_size=750, h=6)
    hypergeom_pmf_vectorized(N=1024, cruel_size=750, h=7)
    hypergeom_pmf_vectorized(N=1024, cruel_size=750, h=8)
    hypergeom_pmf_vectorized(N=1024, cruel_size=750, h=9)
    hypergeom_pmf_vectorized(N=1024, cruel_size=750, h=10)
    hypergeom_pmf_vectorized(N=1024, cruel_size=750, h=11)
    hypergeom_pmf_vectorized(N=1024, cruel_size=750, h=12)
