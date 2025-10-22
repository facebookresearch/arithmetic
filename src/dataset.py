from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch
import math
import os


class ModDataset(Dataset):
    def __init__(self, params, train_eval_test_type, size, epoch=0):
        self.params = params
        self.train_eval_test_type = train_eval_test_type
        self.size = size
        self.is_train = train_eval_test_type == "train"
        self.epoch = epoch
        if not self.is_train:
            self.sampled = 0
        if self.is_train:
            sample_strategies = ["uniform"]
            if self.params.s1_repetition > 0.0:
                sample_strategies.append("s1")
        else:
            sample_strategies = ["uniform"]
        self.A_files = {}
        for idx, sample_strategy in enumerate(sample_strategies):
            if sample_strategy == "s1":
                A_file_name = os.path.join(self.params.s1_folder, "train_A.npy")
            else:
                # super temporary stuff to run Emily data, will modify later
                if self.train_eval_test_type == "train":
                    A_file_name = os.path.join(self.params.data_folder, "train_A.npy")
                elif self.train_eval_test_type == "orig":
                    A_file_name = os.path.join(self.params.data_folder, "orig_A.npy")
                elif self.train_eval_test_type == "test":
                    A_file_name = os.path.join(self.params.data_folder, "test_A.npy")
            assert os.path.isfile(A_file_name), A_file_name
            self.A_files[idx] = np.load(A_file_name, mmap_mode="r")

            if sample_strategy != "s1":
                if self.params.reduced:
                    # super temporary stuff to run albealfa data, will modify later
                    if "albealfa" not in params.data_folder:
                        B_file_name = os.path.join(
                            self.params.data_folder,
                            self.params.data_subfolder,
                            f"{self.train_eval_test_type}_{self.params.b_type}_{self.params.hamming_weight}_{self.params.secret_seed}.npy",
                        )
                    else:
                        B_file_name = os.path.join(
                            self.params.data_folder,
                            f"{self.train_eval_test_type}_{self.params.b_type}_hw_{self.params.hamming_weight}_hwc_{self.params.hamming_weight_cruel}_seed_{self.params.secret_seed}.npy",
                        )
                    assert os.path.isfile(B_file_name), B_file_name
                    self.b_files = np.load(B_file_name, mmap_mode="r").reshape(-1)

        logq = int(np.ceil(np.log2(params.Q)))
        if logq <= 31:
            params.dtype = np.int32
        else:
            params.dtype = np.int64

    def __len__(self):
        if self.is_train:
            return math.ceil(self.size / self.params.batch_size)
        else:
            return math.ceil(self.size / self.params.batch_size_eval)

    def collate_fn(self, elements):
        a, s_k, distribution, b = zip(*elements)
        a = torch.LongTensor(np.array(a))[0]
        s_k = torch.LongTensor(np.array(s_k)).T
        distribution = torch.LongTensor(np.array(distribution)).T
        b = torch.LongTensor(np.array(b))[0]
        return a, s_k, distribution, b

    def process(self, indices, secret_keys, batch_size):
        A = np.empty(shape=(batch_size, self.params.N), dtype=self.params.dtype)
        b = np.empty(shape=(batch_size,), dtype=self.params.dtype)

        A[secret_keys == 0] = self.A_files[0][indices[secret_keys == 0], :]
        if self.is_train and self.params.s1_repetition > 0.0:
            A[secret_keys == 1] = self.A_files[1][indices[secret_keys == 1], :]
        if "no_cool" in self.params.b_type:
            A[:, ~self.params.cruel_indices] = 0

        # super temporary stuff to run Emily data, will modify later
        # will be replenished by the following:
        ### b[secret_keys == 0] = self.params.dtype(np.sum((A[secret_keys == 0] * self.params.secret), axis=1) % self.params.Q) + self.error[indices[secret_keys == 0]]
        b[secret_keys == 0] = self.b_files[indices[secret_keys == 0]]
        if self.is_train and self.params.s1_repetition > 0.0:
            b[secret_keys == 1] = self.params.dtype(np.sum(A[secret_keys == 1], axis=1) % self.params.Q)
        return A, b

    def __getitem__(self, index):
        if self.is_train:
            batch_size = self.params.batch_size
        else:
            batch_size = min(self.size - self.sampled, self.params.batch_size_eval)
        if self.is_train:
            rng = np.random.default_rng([self.params.rank, self.epoch, index, self.params.data_order_seed])
            secret_keys = rng.choice(2, size=batch_size, p=[1 - self.params.s1_repetition, self.params.s1_repetition])
            indices = np.zeros_like(secret_keys, dtype=self.params.dtype)
            distribution = np.ones_like(secret_keys, dtype=self.params.dtype) * (-1)
            # secret_keys=0 --> hard_secret
            distribution[secret_keys == 0] = np.sort(rng.choice(2, p=[self.params.p, 1 - self.params.p], size=(secret_keys == 0).sum()))
            indices[distribution == 0] = np.sort(rng.choice(self.params.S, size=(distribution == 0).sum(), replace=False))
            indices[distribution == 1] = (
                np.sort(rng.choice(self.params.data_budget - self.params.S, size=(distribution == 1).sum(), replace=False)) + self.params.S
            )
            # secret_keys=1 --> s1
            indices[secret_keys == 1] = np.sort(rng.choice(self.params.s1_budget, size=(secret_keys == 1).sum(), replace=False))
        else:
            indices = np.array([i for i in range(self.sampled, self.sampled + batch_size)])
            secret_keys = np.zeros_like(indices)  # think only about the secret key (which is 0 for the hard secret)
            distribution = np.zeros_like(indices)
            self.sampled += batch_size
        A, b = self.process(indices, secret_keys, batch_size)
        if self.is_train:
            shuffled_indices = np.arange(batch_size)
            rng.shuffle(shuffled_indices)
            A, b = A[shuffled_indices], b[shuffled_indices]
        return A, secret_keys, distribution, b


class UnreducedDataset(Dataset):
    def __init__(self, params, train_eval_test_type, size, epoch=0):
        self.params = params
        self.train_eval_test_type = train_eval_test_type
        self.size = size
        self.is_train = train_eval_test_type == "train"
        self.epoch = epoch
        logq = int(np.ceil(np.log2(params.Q)))
        if logq <= 31:
            params.dtype = np.int32
        else:
            params.dtype = np.int64
        self._init_data()
        if not self.is_train:
            self.sampled = 0

    def _init_data(self):
        rng = np.random.default_rng(self.params.secret_seed)
        if self.is_train:
            total_to_sample = self.params.data_budget
        else:
            total_to_sample = self.size
        self.X = rng.random(size=total_to_sample)
        self.error = self.params.dtype(rng.normal(scale=self.params.sigma, size=total_to_sample).round())

    def __len__(self):
        if self.is_train:
            return math.ceil(self.size / self.params.batch_size)
        else:
            return math.ceil(self.size / self.params.batch_size_eval)

    def collate_fn(self, elements):
        a, s_k, distribution, b = zip(*elements)
        a = torch.LongTensor(np.array(a))[0]
        s_k = torch.LongTensor(np.array(s_k)).T
        distribution = torch.LongTensor(np.array(distribution)).T
        b = torch.LongTensor(np.array(b))[0]
        return a, s_k, distribution, b

    def process(self, indices, batch_size):
        t = self.X[indices].copy()
        eps = self.error[indices].copy()
        A = np.empty(shape=(self.params.N, batch_size), dtype=self.params.dtype)
        for i in range(self.params.N):
            A[i] = (t * self.params.Q).astype(self.params.dtype)
            t = t * self.params.Q - A[i]
        A = A.transpose()
        b = ((A * self.params.secret).sum(axis=1) + eps) % self.params.Q
        return A, b

    def __getitem__(self, index):
        if self.is_train:
            batch_size = self.params.batch_size
        else:
            batch_size = min(self.size - self.sampled, self.params.batch_size_eval)
        if self.is_train:
            rng = np.random.default_rng([self.params.rank, self.epoch, index, self.params.data_order_seed])
            indices = np.sort(rng.choice(self.params.data_budget, size=batch_size, replace=False))            
        else:
            indices = np.array([i for i in range(self.sampled, self.sampled + batch_size)])
            self.sampled += batch_size
        secret_keys = np.zeros_like(indices)  # think only about the secret key (which is 0 for the hard secret)
        distribution = np.zeros_like(indices)
        A, b = self.process(indices, batch_size)
        if self.is_train:
            shuffled_indices = np.arange(batch_size)
            rng.shuffle(shuffled_indices)
            A, b = A[shuffled_indices], b[shuffled_indices]
        return A, secret_keys, distribution, b


def data_gen(params, train_eval_test_type):
    if train_eval_test_type == "train":
        size = params.batch_size * params.steps_per_epoch * params.epochs
    elif train_eval_test_type == "orig":
        size = 4 * params.N
    elif train_eval_test_type == "test":
        size = params.test_size
    if params.reduced:
        dataset = ModDataset(params=params, train_eval_test_type=train_eval_test_type, size=size)
    else:
        dataset = UnreducedDataset(params=params, train_eval_test_type=train_eval_test_type, size=size)
    return DataLoader(dataset, batch_size=1, shuffle=False, timeout=0, pin_memory=True, collate_fn=dataset.collate_fn)
