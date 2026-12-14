import numpy as np
from sklearn.model_selection import TimeSeriesSplit


def _get_temporal_splits(n, n_splits=3, isolation_size=0):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    splits = []
    for train_idx, test_idx in tscv.split(np.arange(n)):
        if isolation_size > 0:
            t_start, t_end = test_idx[0], test_idx[-1]
            mask = ~((train_idx >= t_start - isolation_size) & (train_idx < t_start)) & \
                   ~((train_idx > t_end) & (train_idx <= t_end + isolation_size))
            train_idx = train_idx[mask]
        splits.append((train_idx, test_idx))
    return splits

#Permutation within each of the block
def block_permute(arr, block_size, rng):
    n = len(arr)
    blocks = [arr[i:i+block_size] for i in range(0, n, block_size)]
    rng.shuffle(blocks)
    return np.concatenate(blocks)[:n]