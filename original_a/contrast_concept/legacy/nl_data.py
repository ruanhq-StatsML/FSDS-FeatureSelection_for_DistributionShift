"""Matched changes of three predictors. All covariates and noise are fixed by seed."""
import numpy as np
from CFPerm_AB_DGP import dgp

SEEDS = range(8126000, 8126100)
DIMS = [20, 120, 1020]
SNR = np.array([.1, .01, .001, .0001, .00001])
CASES = ['linear', 'quadratic', 'interaction']
GRID = [(case, r) for case in CASES for r in SNR] + [('zero', 0.)]


def sample(seed, p = 20):
    x, y, w = dgp('N0', seed = seed)
    if p > 20:
        rng = np.random.default_rng([seed, 381])
        x = np.column_stack([x, rng.normal(size = (p - 20, len(w))).T])
    a, b, c = x[:, :3].T
    signal = np.stack([(a + b + c) / np.sqrt(3),
                       (a*a + b*b + c*c - 3) / np.sqrt(6),
                       (a*b + b*c + c*a) / np.sqrt(3)])
    tau = (signal[:, None, :] * np.sqrt(SNR)[None, :, None]).reshape(-1, len(w))
    tau = np.vstack([tau, np.zeros(len(w))])
    return x, y + w * tau, w, tau
