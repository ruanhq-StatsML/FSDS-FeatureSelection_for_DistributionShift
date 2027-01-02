"""Generate a nonlinear dependence-shift benchmark with exact feature-level truth."""
import numpy as np
import pandas as pd


def draw_block(n, k, a, h, rng):
    """Sample density 1 + a * product(h(u_i)) on [0,1]^k by rejection."""
    chunks, count = [], 0
    while count < n:
        u = rng.random((max(1000, 2 * (n - count)), k))
        keep = rng.random(len(u)) < (1 + a * h(u).prod(axis=1)) / (1 + abs(a))
        chunks.append(u[keep])
        count += keep.sum()
    return np.concatenate(chunks)[:n]


def generate(n=6000, seed=2026):
    rng = np.random.default_rng(seed)
    step = lambda u: np.where(u >= .5, 1., -1.)
    sine = lambda u: np.sin(2 * np.pi * u)
    tail = lambda u: np.where(abs(u - .5) >= .25, 1., -1.)
    batches = []
    for a in (.8, -.8):
        x = np.column_stack([
            draw_block(n, 3, a, step, rng),    # X1-X3: high-order dependence reversal
            draw_block(n, 2, a, sine, rng),    # X4-X5: smooth nonlinear reversal
            draw_block(n, 2, a, tail, rng),    # X6-X7: conditional shape only
            draw_block(n, 3, .6, step, rng),   # X8-X10: stable dependence
            rng.random((n, 2)),               # X11-X12: independent noise
        ])
        batches.append(pd.DataFrame(x, columns=[f"X{i}" for i in range(1, 13)]))
    truth = pd.DataFrame({
        "feature": batches[0].columns,
        "D_true": [1.6**2/16]*3 + [1.6**2/(8*np.pi**2)]*2 + [0.]*7,
        "conditional_mean_shift": [True]*5 + [False]*7,
        "conditional_distribution_shift": [True]*7 + [False]*5,
        "mechanism": ["three-way reversal"]*3 + ["smooth nonlinear reversal"]*2
                     + ["conditional shape only"]*2 + ["stable dependence"]*3 + ["independent noise"]*2,
    })
    return *batches, truth
