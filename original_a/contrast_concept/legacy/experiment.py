"""Direct regression for three shifted variables. No pseudo-outcome model."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge, Lasso

import synthetic_DGP as repo
from linear_fsds import node_matrix
from nl_data import sample, SEEDS

ROOT = Path(__file__).resolve().parent
CASES = ['linear', 'quadratic', 'interaction', 'mixed', 'gated']
SNR = [.1, .01, .001, .0001, 1e-5, 1e-6, 1e-7]
GRID = list(product(CASES, SNR)) + [('zero', 0.)]
MODELS = ['Lasso', 'Debiased Lasso', 'Ridge 0.2', 'Ridge 5000']
BASES = ['raw', 'squares', 'full']
ROUTES = ['gap', 'correction']


def generate(seed):
    """Reuse the five shifts, coupled noise and zero-shift control from the benchmark."""
    X, Y, W, tau = sample(seed)
    repo.SHIFTED_FEATURES = np.arange(3)
    mixed = repo.nonlinear_delta(X, np.random.default_rng([seed, 912]))
    a, b, c = X[:, :3].T
    h = np.stack([mixed, np.sin(a) * np.tanh(b) * np.sign(c)])
    target = h[:, W == 1]
    h = (h - target.mean(1, keepdims=True)) / target.std(1, keepdims=True)
    signal = np.vstack([tau[[0, 5, 10]] / np.sqrt(.1), h])
    shift = np.vstack([g * np.sqrt(r) for g in signal for r in SNR] + [np.zeros(len(X))])
    return X, Y[-1] + W * shift, W


def basis(X, name):
    if name == 'raw':
        return X
    Z = np.column_stack([X, (X**2 - 1) / np.sqrt(2)])
    if name == 'squares':
        return Z
    j, k = np.triu_indices(X.shape[1], 1)
    return np.column_stack([Z, X[:, j] * X[:, k]])


def group_score(beta, p):
    """Report one score per original feature. Both parents receive the pair coefficient."""
    if beta.shape[-1] == p:
        return abs(beta)
    energy = beta[..., :p]**2 + beta[..., p:2*p]**2
    if beta.shape[-1] > 2*p:
        j, k = np.triu_indices(p, 1)
        for t, (a, b) in enumerate(zip(j, k)):
            energy[..., a] += beta[..., 2*p+t]**2
            energy[..., b] += beta[..., 2*p+t]**2
    return np.sqrt(energy)


def slopes(Z, Y):
    """Each row of Y is one response. Use the same starting Lasso before debiasing."""
    A, center = node_matrix(Z, np.ones(len(Z)), alpha=.1)
    lasso = Lasso(alpha=.2, max_iter=10000, tol=1e-6)
    B = np.stack([lasso.fit(Z, y).coef_.copy() for y in Y])
    error = Y - Y.mean(1, keepdims=True) - B @ (Z-center).T
    ridge = [np.atleast_2d(Ridge(alpha=a).fit(Z, Y.T).coef_) for a in (.2, 5000.)]
    return np.stack([B, B + error @ A, *ridge])


def run(seed):
    start = perf_counter()
    dest = ROOT/'fits'/f's{seed}.npz'
    if dest.exists():
        return
    X, Y, W = generate(seed)
    x0, x1 = X[W == 0], X[W == 1]
    y0, y1 = Y[0, W == 0], Y[:, W == 1]
    offset = Ridge(alpha=.2).fit(x0, y0).predict(x1)
    result, coef = [], {}
    with warnings.catch_warnings(record=True) as logs:
        warnings.simplefilter('always')
        for name in BASES:
            b0 = slopes(basis(x0, name), y0[None])
            b1, corr = np.split(slopes(basis(x1, name), np.vstack([y1, y1-offset])), 2, axis=1)
            coef[name] = np.stack([b1-b0, corr])
            result.append(group_score(coef[name], X.shape[1]))
    score = np.stack(result, axis=1)
    assert score.shape == (2, 3, 4, 36, 20) and np.isfinite(score).all()
    temp = dest.with_suffix('.tmp.npz')
    np.savez_compressed(temp, score=score, seed=seed, seconds=perf_counter()-start,
                        warnings=[str(w.message) for w in logs], **coef)
    temp.replace(dest)
    print(seed, round(perf_counter()-start, 2), len(logs), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('-w', type=int, default=4)
    parser.add_argument('--seeds', type=int, default=100)
    args = parser.parse_args()
    (ROOT/'fits').mkdir(exist_ok=True)
    Parallel(n_jobs=args.w, batch_size=1)(delayed(run)(s) for s in SEEDS[:args.seeds])
