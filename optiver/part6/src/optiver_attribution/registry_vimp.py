"""Rank whole feature trajectories with a name/fit/predict registry entry."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .forest_vimp import blocks
from .model import rmspe, SEED


def rank_model(model0, x_train, y_train, x_test, y_test, feature_names,
               *, flatten=True, seed=SEED, repeats=12, workers=1):
    """Return the fitted object and global permutation scores on a held-out panel.

    Inputs have shape (samples, time bins, channels). Both targets must be
    positive, one per row, and in the same units. Select flatten=False only
    for a registry entry accepting sequences and a scalar outcome.
    Use workers=1 unless the adapter supports concurrent calls to predict.
    """
    train, test = np.asarray(x_train), np.asarray(x_test)
    yt, y = np.asarray(y_train, float).ravel(), np.asarray(y_test, float).ravel()
    if train.ndim != 3 or test.ndim != 3 or train.shape[1:] != test.shape[1:]:
        raise ValueError("Expected matching three-dimensional panels")
    names = list(feature_names)
    if len(names) != test.shape[2] or len(set(names)) != len(names):
        raise ValueError("Need one unique name per channel")
    if len(yt) != len(train) or len(y) != len(test) or repeats < 2:
        raise ValueError("Expected one outcome per row and at least two repeats")
    if not np.isfinite(yt).all() or (yt <= 0).any():
        raise ValueError("Invalid training target")

    def design(a):
        return a.reshape(len(a), -1) if flatten else a

    fitted = model0["fit"](design(train), yt, seed=seed)

    def predict(a):
        p = np.asarray(model0["predict"](fitted, design(a)), float).ravel()
        if p.shape != y.shape or not np.isfinite(p).all():
            raise ValueError("Need a finite scalar prediction per test row")
        return p

    baseline = rmspe(y, predict(test))
    rng = np.random.default_rng(seed)
    schedule = [rng.permutation(len(test)) for _ in range(repeats)]

    def evaluate(item):
        kind, name, cols = item
        work = test.copy(order="C")
        matrix = work.reshape(len(work), -1)
        source = matrix[:, cols].copy()
        changes = []
        for idx in schedule:
            matrix[:, cols] = source[idx]
            changes.append(rmspe(y, predict(work)) - baseline)
        return dict(kind=kind, feature=name, rmspe=baseline,
                    vimp=np.mean(changes), perm_sd=np.std(changes, ddof=1))

    items = list(blocks(names, test.shape[1]))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tab = pd.DataFrame(pool.map(evaluate, items))
    tab["rank"] = tab.groupby("kind").vimp.rank(ascending=False, method="min").astype(int)
    return fitted, tab.sort_values(["kind", "rank"]).reset_index(drop=True)
