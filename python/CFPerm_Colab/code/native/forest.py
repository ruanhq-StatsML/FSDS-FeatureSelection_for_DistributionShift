"""Single-output, dense Gaussian CFPerm RF. Uses scikit-learn 1.8.0 CART."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from sklearn.tree._criterion import MSE
from sklearn.tree._splitter import BestSplitter
from sklearn.tree._tree import DepthFirstTreeBuilder, Tree

NTREE = 150
INT_MAX = np.iinfo(np.int32).max
ONE = np.ones(1, dtype=np.intp)


class _FirstDraw:
    """BestSplitter.init takes one randint from the tree's fresh RNG."""

    __slots__ = ("draw",)

    def __init__(self, draw):
        self.draw = draw

    def randint(self, low, high):
        if low != 0 or high != INT_MAX:
            raise RuntimeError("Unexpected tree RNG call")
        return self.draw


@lru_cache(maxsize=32)
def _seeds(seed):
    rng = np.random.RandomState(seed)
    seeds = rng.randint(INT_MAX, size=NTREE)
    draws = []
    for tree_seed in seeds:
        rng.seed(tree_seed)
        draws.append(_FirstDraw(rng.randint(INT_MAX)))
    return seeds, draws


@lru_cache(maxsize=96)
def _bootstrap(n, seed):
    seeds, draws = _seeds(seed)
    rng = np.random.RandomState(0)
    weights = np.empty((NTREE, n), dtype=np.float64)
    for k, tree_seed in enumerate(seeds):
        rng.seed(tree_seed)
        idx = rng.randint(0, n, n, dtype=np.int32)
        weights[k] = np.bincount(idx, minlength=n)
    return tuple(zip(draws, weights))


class Forest:
    def __init__(self, estimators):
        self.estimators_ = estimators

    def predict(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        pred = np.zeros(len(X), dtype=np.float64)
        for estimator in self.estimators_:
            pred += estimator.tree_.predict(X).ravel()
        return pred / NTREE


def rf(X, y, seed):
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.ascontiguousarray(y, dtype=np.float64).reshape(-1, 1)
    n, p = X.shape
    if len(y) != n or not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("Invalid inputs for CFPerm forest")
    leaf = max(1, round(np.sqrt(n) / 2))
    mtry = max(1, round(p / 3))
    estimators = []
    for rng, weights in _bootstrap(n, int(seed)):
        splitter = BestSplitter(MSE(1, n), mtry, leaf, 0.0, rng, None)
        builder = DepthFirstTreeBuilder(splitter, 2 * leaf, leaf, 0.0, INT_MAX, 0.0)
        tree = Tree(p, ONE, 1)
        builder.build(tree, X, y, weights, None)
        estimators.append(SimpleNamespace(tree_=tree))
    return Forest(estimators)
