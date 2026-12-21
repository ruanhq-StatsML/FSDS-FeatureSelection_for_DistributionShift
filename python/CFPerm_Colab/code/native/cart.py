"""Bitset accelerated CART for the dense Gaussian pilot."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from . import forest

NTREE = forest.NTREE
CAP = 128
lib = ct.CDLL(str(Path(__file__).with_name("libcart.so")))
lib.fit_cart.argtypes = [ct.c_int] * 5 + [ct.c_void_p] * 10
lib.fit_cart.restype = ct.c_int
lib.predict_cart.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 7
lib.predict_cart.restype = None


@lru_cache(maxsize=64)
def _cache(n, seed):
    weights = np.empty((NTREE, n), np.float64)
    seeds = np.empty(NTREE, np.uint32)
    for i, (rng, w) in enumerate(forest._bootstrap(n, seed)):
        weights[i] = w
        seeds[i] = rng.draw
    return weights, seeds


class Forest:
    def __init__(self, p):
        self.p = p
        self.left = np.zeros((NTREE, CAP), np.int32)
        self.right = np.zeros_like(self.left)
        self.feature = np.zeros_like(self.left)
        self.threshold = np.zeros((NTREE, CAP))
        self.value = np.zeros_like(self.threshold)
        self.n_nodes = np.empty(NTREE, np.int32)
        self.ptrs = [a.ctypes.data for a in (self.left, self.right, self.feature, self.threshold, self.value)]

    def predict(self, X):
        X = np.ascontiguousarray(X, np.float32)
        n, p = X.shape
        if p != self.p:
            raise ValueError("Unexpected columns")
        out = np.zeros(n)
        lib.predict_cart(n, p, NTREE, X.ctypes.data, *self.ptrs, out.ctypes.data)
        return out / NTREE

    @property
    def estimators_(self):
        return [
            SimpleNamespace(
                tree_=SimpleNamespace(
                    children_left=self.left[i, :n],
                    children_right=self.right[i, :n],
                    feature=self.feature[i, :n],
                    threshold=self.threshold[i, :n],
                    value=self.value[i, :n, None, None],
                )
            )
            for i, n in enumerate(self.n_nodes)
        ]


def rf(X, y, seed):
    X = np.ascontiguousarray(X, np.float32)
    y = np.ascontiguousarray(y, np.float64).ravel()
    n, p = X.shape
    if len(y) != n or not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("Expected finite training data")
    w, s = _cache(n, int(seed))
    f = Forest(p)
    f.fallback = lib.fit_cart(
        n,
        p,
        NTREE,
        max(1, round(np.sqrt(n) / 2)),
        max(1, round(p / 3)),
        X.ctypes.data,
        y.ctypes.data,
        w.ctypes.data,
        s.ctypes.data,
        *f.ptrs,
        f.n_nodes.ctypes.data,
    )
    if f.fallback:
        model = forest.rf(X, y, seed)
        for k, est in enumerate(model.estimators_):
            t = est.tree_
            j = t.node_count
            f.n_nodes[k] = j
            f.left[k, :j] = t.children_left
            f.right[k, :j] = t.children_right
            f.feature[k, :j] = t.feature
            f.threshold[k, :j] = t.threshold
            f.value[k, :j] = t.value[:, 0, 0]
    return f
