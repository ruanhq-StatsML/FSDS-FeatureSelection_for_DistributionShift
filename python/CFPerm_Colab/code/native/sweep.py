from ctypes import CDLL, c_int
from pathlib import Path
from functools import lru_cache
import numpy as np
from numpy.ctypeslib import ndpointer

i32 = ndpointer(np.int32, flags="C_CONTIGUOUS")
f32 = ndpointer(np.float32, flags="C_CONTIGUOUS")
f64 = ndpointer(np.float64, flags="C_CONTIGUOUS")


@lru_cache(maxsize=1)
def kernel():
    lib = CDLL(str(Path(__file__).with_suffix(".so.kernel")))
    f = lib.sweep
    f.argtypes = [f32, f32, c_int, c_int, i32, i32, i32, i32, f64, f64, f64, f64]
    f.restype = c_int
    return f


def packed(forest):
    if hasattr(forest, "n_nodes"):
        return forest.n_nodes, forest.left, forest.right, forest.feature, forest.threshold, forest.value
    trees = [t.tree_ for t in forest.estimators_]
    n_nodes = np.array([len(t.children_left) for t in trees], np.int32)
    ptr = [np.empty((len(trees), 128), dtype=np.int32 if i < 3 else np.float64) for i in range(5)]
    for i, t in enumerate(trees):
        for q, src in zip(ptr, (t.children_left, t.children_right, t.feature, t.threshold, t.value[:, 0, 0])):
            q[i, : len(src)] = src
    return n_nodes, *ptr


def sweep(forest, X, target, Z):
    n = len(X)
    X = np.ascontiguousarray(X, dtype=np.float32)
    assert X.shape == (n, 20) and Z.shape == (n, 20, 50)
    delta = np.empty((n, 20, 50))
    pred = np.empty(n)
    a = packed(forest)
    assert a[0].shape == (150,) and all(q.shape == (150, 128) for q in a[1:])
    if kernel()(X, Z, n, 150, *a, delta, pred):
        raise ValueError("invalid tree size")
    err = pred - target
    return np.mean(delta * (2 * err[:, None, None] + delta), axis=(0, 2))
