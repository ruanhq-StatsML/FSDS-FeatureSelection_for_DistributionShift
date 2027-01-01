"""Exact Shapley values of whole time bins for sklearn scalar regression forests.

v(S) is the mean model prediction over a finite training background. Each missing
time bin comes from the same reference path. A leaf's indicator is one exactly
when every bin in P uses the query and every bin in N uses the reference.
For j in P its marginal weight is 1 / (|P| choose(|P|+|N|, |P|)).
For j in N the corresponding weight is -1 / (|N| choose(|P|+|N|, |P|)).
Repeated decisions on one bin must respect the same choice on a path.
"""

from math import comb
import numpy as np
from numba import njit


@njit
def _one_tree(
    left, right, feature, threshold, value, x, bg, weights, width, out, depth
):
    steps = out.shape[1]
    stack = np.empty((depth + 2, 3), dtype=np.int64)
    for i in range(len(x)):
        for row in range(len(bg)):
            top = 0
            stack[top, 0] = stack[top, 1] = stack[top, 2] = 0
            while top >= 0:
                node, yes, no = stack[top, 0], stack[top, 1], stack[top, 2]
                top -= 1
                while left[node] >= 0:
                    f = feature[node]
                    bit = 1 << (f // width)
                    q = left[node] if x[i, f] <= threshold[node] else right[node]
                    b = left[node] if bg[row, f] <= threshold[node] else right[node]
                    if q == b or yes & bit:
                        node = q
                    elif no & bit:
                        node = b
                    else:
                        top += 1
                        stack[top, 0] = b
                        stack[top, 1] = yes
                        stack[top, 2] = no | bit
                        yes |= bit
                        node = q
                if yes | no:
                    a = bcount = 0
                    for j in range(steps):
                        a += (yes >> j) & 1
                        bcount += (no >> j) & 1
                    inc = value[node] * weights[a, bcount]
                    dec = value[node] * weights[bcount, a]
                    for j in range(steps):
                        if (yes >> j) & 1:
                            out[i, j] += inc
                        elif (no >> j) & 1:
                            out[i, j] -= dec


def group_shap(model, x, background, steps=10):
    """Return a scalar reference value and an n by steps signed matrix in bp."""
    x, bg = [np.ascontiguousarray(z, dtype=np.float32) for z in (x, background)]
    if not (
        x.ndim == bg.ndim == 2
        and x.shape[1] == bg.shape[1] == model.n_features_in_
        and 1 <= steps <= 60
        and x.shape[1] % steps == 0
        and len(bg) > 0
        and model.n_outputs_ == 1
        and np.isfinite(x).all()
        and np.isfinite(bg).all()
    ):
        raise ValueError(
            "Need finite, equally spaced feature blocks for a scalar forest"
        )
    weights = np.zeros((steps + 1, steps + 1))
    for a in range(1, steps + 1):
        for b in range(steps + 1 - a):
            weights[a, b] = 1 / (a * comb(a + b, a))
    phi = np.zeros((len(x), steps))
    for est in model.estimators_:
        t = est.tree_
        _one_tree(
            t.children_left,
            t.children_right,
            t.feature,
            t.threshold,
            t.value[:, 0, 0],
            x,
            bg,
            weights,
            x.shape[1] // steps,
            phi,
            t.max_depth,
        )
    phi /= len(bg) * len(model.estimators_)
    base = float(np.mean(model.predict(bg)))
    np.testing.assert_allclose(
        base + phi.sum(1), model.predict(x), atol=1e-7, rtol=1e-7
    )
    return base, phi


def enumerate_one(model, row, background, steps=10):
    """Slow oracle for a single row. Enumerate all 2**steps coalitions."""
    if not 1 <= steps <= 12:
        raise ValueError("Enumeration is reserved for small tests")
    bg = np.asarray(background).reshape(len(background), steps, -1)
    row = np.asarray(row).reshape(steps, -1)
    bits = np.arange(1 << steps)
    keep = ((bits[:, None] >> np.arange(steps)) & 1).astype(bool)
    masked = np.where(keep[:, None, :, None], row[None, None, :, :], bg[None, :, :, :])
    v = (
        model.predict(masked.reshape(len(bits) * len(bg), -1))
        .reshape(len(bits), len(bg))
        .mean(axis=1)
    )
    size = keep.sum(axis=1)
    ans = np.zeros(steps)
    for j in range(steps):
        for s in bits[~keep[:, j]]:
            ans[j] += (v[s | (1 << j)] - v[s]) / (steps * comb(steps - 1, int(size[s])))
    return ans
