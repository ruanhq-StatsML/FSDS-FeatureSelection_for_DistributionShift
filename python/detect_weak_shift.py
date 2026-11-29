"""Can we DETECT sparse weak concept drift when we cannot LOCATE it?  (p = 15000, n_exist = n_new = 750, no PCA)

Global test  H0: P(Y | X) is the same in both batches   vs   H1: it changed on a sparse set D of features.

Per-feature statistics: z_j = standardised difference of the marginal slope of Y on x_j between the batches (lin) and the
same for the centred square x_j^2 - 1 (quad).  Global statistics built from the 2p numbers:
  max   : max |z|                       (optimal for very sparse, strong signals; = support recovery at the Bonferroni level)
  HC    : Donoho-Jin higher criticism   (optimal for sparse, weak signals)
  sumsq : sum z^2                       (optimal for dense, weak signals)
  oracle: sum_{j in D} z_j^2            (knows the support: the best any procedure could hope for)
All are calibrated by permuting the batch labels of the pooled (X, Y) rows (exact under H0 when P(X) is unchanged,
no distributional assumption on z), B permutations; level 0.05.
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import ndtr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark_ultrahigh_dim as bu  # noqa: E402


def group_sums(A, g):
    return g @ A


class Stats:
    def __init__(self, X, y, n1):
        X = np.clip((X - X.mean(0)) / (X.std(0) + 1e-8), -6, 6)
        W = X**2
        W = (W - W.mean(0)) / (W.std(0) + 1e-8)
        y = (y - y.mean()) / y.std()
        self.n, self.n1, self.p = len(y), n1, X.shape[1]
        self.y = y
        self.blocks = []
        for M in (X, W):
            M = M.astype(np.float32)
            self.blocks.append(
                dict(
                    M=M,
                    MM=M * M,
                    MY=M * y[:, None].astype(np.float32),
                    tot=(M.sum(0), (M * M).sum(0), (M * y[:, None].astype(np.float32)).sum(0)),
                )
            )

    def z(self, g):
        """g: 0/1 float32 indicator of batch 1 (length n). Returns concatenated slope-difference z-scores of both blocks."""
        n1, n2 = g.sum(), self.n - g.sum()
        y = self.y
        gy = float(g @ y)
        gyy = float(g @ (y * y))
        out = []
        for B in self.blocks:
            s1 = (g @ B["M"], g @ B["MM"], g @ B["MY"])
            s2 = tuple(t - a for t, a in zip(B["tot"], s1))
            res = []
            for (sx, sxx, sxy), m, sy, syy in ((s1, n1, gy, gyy), (s2, n2, y.sum() - gy, (y * y).sum() - gyy)):
                sxxc = sxx - sx * sx / m
                sxyc = sxy - sx * sy / m
                b = sxyc / (sxxc + 1e-9)
                syyc = syy - sy * sy / m
                sig2 = np.maximum(syyc - b * sxyc, 1e-9) / m
                res.append((b, sig2 / (sxxc + 1e-9)))
            out.append((res[0][0] - res[1][0]) / np.sqrt(res[0][1] + res[1][1]))
        return np.concatenate(out)


def global_stats(z, D_idx, p):
    a = np.abs(z)
    pv = np.sort(2 * (1 - ndtr(a)))
    m = len(pv)
    i = np.arange(1, m + 1)
    ok = (pv > 1.0 / m) & (i <= m // 2)
    hc = np.max(np.sqrt(m) * (i[ok] / m - pv[ok]) / np.sqrt(pv[ok] * (1 - pv[ok]))) if ok.any() else 0.0
    orc = float((z[D_idx] ** 2).sum() + (z[p + D_idx] ** 2).sum())
    return {"max": float(a.max()), "HC": float(hc), "sumsq": float((z**2).sum()), "oracle": orc}


def one_test(X1, Y1, X2, Y2, D, B, rng):
    p = X1.shape[1]
    X, y = np.vstack([X1, X2]), np.r_[Y1, Y2]
    S = Stats(X, y, len(X1))
    g0 = np.r_[np.ones(len(X1)), np.zeros(len(X2))].astype(np.float32)
    obs = global_stats(S.z(g0), D, p)
    cnt = {k: 1 for k in obs}
    zD = S.z(g0)
    for _ in range(B):
        g = g0[rng.permutation(len(g0))]
        st = global_stats(S.z(g), D, p)
        for k in obs:
            cnt[k] += st[k] >= obs[k]
    return {k: cnt[k] / (B + 1) for k in obs}, float(
        np.mean(np.abs(zD[D])) - np.mean(np.abs(zD[np.setdiff1d(np.arange(p), D)]))
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=750)
    ap.add_argument("--p", type=int, default=15000)
    ap.add_argument("--sr", type=float, nargs="+", default=[0.0, 0.25, 1.0, 4.0, 16.0])
    ap.add_argument("--frac_signal", type=float, default=0.005)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--B", type=int, default=300)
    ap.add_argument("--messy", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    csv = os.path.join(a.out, "results.csv")
    rows = pd.read_csv(csv).to_dict("records") if os.path.exists(csv) else []
    done = {(r["sr"], r["rep"]) for r in rows}
    for rep in range(a.reps):
        for sr in a.sr:
            if (sr, rep) in done:
                continue
            seed = 5000 + rep
            X1, Y1, X2, Y2, D, A = bu.make_quant_concept_pair(
                a.n,
                a.p,
                0.5,
                seed,
                frac_signal=a.frac_signal,
                snr=1.0,
                shift_ratio=max(sr, 1e-12),
                frac_drift=0.5,
                return_alpha=True,
            )
            if a.messy:
                import hard_setting_benchmark as hs

                X1, X2, _ = hs.messify(X1, X2, A, seed + 77)
            t0 = time.perf_counter()
            pv, gap = one_test(X1, Y1, X2, Y2, D, a.B, np.random.default_rng(seed))
            rows.append(
                dict(
                    sr=sr,
                    rep=rep,
                    n=a.n,
                    p=a.p,
                    zgap_D_vs_null=gap,
                    sec=time.perf_counter() - t0,
                    **{f"p_{k}": v for k, v in pv.items()},
                )
            )
            pd.DataFrame(rows).to_csv(csv, index=False)
            print(
                f"rep {rep} sr {sr}: " + " ".join(f"{k}={v:.3f}" for k, v in pv.items()) + f" ({rows[-1]['sec']:.0f}s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
