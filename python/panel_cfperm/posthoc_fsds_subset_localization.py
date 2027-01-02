"""subset_localize: FSDS/marginal top-k of X → cut on Z → selected X as next Y."""
from __future__ import annotations

from typing import Sequence
import numpy as np
import pandas as pd


def _dist(y0, y1, nbins=20):
    y0, y1 = np.asarray(y0, float), np.asarray(y1, float)
    y0, y1 = y0[~np.isnan(y0)], y1[~np.isnan(y1)]
    if len(y0) < 2 or len(y1) < 2:
        return dict(PSI=np.nan, TVD=np.nan, Hellinger=np.nan)
    edges = np.unique(np.quantile(np.r_[y0, y1], np.linspace(0, 1, nbins + 1)))
    if len(edges) < 2:
        return dict(PSI=np.nan, TVD=np.nan, Hellinger=np.nan)
    p, _ = np.histogram(y0, bins=edges)
    q, _ = np.histogram(y1, bins=edges)
    p, q = np.clip(p / max(p.sum(), 1), 1e-12, None), np.clip(q / max(q.sum(), 1), 1e-12, None)
    return dict(
        PSI=float(((p - q) * np.log(p / q)).sum()),
        TVD=float(0.5 * np.abs(p - q).sum()),
        Hellinger=float(np.sqrt(0.5 * ((np.sqrt(p) - np.sqrt(q)) ** 2).sum())),
    )


def _cut_ids(z0, z1, nbins=5):
    """Fit cuts on z0 only; return group ids for both batches (n0,), (n1,)."""
    s = pd.Series(z0)
    if s.nunique(dropna=True) <= 6:
        levels = {v: i for i, v in enumerate(pd.unique(s.dropna()))}
        g0 = np.array([levels.get(v, -1) if pd.notna(v) else -1 for v in z0], int)
        g1 = np.array([levels.get(v, -1) if pd.notna(v) else -1 for v in z1], int)
        return g0, g1
    edges = np.unique(np.quantile(pd.to_numeric(s, errors="coerce").dropna(), np.linspace(0, 1, nbins + 1)))
    if len(edges) < 2:
        return np.full(len(z0), -1, int), np.full(len(z1), -1, int)
    def dig(z):
        v = pd.to_numeric(pd.Series(z), errors="coerce").to_numpy(float)
        return np.where(np.isnan(v), -1, np.digitize(v, edges[1:-1])).astype(int)
    return dig(z0), dig(z1)


def _top_k_x(X0, X1, Y0, Y1, x_cols, top_k=5, method="fsds", n_perm=25):
    scores = np.abs(X0.mean(0) - X1.mean(0)) + np.abs(X0.std(0) - X1.std(0))
    if method in ("fsds", "ood_vimp"):
        try:
            import sys
            from pathlib import Path
            import os
            bench = Path(os.environ.get("FSDS_BENCH_DIR", Path(__file__).resolve().parent))
            sys.path.insert(0, str(bench))
            from OOD_vimp_wrapper import ood_vimp_wrapper
            vim = ood_vimp_wrapper(np.c_[X0, Y0], np.c_[X1, Y1], n_perm=n_perm)
            parts = []
            for k in ("po_vimp", "rf_vimp", "MMD_vimp"):
                v = np.maximum(np.asarray(vim[k], float), 0.0)
                parts.append(v / v.sum() if v.sum() > 0 else v)
            scores = sum(parts) / 3.0
        except Exception:
            pass
    return [x_cols[j] for j in np.argsort(-scores)[: min(top_k, len(x_cols))]]


def subset_localize(
    df0: pd.DataFrame,
    df1: pd.DataFrame,
    *,
    x_cols: Sequence[str],
    y_col: str,
    z_cols: Sequence[str],
    top_k: int = 5,
    method: str = "fsds",
    nbins: int = 5,
    min_n: int = 20,
    n_perm: int = 25,
    selected: Sequence[str] | None = None,
):
    """x_cols + y_col → select top-k; cut on z_cols; selected x is next Y.

    `selected` bypasses the top-k step (e.g. features rejected by CFPerm).
    """
    X0, X1 = df0[list(x_cols)].to_numpy(float), df1[list(x_cols)].to_numpy(float)
    Y0, Y1 = df0[y_col].to_numpy(float), df1[y_col].to_numpy(float)
    selected = list(selected) if selected is not None else _top_k_x(X0, X1, Y0, Y1, list(x_cols), top_k, method, n_perm)

    rows = []
    for zc in z_cols:
        g0, g1 = _cut_ids(df0[zc].to_numpy(), df1[zc].to_numpy(), nbins=nbins)
        for xc in selected:
            y0, y1 = df0[xc].to_numpy(float), df1[xc].to_numpy(float)
            for grp in set(g0) | set(g1):
                if grp < 0:
                    continue
                a, b = y0[g0 == grp], y1[g1 == grp]
                a, b = a[~np.isnan(a)], b[~np.isnan(b)]
                if len(a) < min_n or len(b) < min_n:
                    continue
                rows.append(dict(
                    z_cut=zc, y_from_x=xc, grp=int(grp),
                    mean0=float(a.mean()), mean1=float(b.mean()),
                    SMD=float(a.mean() - b.mean()), n0=len(a), n1=len(b),
                    **_dist(a, b),
                ))
    return {"selected": selected, "table": pd.DataFrame(rows)}


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 300
    df0 = pd.DataFrame({
        "x0": rng.normal(size=n), "x1": rng.normal(size=n), "x2": rng.normal(size=n),
        "y": rng.normal(size=n), "z0": rng.normal(size=n), "z1": rng.integers(0, 4, size=n),
    })
    df1 = df0.copy()
    df1["x0"] += 1.0
    df1["y"] += 0.5 * df1["x2"]
    out = subset_localize(df0, df1, x_cols=["x0", "x1", "x2"], y_col="y", z_cols=["z0", "z1"], top_k=2, method="marginal")
    print(out["selected"])
    print(out["table"].head())
