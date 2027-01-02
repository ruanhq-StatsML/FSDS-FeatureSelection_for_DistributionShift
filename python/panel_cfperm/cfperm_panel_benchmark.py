"""CFPerm (panel-dependence version) on generator-made temporally dependent datasets: power + localization.

Input  : panels X [n_draws, N, T, p] from gen_panels.py (synthcity / sdv / tsgm), rows flattened unit-major so every
         unit is a contiguous chronological stretch (TimeSeriesSplit + isolation_size then act on real time order).
Truth  : W ~ Bern(0.5);  Y = mu(X) + W * tau(X) + e,  e AR(1) within each unit with coefficient phi (the dependence grid)
         tau depends on the three features in S only  ->  S is the ground-truth HTE support.
Grid   : product(GRID_STEP, isolation_size), both from np.linspace(0, 100, 11).
         isolation_size = rows dropped on each side of a test fold; GRID_STEP / 100 = AR(1) coefficient of the
         outcome noise (capped at 0.99), i.e. 0 -> iid noise, 100 -> (near) unit root.
Metrics: power (|rejected & S| / |S|), FDR, any-false-positive, from CFPerm's cross-threshold rule; and
         localization (see run_localization).
"""
import argparse
import os
import sys
import time
from itertools import product

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from CFPerm_vimp_alternative_withPanelDependence import cfperm_feature_pvals  # noqa: E402
from posthoc_fsds_subset_localization import subset_localize  # noqa: E402

GRID = np.linspace(0, 100, 11)
S_SIZE = 3


def make_cfperm_data(P, phi, seed, shift_delta=0.0, tau_scale=1.0):
    """P: [N, T, p] panel of features. Returns X, Y, W, truth dict (rows unit-major)."""
    rng = np.random.default_rng(seed)
    N, T, p = P.shape
    X = P.reshape(N * T, p).astype(float).copy()
    n = N * T
    perm = rng.permutation(p)
    s_sz = S_SIZE if p >= S_SIZE + 4 else max(1, p - 3)
    S, rest = perm[:s_sz], perm[s_sz:]
    if len(rest) == 0:
        rest = perm
    prog, z_true, z_null = rest[np.arange(2) % len(rest)], rest[2 % len(rest)], rest[3 % len(rest)]
    region = np.zeros(n, bool)
    if shift_delta > 0:
        region = (np.arange(n) >= n // 2) & (X[:, z_true] > np.quantile(X[:, z_true], 0.6))
        X[np.ix_(region, S)] += shift_delta
    W = rng.integers(0, 2, n)
    mu = 0.5 * X[:, prog[0]] + 0.5 * np.sin(X[:, prog[1]])
    terms = [0.8 * X[:, S[0]]]
    if len(S) > 1:
        terms.append(0.8 * (X[:, S[1]] > 0))
    if len(S) > 2:
        terms.append(0.6 * np.tanh(X[:, S[2]]))
    tau = tau_scale * np.sum(terms, axis=0)
    phi = min(float(phi), 0.99)
    e = np.zeros((N, T))
    e[:, 0] = rng.standard_normal(N)
    for t in range(1, T):
        e[:, t] = phi * e[:, t - 1] + np.sqrt(1 - phi**2) * rng.standard_normal(N)
    Y = mu + W * tau + e.reshape(-1)
    return X, Y, W, dict(S=set(int(s) for s in S), z_true=int(z_true), z_null=int(z_null), region=region)


def score_set(rejected_idx, S, p):
    rej = set(rejected_idx)
    tp = len(rej & S)
    return dict(n_rej=len(rej), power=tp / len(S), fdr=(len(rej) - tp) / max(len(rej), 1),
                any_fp=float(len(rej - S) > 0), exact=float(rej == S))


def run_cell(P, phi, iso, seed, args):
    X, Y, W, tr = make_cfperm_data(P, phi, seed, tau_scale=args.tau_scale)
    p = X.shape[1]
    t0 = time.time()
    res = cfperm_feature_pvals(X, Y, W, feature_names=list(range(p)), method=args.method, n_perm=args.n_perm,
                               isolation_size=int(iso), n_estimators=args.n_estimators, nuisance_trees=args.nuisance_trees, seed=seed)
    rej = [int(c) for c in res.rejected_features]
    pv = res.p_values.to_numpy()
    imp = res.imp_observed.to_numpy()
    out = score_set(rej, tr["S"], p)
    sig = set(np.where(pv < 0.05)[0].tolist())
    out.update(power_p05=len(sig & tr["S"]) / len(tr["S"]), fp_p05=len(sig - tr["S"]) / (p - len(tr["S"])),
               top_s_recall=len(set(np.argsort(-imp)[: len(tr["S"])].tolist()) & tr["S"]) / len(tr["S"]),
               auc=float(np.mean([a_ > b_ for a_ in imp[sorted(tr["S"])] for b_ in np.delete(imp, sorted(tr["S"]))])),
               imp_S=float(res.imp_observed.to_numpy()[sorted(tr["S"])].mean()),
               imp_nonS=float(np.delete(res.imp_observed.to_numpy(), sorted(tr["S"])).mean()),
               secs=time.time() - t0)
    return out


def run_localization(P, phi, iso, seed, delta, args):
    """First half = reference batch, second half = batch with a shift of the S features confined to z_true > q60."""
    X, Y, W, tr = make_cfperm_data(P, phi, seed, shift_delta=delta, tau_scale=args.tau_scale)
    n, p = X.shape
    cols = [f"x{j}" for j in range(p)]
    df = pd.DataFrame(X, columns=cols)
    df["y"] = Y
    df0, df1 = df.iloc[: n // 2].reset_index(drop=True), df.iloc[n // 2 :].reset_index(drop=True)
    S_names = {cols[j] for j in tr["S"]}
    zt, zn = cols[tr["z_true"]], cols[tr["z_null"]]
    res = cfperm_feature_pvals(X, Y, W, feature_names=cols, method=args.method, n_perm=args.n_perm,
                               isolation_size=int(iso), n_estimators=args.n_estimators, nuisance_trees=args.nuisance_trees, seed=seed)
    cf_sel = list(res.rejected_features)
    rows = []
    for name, sel in [("marginal_top3", None), ("cfperm_rejected", cf_sel)]:
        if sel is not None and len(sel) == 0:
            rows.append(dict(selector=name, n_sel=0, recall_S=0.0, precision_S=np.nan, loc_ratio_true=np.nan,
                             loc_ratio_null=np.nan, argmax_in_region=np.nan))
            continue
        out = subset_localize(df0, df1, x_cols=cols, y_col="y", z_cols=[zt, zn], top_k=3, method="marginal",
                              selected=sel, min_n=10)
        sel_used = out["selected"]
        tab = out["table"]
        rec = dict(selector=name, n_sel=len(sel_used), recall_S=len(set(sel_used) & S_names) / len(S_names),
                   precision_S=len(set(sel_used) & S_names) / max(len(sel_used), 1))
        t_in = tab[tab.y_from_x.isin(S_names)] if len(tab) else tab
        for zc, key in [(zt, "true"), (zn, "null")]:
            tz = t_in[t_in.z_cut == zc] if len(t_in) else t_in
            if len(tz) == 0:
                rec[f"loc_ratio_{key}"] = np.nan
                continue
            inside = tz.grp >= 3
            a, b = tz.loc[inside, "SMD"].abs().mean(), tz.loc[~inside, "SMD"].abs().mean()
            rec[f"loc_ratio_{key}"] = float(a / b) if b > 0 else np.nan
            if key == "true":
                best = tz.loc[tz.groupby("y_from_x")["SMD"].apply(lambda s: s.abs().idxmax())]
                rec["argmax_in_region"] = float((best.grp >= 3).mean())
        rows.append(rec)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", required=True, help="npz from gen_panels.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="", help="source label, e.g. yf or a tabular dataset name")
    ap.add_argument("--mode", choices=["grid", "localize"], default="grid")
    ap.add_argument("--method", default="cf_feature_importance")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n_perm", type=int, default=30)
    ap.add_argument("--n_estimators", type=int, default=100)
    ap.add_argument("--nuisance_trees", type=int, default=50)
    ap.add_argument("--grid_step", type=float, nargs="*", default=list(GRID))
    ap.add_argument("--isolation", type=float, nargs="*", default=list(GRID))
    ap.add_argument("--tau_scale", type=float, default=1.0, help="multiplier on the true CATE (signal strength)")
    ap.add_argument("--delta", type=float, default=1.0)
    ap.add_argument("--phi_loc", type=float, default=0.5)
    ap.add_argument("--iso_loc", type=int, default=20)
    a = ap.parse_args()
    d = np.load(a.panels)
    panels, tag = d["X"], (f"{a.tag}/" if a.tag else "") + str(d["gen"])
    recs = []
    t_start = time.time()
    if a.mode == "grid":
        for gs, iso in product(a.grid_step, a.isolation):
            for r in range(a.reps):
                rec = run_cell(panels[r % len(panels)], gs / 100.0, iso, seed=1000 * r + 7, args=a)
                recs.append(dict(gen=tag, tau_scale=a.tau_scale, grid_step=gs, isolation=iso, rep=r, **rec))
            pd.DataFrame(recs).to_csv(a.out, index=False)
            print(f"[{time.time() - t_start:6.0f}s] gs={gs:5.1f} iso={iso:5.1f}",
                  {k: round(v, 3) for k, v in recs[-1].items() if k in ("power", "fdr")}, flush=True)
    else:
        for r in range(a.reps):
            for rec in run_localization(panels[r % len(panels)], a.phi_loc, a.iso_loc, 1000 * r + 7, a.delta, a):
                recs.append(dict(gen=tag, tau_scale=a.tau_scale, rep=r, delta=a.delta, **rec))
            pd.DataFrame(recs).to_csv(a.out, index=False)
            print(f"[{time.time() - t_start:6.0f}s] rep {r}", recs[-2:], flush=True)
