"""Hard setting: sparse weak non-linear pure concept drift, n_exist = n_new = 750, p = 15000 (p/n = 20), no PCA anywhere.

Compares, on the same data, (A) every benchmark method on all p features (RF outcome / propensity models for all causal
ones) and (B) the same methods after a no-PCA screening stage (SIS / DC-SIS / non-linear scan, two-batch union at budget
K), i.e. Screening-Enhanced FSDS. Metrics are computed over all p features (discarded features rank last); `within_*`
are computed inside the retained set, `mech_auc` is the AUC of the 0/1 retention indicator alone.
Usage: python3 hard_setting_benchmark.py --frac_signal 0.005 --reps 4 --out ../results/hard_setting/main
"""

import argparse
import copy
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark_ultrahigh_dim as bu  # noqa: E402
import screening_fsds as sf  # noqa: E402
from semisyn_inject import make_semisyn_pair  # noqa: E402

warnings.filterwarnings("ignore")
STAGE2 = ["rf_domain", "permucate", "loco_r_risk", "sgshift_l1_spec", "sgshift_l1_misspec", "grf", "delta_shap"]


def dc_scores(X, y):
    import dcor

    y = np.asarray(y, dtype=np.float64)
    return np.array([dcor.distance_correlation(X[:, j].astype(np.float64), y) for j in range(X.shape[1])])


def screens(X0, y0, X1, y1, D, K, rng, use_dc=True):
    n, p = X0.shape
    Z, t, out = np.zeros((n, 0)), {}, {}
    sc = {}
    for kind in ("lin", "np", "sq"):
        t0 = time.perf_counter()
        sc[kind] = [sf.scan(X, y, Z, kind)[0] for X, y in ((X0, y0), (X1, y1))]
        t[kind] = time.perf_counter() - t0
    out["sis_union"] = sf.union(*sc["lin"], K)
    out["nl_union"] = sf.fill(
        np.union1d(np.union1d(sf.union(*sc["lin"], K // 3), sf.union(*sc["np"], K // 3)), sf.union(*sc["sq"], K // 3)),
        *sc["np"],
        K,
    )
    dd = [np.abs(sc[k][1] - sc[k][0]) for k in ("lin", "np", "sq")]
    out["diff_nl"] = sf.fill(
        np.union1d(np.union1d(sf.top(dd[0], K // 3), sf.top(dd[1], K // 3)), sf.top(dd[2], K // 3)), dd[0], dd[0], K
    )
    if use_dc:
        t0 = time.perf_counter()
        dc = [dc_scores(X, y) for X, y in ((X0, y0), (X1, y1))]
        t["dc"] = time.perf_counter() - t0
        out["dc_union"] = sf.union(*dc, K)
    out["random"] = rng.choice(p, K, replace=False)
    out["oracle"] = np.concatenate([D, rng.choice(np.setdiff1d(np.arange(p), D), K - len(D), replace=False)])
    return out, t


def pkg_selectors(X0, y0, X1, y1, K, hsic):
    """Off-the-shelf packages (screening_methods.py): per-batch support / score, two-batch union at budget K."""
    import screening_methods as sm

    Xs, ys = [X.astype(np.float64) for X in (X0, X1)], [y.astype(np.float64) for y in (y0, y1)]
    jobs = {
        "ip_union": lambda: sf.union(*[sm.interaction_pursuit(X, y) for X, y in zip(Xs, ys)], K),
        "enet_union": lambda: np.union1d(*[sm.elastic_net(X, y, K // 2) for X, y in zip(Xs, ys)]),
        "abess_union": lambda: np.union1d(*[sm.abess_select(X, y, K // 2) for X, y in zip(Xs, ys)]),
        "tppis_union": lambda: np.union1d(*[sm.tppis_select(X, y, K // 2) for X, y in zip(Xs, ys)]),
    }
    if hsic:
        jobs["hsic_union"] = lambda: np.union1d(*[sm.hsic_select(X, y, K // 2) for X, y in zip(Xs, ys)])
    return jobs


def messify(X1, X2, alpha, seed, shift=0.5, sd_mult=1.5):
    """Messy non-signal columns: 25% binary, 10% cubed (heavy tails), 5% 4-level, 0.2% outlier cells, and 10% covariate-shift
    decoys (mean +shift, sd x sd_mult in batch 2, no concept drift). Alpha columns are left untouched."""
    rng = np.random.default_rng(seed)
    p = X1.shape[1]
    noise = rng.permutation(np.setdiff1d(np.arange(p), alpha))
    q = lambda f: noise[int(f[0] * len(noise)) : int(f[1] * len(noise))]  # noqa: E731
    X = [X1.astype(np.float32), X2.astype(np.float32)]
    for Z in X:
        Z[:, q((0.0, 0.25))] = np.sign(Z[:, q((0.0, 0.25))])
        Z[:, q((0.25, 0.35))] = Z[:, q((0.25, 0.35))] ** 3
        c = q((0.35, 0.40))
        Z[:, c] = np.floor(np.clip(Z[:, c], -1.99, 1.99) + 2.0)
        m = rng.random(Z.shape) < 0.002
        Z[m] = rng.choice([-8.0, 8.0], size=int(m.sum()))
    pooled = np.vstack(X)
    mu, sd = pooled.mean(0), pooled.std(0) + 1e-6
    X = [((Z - mu) / sd).astype(np.float32) for Z in X]
    decoy = np.sort(q((0.40, 0.40 + 0.10 * p / len(noise))))
    X[1][:, decoy] = X[1][:, decoy] * sd_mult + shift
    return X[0], X[1], decoy


def embed(v, S, p):
    full = np.full(p, -np.inf)
    full[S] = v
    return full


def row_metrics(full, D, p, S=None, decoy=None, alpha=None, dom=None):
    r = bu.metrics_from_scores(full, D, p)
    keep = {k: r[k] for k in ("precision", "lift", "recall@2k", "AUC", "AP")}
    if decoy is not None:
        top = np.argsort(-np.nan_to_num(full, nan=-np.inf, posinf=1e300), kind="stable")[: len(D)]
        keep["decoy_in_top"] = float(np.isin(top, decoy).mean())
    if dom is not None and len(dom):
        keep["dom_AUC"] = roc_auc_score(
            np.isin(np.arange(p), dom)[~np.isin(np.arange(p), np.setdiff1d(D, dom))],
            np.nan_to_num(full, nan=-1e300, posinf=1e300)[~np.isin(np.arange(p), np.setdiff1d(D, dom))],
        )
        keep["dom_recall_top2k"] = float(
            np.isin(dom, np.argsort(-np.nan_to_num(full, nan=-1e300, posinf=1e300), kind="stable")[: 2 * len(D)]).mean()
        )
        if S is not None:
            keep["dom_retained"] = float(np.isin(dom, S).mean())
    if S is not None:
        inS = np.isin(S, D)
        keep["retained_recall"] = inS.sum() / len(D)
        if alpha is not None:
            keep["stable_recall"] = np.isin(np.setdiff1d(alpha, D), S).mean()
        keep["mech_auc"] = roc_auc_score(np.isin(np.arange(p), D), np.isin(np.arange(p), S))
        v = full[S]
        ok = 0 < inS.sum() < len(S)
        keep["within_auc"] = roc_auc_score(inS, v) if ok else np.nan
        keep["within_ap"] = average_precision_score(inS, v) if ok else np.nan
    return keep


def load_pool(kind):
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "pbmc3k")
    if kind == "real":
        return np.load(os.path.join(d, "pbmc_p10000.npz"), allow_pickle=True)["X"]
    return np.load(os.path.join(d, "tabddpm_samples_p10000.npy"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=750)
    ap.add_argument("--p", type=int, default=15000)
    ap.add_argument("--rho", type=float, default=0.5)
    ap.add_argument("--frac_signal", type=float, default=0.005)
    ap.add_argument("--frac_drift", type=float, default=0.5)
    ap.add_argument("--snr", type=float, default=1.0)
    ap.add_argument("--shift_ratio", type=float, default=1.0)
    ap.add_argument("--K", type=int, default=500)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--rep0", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--methods", nargs="+", default=bu.ALL_METHODS, choices=bu.ALL_METHODS)
    ap.add_argument("--skip_full", nargs="*", default=[], help="methods not run on the full p features")
    ap.add_argument("--no_dc", action="store_true")
    ap.add_argument(
        "--xsource", choices=["real", "tabddpm"], help="semi-synthetic: PBMC3k rows or TabDDPM samples as X"
    )
    ap.add_argument(
        "--inject",
        choices=["quant", "user"],
        default="quant",
        help="user: synthetic_DGP complex injector (needs --xsource)",
    )
    ap.add_argument("--n_prop", type=float, default=0.0025, help="share of features hit by the user injector")
    ap.add_argument("--dom_k", type=int, default=0, help="drift features whose loading is multiplied by dom_mult")
    ap.add_argument("--dom_mult", type=float, default=5.0)
    ap.add_argument(
        "--min_det", type=float, default=0.2, help="alpha genes are drawn among genes detected in >= this share"
    )
    ap.add_argument("--messy", action="store_true", help="messy non-signal features + covariate-shift decoys")
    ap.add_argument(
        "--hsic", action="store_true", help="also run block HSIC-Lasso (about 3.5 min per batch at p=15000)"
    )
    ap.add_argument("--n_estimators", type=int, default=100)
    ap.add_argument("--n_perm", type=int, default=25)
    ap.add_argument("--n_neighbors", type=int, default=20)
    ap.add_argument("--n_null", type=int, default=30)
    ap.add_argument("--boruta_iter", type=int, default=15)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "config.json"), "w"), indent=2)
    csv = os.path.join(a.out, "results_long.csv")
    rows = pd.read_csv(csv).to_dict("records") if os.path.exists(csv) else []
    for rep in range(a.rep0, a.rep0 + a.reps):
        stages = {r["stage"] for r in rows if r["rep"] == rep}
        seed = a.seed + 1000 * rep
        xg, pool_kw = None, {}
        if a.xsource:
            pool = load_pool(a.xsource)
            idx = np.random.default_rng(seed).permutation(len(pool))[: 2 * a.n]
            xg = (pool[idx[: a.n]].astype(np.float64), pool[idx[a.n :]].astype(np.float64))
            a.p = xg[0].shape[1]
            pool_kw = dict(alpha_pool=np.flatnonzero(((np.vstack(xg) > 0).mean(0) >= a.min_det)))
        if a.inject == "user":
            X1, Y1, X2, Y2, D, alpha = make_semisyn_pair(
                *xg, seed, n_prop=a.n_prop, snr=a.snr, shift_ratio=a.shift_ratio, frac_signal=a.frac_signal, **pool_kw
            )
        else:
            X1, Y1, X2, Y2, D, alpha = bu.make_quant_concept_pair(
                a.n,
                a.p,
                a.rho,
                seed,
                frac_signal=a.frac_signal,
                snr=a.snr,
                shift_ratio=a.shift_ratio,
                frac_drift=a.frac_drift,
                return_alpha=True,
                dom_k=a.dom_k,
                dom_mult=a.dom_mult,
                X_given=xg,
                **pool_kw,
            )
        decoy = None
        if a.messy:
            X1, X2, decoy = messify(X1, X2, alpha, seed + 77)
        p = a.p
        print(f"[rep {rep}] p={p} n={a.n} |D|={len(D)}", flush=True)
        new = []

        def add(stage, method, full, sec, S=None, extra=None):
            new.append(
                dict(
                    rep=rep,
                    stage=stage,
                    method=method,
                    sec=sec,
                    n_drift=len(D),
                    p=p,
                    **row_metrics(full, D, p, S, decoy, alpha, D[: a.dom_k] if a.dom_k else None),
                    **(extra or {}),
                )
            )

        def with_stage2(name, S):
            S = np.sort(np.asarray(S))
            add(f"screen:{name}", "retention_only", np.where(np.isin(np.arange(p), S), 1.0, 0.0), np.nan, S)
            Dl = np.flatnonzero(np.isin(S, D))
            sargs = copy.copy(a)
            sargs.methods = [m for m in STAGE2 if m in a.methods]
            t0 = time.perf_counter()
            sc2, _, tm2, er2, _ = bu.run_one(
                X1[:, S], Y1, X2[:, S], Y2, Dl if len(Dl) else np.array([0]), sargs, seed + 1
            )
            for m, v in sc2.items():
                add(f"screen:{name}", m, embed(v, S, p), tm2.get(m, np.nan), S)
            print(
                f"  screen {name}: retained {len(Dl)}/{len(D)} drift, stage-2 {time.perf_counter() - t0:.0f}s {er2}",
                flush=True,
            )

        if "full_p" not in stages:
            gargs = copy.copy(a)
            gargs.methods = [m for m in a.methods if m not in a.skip_full]
            t0 = time.perf_counter()
            scores, _, times, errors, _ = bu.run_one(X1, Y1, X2, Y2, D, gargs, seed)
            for m, v in scores.items():
                add("full_p", m, v, times.get(m, np.nan))
            print(f"  full-p benchmark {time.perf_counter() - t0:.0f}s errors={errors}", flush=True)
        if "screen_time" not in stages:
            sel, ts = screens(X1, Y1, X2, Y2, D, a.K, np.random.default_rng(seed), use_dc=not a.no_dc)
            for name, S in sel.items():
                with_stage2(name, S)
            new.append(dict(rep=rep, stage="screen_time", method="sec", sec=np.nan, n_drift=len(D), p=p, **ts))
        for name, job in pkg_selectors(X1, Y1, X2, Y2, a.K, a.hsic).items():
            if f"screen:{name}" in stages:
                continue
            t0 = time.perf_counter()
            try:
                S = job()
            except Exception as e:
                print(f"  {name} FAILED {e!r}", flush=True)
                continue
            print(f"  {name}: {time.perf_counter() - t0:.0f}s, size {len(S)}", flush=True)
            with_stage2(name, S)
            new.append(
                dict(rep=rep, stage="screen_time", method=name, sec=time.perf_counter() - t0, n_drift=len(D), p=p)
            )
        rows += new
        pd.DataFrame(rows).to_csv(csv, index=False)
        summ = ", ".join(f"{r['method']}:{r['AUC']:.2f}" for r in new if r["stage"] == "full_p")
        print(f"  rep {rep} done | full-p AUC {summ}", flush=True)


if __name__ == "__main__":
    main()
