"""Same paired benchmark as tdsrec_attribution (stage 1), on other real feature pools.

X1 / X2 are disjoint random row subsets of a real dataset (no natural shift between them); Y is a stable sparse nonlinear
function with sparse injected concept drift (make_quant_concept_pair with X_given), `--n_alpha` alphas, half drifting.
Datasets: pbmc (single-cell PBMC3k, p=10000 genes), isolet, mnist, har, bioresponse (OpenML).
Output per dataset: results.csv (incremental) and summary.md.
"""

import argparse
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_ultrahigh_dim as bu  # noqa: E402
import hard_setting_benchmark as hs  # noqa: E402
import paired_attribution as pa  # noqa: E402
from detect_weak_shift import Stats  # noqa: E402

OPENML = {"isolet": ("isolet", 1), "mnist": ("mnist_784", 1), "har": ("har", 1), "bioresponse": ("Bioresponse", 1)}
SETTINGS = {"sr1": 1.0, "sr0.25": 0.25}


def load_pool(name):
    if name == "pbmc":
        X = hs.load_pool("real")
    else:
        from sklearn.datasets import fetch_openml

        nm, ver = OPENML[name]
        X = fetch_openml(nm, version=ver, as_frame=False, data_home=os.path.join(HERE, "..", "data", "openml"), parser="liac-arff").data
    X = np.asarray(X, dtype=np.float32)
    med = np.nanmedian(X, 0)
    X = np.where(np.isnan(X), med, X)
    return X[:, X.std(0) > 1e-6]


def run(pool, name, rep, setting, a):
    seed = a.seed + 1000 * rep
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(pool))[: 2 * a.n]
    if len(idx) < 2 * a.n:
        raise ValueError(f"{name}: pool smaller than 2n")
    X1, X2 = pool[idx[: a.n]], pool[idx[a.n :]]
    p = X1.shape[1]
    X1, Y1, X2, Y2, D = bu.make_quant_concept_pair(
        a.n,
        p,
        0.5,
        seed,
        frac_signal=a.n_alpha / p,
        snr=1.0,
        shift_ratio=SETTINGS[setting],
        frac_drift=0.5,
        X_given=(X1, X2),
    )
    rargs = SimpleNamespace(
        methods=["permucate", "sgshift_l1_spec", "sgshift_l1_misspec"],
        n_estimators=100,
        n_perm=25,
        n_neighbors=20,
        n_null=30,
        boruta_iter=15,
    )
    t0 = time.perf_counter()
    scores, _, times, errors, _ = bu.run_one(X1, Y1, X2, Y2, D, rargs, seed)
    scores = {
        "permucate": scores["permucate"],
        "sgshift_spec": scores["sgshift_l1_spec"],
        "sgshift_misspec": scores["sgshift_l1_misspec"],
    }
    src = bu.rf_reg(seed, 100).fit(X1, Y1)
    scores["sgshift_path"] = pa.sgshift_path_entry(X2.astype(np.float32), Y2 - src.predict(X2))
    z = Stats(np.vstack([X1, X2]), np.r_[Y1, Y2], len(X1)).z(
        np.r_[np.ones(len(X1)), np.zeros(len(X2))].astype(np.float32)
    )
    scores["zscore"] = np.maximum(np.abs(z[:p]), np.abs(z[p:]))
    K = min(500, max(60, p // 10))
    mrng = np.random.default_rng(seed + 123)
    rows = [
        dict(
            dataset=name,
            setting=setting,
            rep=rep,
            method=m,
            n_drift=len(D),
            p=p,
            **pa.metrics(scores[m], D, np.array([], int), p, mrng, K),
        )
        for m in pa.METHODS
    ]
    print(f"[{name} {setting} rep {rep}] p={p} {time.perf_counter() - t0:.0f}s errors={errors}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["pbmc", "isolet", "mnist", "har", "bioresponse"])
    ap.add_argument("--n", type=int, default=750)
    ap.add_argument("--n_alpha", type=int, default=30)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name in a.datasets:
        try:
            pool = load_pool(name)
        except Exception as e:
            print(f"[{name}] load failed: {e!r}", flush=True)
            continue
        print(f"[{name}] pool {pool.shape}", flush=True)
        d = os.path.join(a.out, name)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "results.csv")
        rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
        done = {(r["setting"], r["rep"]) for r in rows}
        for rep in range(a.reps):
            for st in SETTINGS:
                if (st, rep) in done:
                    continue
                rows += run(pool, name, rep, st, a)
                pd.DataFrame(rows).to_csv(path, index=False)
        open(os.path.join(d, "summary.md"), "w").write(
            pa.summarize(pd.DataFrame(rows), f"{name}: real X, injected concept drift")
        )


if __name__ == "__main__":
    main()
