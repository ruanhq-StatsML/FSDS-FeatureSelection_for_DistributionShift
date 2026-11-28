"""FSDS pipeline on TDSRec (real X, 278 digested features).

Stage 1 (--stage semisyn): ground-truth benchmark. X1 / X2 are whole-session samples of two real days (natural
covariate drift included); Y is a stable sparse nonlinear function of the features with sparse concept drift injected
in batch 2 (benchmark_ultrahigh_dim.make_quant_concept_pair with X_given). Methods and metrics as in
paired_attribution (AUC, AUPRC, precision@|D|, decoy share = share of picks among the most covariate-shifted features).
Stage 2 (--stage natural): natural drift on the click label, no ground truth: detection (global permutation test on the
slope-change z, domain-classifier AUC) and a downstream feature-removal test.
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
import paired_attribution as pa  # noqa: E402
import tdsrec_digest as td  # noqa: E402
from detect_weak_shift import Stats  # noqa: E402

DATA = os.path.join(HERE, "..", "data", "tdsrec", "s3k")
PAIRS = [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)]
SETTINGS = {"tds_sr1": 1.0, "tds_sr0.25": 0.25}


def load(days):
    man = pd.read_csv(os.path.join(DATA, "feature_manifest.csv"))
    dfs = td.load_days(DATA, days)
    return man, dfs


def sessions_sample(df, n_sessions, rng):
    ids = df.session.unique()
    keep = rng.choice(ids, size=min(n_sessions, len(ids)), replace=False)
    return df[df.session.isin(keep)]


def run_semisyn(rep, setting, a, man, dfs):
    d1, d2 = PAIRS[rep % len(PAIRS)]
    seed = a.seed + 1000 * rep
    rng = np.random.default_rng(seed)
    b1, b2 = sessions_sample(dfs[d1], a.sessions, rng), sessions_sample(dfs[d2], a.sessions, rng)
    X1, _, _, names = td.get_xy(b1, man, freq_ref=[dfs[d1], dfs[d2]])
    X2, *_ = td.get_xy(b2, man, freq_ref=[dfs[d1], dfs[d2]])
    p = X1.shape[1]
    X1, Y1, X2, Y2, D = bu.make_quant_concept_pair(
        len(X1),
        p,
        0.5,
        seed,
        frac_signal=a.frac_signal,
        snr=1.0,
        shift_ratio=SETTINGS[setting],
        frac_drift=0.5,
        X_given=(X1, X2),
    )
    smd = np.abs(X2.mean(0) - X1.mean(0)) / (X1.std(0) + X2.std(0) + 1e-8)
    dec = np.setdiff1d(np.argsort(-smd)[: max(1, int(0.1 * p))], D)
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
    S = Stats(np.vstack([X1, X2]), np.r_[Y1, Y2], len(X1))
    z = S.z(np.r_[np.ones(len(X1)), np.zeros(len(X2))].astype(np.float32))
    scores["zscore"] = np.maximum(np.abs(z[:p]), np.abs(z[p:]))
    K = min(a.K, p - len(D))
    mrng = np.random.default_rng(seed + 123)
    rows = [
        dict(
            setting=setting,
            rep=rep,
            days=f"{d1}->{d2}",
            method=m,
            n_drift=len(D),
            p=p,
            **pa.metrics(scores[m], D, dec, p, mrng, K + len(D)),
        )
        for m in pa.METHODS
    ]
    print(f"[{setting} rep {rep} days {d1}->{d2}] {time.perf_counter() - t0:.0f}s errors={errors}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["semisyn", "natural"], default="semisyn")
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--sessions", type=int, default=1000)
    ap.add_argument("--frac_signal", type=float, default=0.1)
    ap.add_argument("--K", type=int, default=60)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    man, dfs = load(range(1, 8))
    path = os.path.join(a.out, "results.csv")
    rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    done = {(r["setting"], r["rep"]) for r in rows}
    for rep in range(a.reps):
        for st in a.settings:
            if (st, rep) in done:
                continue
            rows += run_semisyn(rep, st, a, man, dfs)
            pd.DataFrame(rows).to_csv(path, index=False)
    open(os.path.join(a.out, "summary.md"), "w").write(
        pa.summarize(pd.DataFrame(rows), "TDSRec semi-synthetic (real X, injected concept drift)")
    )


if __name__ == "__main__":
    main()
