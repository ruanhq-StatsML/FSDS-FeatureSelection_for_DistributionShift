"""Validate the SHAP monitor of the PO-risk pseudo-outcome regression.

1. Shift scenarios (same seeds / data as ``run_porisk_rf_benchmark.py``):
   how well does SHAP of tau_hat recover the truly shifted features, both as a
   ranking (all features) and as the null-calibrated ``significant`` set, and
   is ``status`` != "noise".
2. Null controls (no shift at all): ``status`` should be "noise" and the
   significant set empty -- the monitor's false-alarm rate.

Usage:  python run_porisk_shap_monitor.py --out ../results/porisk_shap
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd

from fsds_porisk_rf import RFConfig, selection_metrics
from porisk_shap import explain_po_regression, plot_monitor, summary_row
from run_porisk_rf_benchmark import (
    SYNTHETIC,
    TABULAR_DIR,
    TABULAR_SHIFTS,
    load_tabular,
)
from synthetic_DGP import generate_concept_drift_dgp, generate_covariate_shift_dgp

HERE = os.path.dirname(os.path.abspath(__file__))

NULLS = {
    "null_concept": lambda s: generate_concept_drift_dgp(delta_beta=0.0, rho=0.3, seed=s),
    "null_covariate": lambda s: generate_covariate_shift_dgp(gamma=0.0, rho=0.3, seed=s),
}


def one(X, Y, W, truth, seed, args, cfg, plot_path=None):
    t0 = time.perf_counter()
    res = explain_po_regression(X, Y, W, seed=seed, cfg=cfg, n_null=args.n_null, n_explain=args.n_explain)
    sec = time.perf_counter() - t0
    row = summary_row(res)
    row["seconds"] = sec
    if truth is not None:
        m = selection_metrics(res["importance"], truth, X.shape[1])
        row.update({f"shap_{k}": v for k, v in m.items() if k in ("F1", "selection_AUC", "precision", "recall")})
        sig = set(np.flatnonzero(res["significant"]).tolist())
        tp = len(sig & set(truth.tolist()))
        row["sig_precision"] = tp / len(sig) if sig else float("nan")
        row["sig_recall"] = tp / len(truth)
    if plot_path:
        plot_monitor(res, plot_path)
    for k in ("top", "top_share", "significant"):
        row[k] = ",".join(map(str, row[k]))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--null_reps", type=int, default=10)
    ap.add_argument("--n_tab", type=int, default=2000)
    ap.add_argument("--n_estimators", type=int, default=150)
    ap.add_argument("--n_null", type=int, default=19)
    ap.add_argument("--n_explain", type=int, default=400)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "porisk_shap"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cfg = RFConfig(n_estimators=args.n_estimators)
    rows = []
    out_csv = os.path.join(args.out, "metrics.csv")

    def flush():
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    for si, (name, (gen, truth)) in enumerate(SYNTHETIC.items()):
        for rep in range(args.reps):
            seed = 10_000 + 100 * si + rep
            X, Y, W = gen(seed)
            plot = os.path.join(args.out, f"monitor_{name}.png") if rep == 0 else None
            r = one(X, Y, W, np.asarray(truth), seed, args, cfg, plot)
            r.update(scenario="synthetic", dataset=name, shift=name, rep=rep)
            rows.append(r)
            print(f"[syn] {name} rep{rep} status={r['status']} F1={r['shap_F1']:.2f} sigP={r['sig_precision']:.2f} "
                  f"sigR={r['sig_recall']:.2f} R2={r['po_r2']:.3f} {r['seconds']:.1f}s", flush=True)
            flush()

    for ni, (name, gen) in enumerate(NULLS.items()):
        for rep in range(args.null_reps):
            seed = 30_000 + 100 * ni + rep
            X, Y, W = gen(seed)
            r = one(X, Y, W, None, seed, args, cfg)
            r.update(scenario="null", dataset=name, shift="none", rep=rep)
            rows.append(r)
            print(f"[null] {name} rep{rep} status={r['status']} n_sig={r['n_significant']} R2={r['po_r2']:.3f}", flush=True)
            flush()

    for di, path in enumerate(sorted(glob.glob(os.path.join(TABULAR_DIR, "df_*.csv")))):
        dname = os.path.basename(path)[3:-4]
        for shift, inject in TABULAR_SHIFTS.items():
            for rep in range(args.reps):
                seed = 20_000 + 100 * di + 10 * list(TABULAR_SHIFTS).index(shift) + rep
                a, b, c, d = load_tabular(path, args.n_tab, seed)
                if a.shape[1] < 3:
                    continue
                df1, df2, truth = inject(a, b, c, d, seed + 1)
                X = np.vstack([df1[:, :-1], df2[:, :-1]])
                Y = np.concatenate([df1[:, -1], df2[:, -1]])
                W = np.concatenate([np.zeros(len(df1), int), np.ones(len(df2), int)])
                r = one(X, Y, W, np.sort(np.asarray(truth, int)), seed, args, cfg)
                r.update(scenario="tabular", dataset=dname, shift=shift, rep=rep)
                rows.append(r)
                print(f"[tab] {dname}/{shift} rep{rep} status={r['status']} F1={r['shap_F1']:.2f} "
                      f"sigP={r['sig_precision']:.2f} sigR={r['sig_recall']:.2f} R2={r['po_r2']:.3f} {r['seconds']:.1f}s", flush=True)
                flush()

    df = pd.DataFrame(rows)
    shift_df = df[df.scenario != "null"]
    summary = shift_df.groupby(["scenario", "shift"]).agg(
        shap_F1=("shap_F1", "mean"), shap_AUC=("shap_selection_AUC", "mean"),
        sig_precision=("sig_precision", "mean"), sig_recall=("sig_recall", "mean"),
        po_r2=("po_r2", "mean"), frac_noise=("status", lambda s: float((s == "noise").mean())),
        rank_stability=("rank_stability", "mean"), additivity_err=("additivity_err", "max"),
        seconds=("seconds", "mean"),
    ).round(3).reset_index()
    summary.to_csv(os.path.join(args.out, "summary_shift.csv"), index=False)
    null_summary = df[df.scenario == "null"].groupby("dataset").agg(
        frac_noise=("status", lambda s: float((s == "noise").mean())),
        frac_weak=("status", lambda s: float((s == "weak").mean())),
        frac_ok=("status", lambda s: float((s == "ok").mean())),
        mean_n_significant=("n_significant", "mean"), po_r2=("po_r2", "mean"),
    ).round(3).reset_index()
    null_summary.to_csv(os.path.join(args.out, "summary_null.csv"), index=False)
    print(summary.to_string(index=False))
    print(null_summary.to_string(index=False))
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)


if __name__ == "__main__":
    main()
