"""Summarize the RLVR runs: target performance and cost to reach matched performance.

Target level per (pair, metric): the peak of the uniform-GRPO arm's
seed-averaged, 3-point moving-average target-domain curve.  For each arm:
    steps_to_match       first GRPO step whose smoothed curve reaches the target
    train_min_to_match   training wall-clock (GRPO + all FSDS work, eval excluded)
                         at that step
Metrics:
    p_B    mean probability of the verifiable reward on the target eval set
    acc_B  greedy exact-match accuracy on the target eval set
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results", "rlvr")
ARMS = ["uniform", "cov_iw", "porisk"]
METRICS = ("p_B", "acc_B")


def load():
    runs = []
    for path in sorted(glob.glob(os.path.join(ROOT, "*", "*_seed*.json"))):
        with open(path) as f:
            r = json.load(f)
        a = r["args"]
        c = pd.DataFrame(r["curve"])
        c["pair"], c["arm"], c["seed"] = a["pair"], a["arm"], a["seed"]
        runs.append((a, c, r))
    return runs


def smooth(y, k=3):
    y = np.asarray(y, float)
    return np.array([y[max(0, i - k // 2): i + k // 2 + 1].mean() for i in range(len(y))])


def first_hit(curve, metric, target):
    s = smooth(curve[metric].to_numpy())
    steps = curve["step"].to_numpy()
    hit = np.where((s >= target - 1e-12) & (steps > 0))[0]
    if not len(hit):
        return None, None
    i = hit[0]
    return int(steps[i]), float(curve["train_wall"].iloc[i]) / 60


def main():
    runs = load()
    if not runs:
        print("no runs found under", ROOT)
        return
    curves = pd.concat([c for _, c, _ in runs])
    mean_curves = curves.groupby(["pair", "arm", "step"]).mean(numeric_only=True).reset_index()
    rows = []
    for pair, g in mean_curves.groupby("pair"):
        base = g[g.arm == "uniform"].sort_values("step")
        if base.empty:
            continue
        targets = {m: smooth(base[m]).max() for m in METRICS}
        for arm in ARMS:
            ga = g[g.arm == arm].sort_values("step")
            if ga.empty:
                continue
            per_seed = curves[(curves.pair == pair) & (curves.arm == arm)]
            fin = per_seed.groupby("seed")[["p_B", "acc_B", "p_A", "acc_A"]].apply(
                lambda d: d.tail(3).mean())
            peak = per_seed.groupby("seed")["p_B"].apply(lambda s: smooth(s).max())
            row = {"pair": pair, "arm": arm, "n_seeds": per_seed.seed.nunique(), "steps": int(ga.step.max()),
                   "p_B@0": ga.p_B.iloc[0], "acc_B@0": ga.acc_B.iloc[0],
                   "p_B_peak": peak.mean(), "p_B_peak_sd": peak.std(ddof=1) if len(peak) > 1 else np.nan}
            for m in ("p_B", "acc_B", "p_A", "acc_A"):
                row[f"{m}_final"] = fin[m].mean()
            for m in METRICS:
                st, tw = first_hit(ga, m, targets[m])
                row[f"target_{m}"] = targets[m]
                row[f"steps_to_match_{m}"] = st
                row[f"train_min_to_match_{m}"] = tw
            row["train_min_total"] = ga.train_wall.max() / 60
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(df.round(3).to_string(index=False))

    fsds_rows = []
    for a, _, r in runs:
        for i, f in enumerate(r.get("fsds", [])):
            row = {"pair": a["pair"], "arm": a["arm"], "seed": a["seed"], "refresh": i}
            row.update({k: v for k, v in f.items() if isinstance(v, (int, float))})
            if "selected" in f:
                row["selected"] = " ".join(f["selected"])
            fsds_rows.append(row)
    if fsds_rows:
        pd.DataFrame(fsds_rows).to_csv(os.path.join(ROOT, "fsds_diagnostics.csv"), index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    pairs = sorted(mean_curves.pair.unique())
    fig, axes = plt.subplots(2, len(pairs), figsize=(4.2 * len(pairs), 6.5), squeeze=False)
    colors = {"uniform": "tab:gray", "cov_iw": "tab:blue", "porisk": "tab:red"}
    for j, pair in enumerate(pairs):
        for i, m in enumerate(METRICS):
            ax = axes[i, j]
            for arm in ARMS:
                g = mean_curves[(mean_curves.pair == pair) & (mean_curves.arm == arm)].sort_values("step")
                if not g.empty:
                    ax.plot(g.step, smooth(g[m]), label=arm, color=colors[arm])
            base = mean_curves[(mean_curves.pair == pair) & (mean_curves.arm == "uniform")].sort_values("step")
            if not base.empty:
                ax.axhline(smooth(base[m]).max(), color="k", ls=":", lw=0.8)
            ax.set_title(f"{pair}: {m}")
            ax.set_xlabel("GRPO step")
            ax.grid(alpha=0.3)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "curves.png"), dpi=120)


if __name__ == "__main__":
    main()
