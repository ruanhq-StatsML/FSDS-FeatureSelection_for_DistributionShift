"""Summarize completed main-stage checkpoints for a round range."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))
from CFPerm_AB import grid, seeds
from summarize import design, wilson

# SIGNED_SUM is recomputed from the saved VIMP matrix. The fit already stored that matrix,
# so this test adds no refit. SUM remains the absolute-sum statistic written by the runner.
TESTS = ("SIGNED_SUM", "SUM", "MAX", "SUMMAX", "Q")
KEYS = {"SUM": "sum", "MAX": "max", "SUMMAX": "summax", "Q": "Q"}


def signed_sum_pvalue(scores):
    signed = np.asarray(scores[:, :20], float).sum(axis=1)
    return float((1 + np.sum(signed[1:] >= signed[0])) / signed.size)


def load_row(path, i, r):
    s = seeds(i, r, "main")
    with np.load(path, allow_pickle=False) as z:
        if int(z["grid_id"]) != i or int(z["rep"]) != r or int(z["n_perm"]) != 999:
            raise ValueError(f"header mismatch in {path}")
        if any(int(z["seed_" + k]) != v for k, v in s.items()):
            raise ValueError(f"seed mismatch in {path}")
        tau, truth = z["tau0"], z["truth"]
        row = dict(**design(i), rep=r, MSE=float(np.mean((tau - truth) ** 2)),
                   Q=float(np.mean(tau ** 2)), level_sq=float(tau.mean() ** 2),
                   H=float(tau.var()), cpu_seconds=float(z["cpu_seconds"]),
                   rej_alter=int(z["rej_alter"]), rej_whole=int(z["rej_whole"]),
                   n_selected=int(len(z["rejected_feature"])))
        p_signed = signed_sum_pvalue(z["scores"])
        row["p_SIGNED_SUM"] = p_signed
        row["reject_SIGNED_SUM"] = int(p_signed <= 0.05)
        for name, key in KEYS.items():
            row["p_" + name] = float(z["p_" + key])
            row["reject_" + name] = int(z["rej_" + key])
        for j, v in enumerate(z["scores"][0, :20], 1):
            row[f"V_{j}"] = float(v)
    return row


def summarize(frame, reps):
    rows = []
    for i, g in frame.groupby("grid_id"):
        have = sorted(g.rep.tolist())
        row = dict(**design(int(i)), R=len(have), n_perm=999, alpha=0.05,
                   MSE=g.MSE.mean(), MSE_se=g.MSE.sem(), Q=g.Q.mean(),
                   level_sq=g.level_sq.mean(), H=g.H.mean(),
                   rej_alter=g.rej_alter.mean(), rej_whole=g.rej_whole.mean(),
                   n_selected=g.n_selected.mean(), cpu_seconds=g.cpu_seconds.mean())
        for t in TESTS:
            w = wilson(int(g["reject_" + t].sum()), len(g))
            row[t if t != "Q" else "Q_rate"] = w["rate"]
            for k in ("k", "lo", "hi", "mcse"):
                row[f"{t}_{k}"] = w[k]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("grid_id")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, action="append", required=True)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--last", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    seen = set()
    for raw in a.raw:
        folder = raw / "raw" if (raw / "raw").is_dir() else raw
        for path in sorted(folder.glob("s*_r*.npz")):
            i = int(path.stem[1:3])
            r = int(path.stem.split("_r")[1])
            if not (a.first <= r <= a.last):
                continue
            if (i, r) in seen:
                raise ValueError(f"duplicate checkpoint {i} {r}")
            seen.add((i, r))
            rows.append(load_row(path, i, r))
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise SystemExit("No checkpoints in range")
    frame.sort_values(["grid_id", "rep"]).to_csv(a.out / "replicates.csv", index=False)
    complete = [r for r in range(a.first, a.last + 1)
                if all(((i, r) in seen) for i in range(len(grid)))]
    summary = summarize(frame[frame.rep.isin(complete)] if complete else frame, complete)
    summary.to_csv(a.out / "summary.csv", index=False)
    mid = a.first + (a.last - a.first) // 2
    halves = {
        "all_complete": complete,
        "first_half": [r for r in complete if r <= mid],
        "second_half": [r for r in complete if r > mid],
    }
    comparison = summary[["grid_id", "setting", "strength", "metric"]].copy()
    for name, reps in halves.items():
        if not reps:
            continue
        table = summarize(frame[frame.rep.isin(reps)], reps)
        table.to_csv(a.out / f"summary_{name}.csv", index=False)
        for col in ("R", "MSE", "SIGNED_SUM", "SUM", "MAX", "SUMMAX", "Q_rate", "rej_alter", "rej_whole"):
            comparison[f"{col}_{name}"] = table[col].to_numpy()
    comparison.to_csv(a.out / "comparison.csv", index=False)
    info = dict(first=a.first, last=a.last, valid=len(seen),
                expected=(a.last - a.first + 1) * len(grid),
                complete_reps=complete, complete_R=len(complete),
                pending=(a.last - a.first + 1) * len(grid) - len(seen))
    (a.out / "progress.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
