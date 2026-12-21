"""Aggregate CFPerm dimension-sensitivity checkpoints."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = []
    for raw in a.raw:
        folder = raw / "raw" if (raw / "raw").is_dir() else raw
        for path in sorted(folder.glob("*.json")):
            rows.append(json.loads(path.read_text()))
    if not rows:
        raise SystemExit("No checkpoints")
    frame = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    frame.sort_values(["p", "setting", "strength", "rep"]).to_csv(a.out / "replicates.csv", index=False)
    keys = ["p", "setting", "strength"]
    metrics = ["Q", "level_sq", "H", "MSE", "truth_Q", "tau_mean", "psi_var", "e_sd",
               "n_selected", "seconds", "rej_Q", "rej_SUMMAX", "rej_signed_sum", "rej_sum", "rej_max",
               "rej_alter", "rej_whole"]
    if "rej_signed_sum" not in frame.columns:
        frame["rej_signed_sum"] = np.nan
    frame = frame.rename(columns={"rej_summax": "rej_SUMMAX"})
    grouped = []
    for key, g in frame.groupby(keys, dropna=False):
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        row["R"] = int(len(g))
        for m in metrics:
            row[m] = float(g[m].mean())
            row[m + "_se"] = float(g[m].std(ddof=1) / np.sqrt(len(g))) if len(g) > 1 else 0.0
        # Selected-feature concentration: share of listed features that are the designed coordinate.
        hits = []
        for _, r in g.iterrows():
            chosen = list(r["rejected_feature"])
            if r["setting"] in ("A3", "B1", "B4"):
                hits.append(float(0 in chosen))
            elif r["setting"] in ("A5", "B2", "B5"):
                hits.append(float(5 in chosen))
            elif r["setting"] == "A2":
                hits.append(float(len(set(chosen) & set(range(5))) / max(len(chosen), 1)))
            else:
                hits.append(np.nan)
        row["target_hit"] = float(np.nanmean(hits)) if np.isfinite(hits).any() else None
        grouped.append(row)
    summary = pd.DataFrame(grouped).sort_values(["setting", "strength", "p"])
    summary.to_csv(a.out / "summary.csv", index=False)
    print(summary.to_string(index=False))
    print(json.dumps(dict(replicates=int(len(frame)), cells=int(len(summary)))))


if __name__ == "__main__":
    main()
