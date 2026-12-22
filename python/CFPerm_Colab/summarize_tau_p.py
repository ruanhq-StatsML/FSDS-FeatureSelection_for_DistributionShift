"""Summarize observed tau estimation error by p and setting."""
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
    frame.sort_values(["p", "setting", "rep"]).to_csv(a.out / "replicates.csv", index=False)
    out_rows = []
    for (p, setting, strength), g in frame.groupby(["p", "setting", "strength"], dropna=False):
        out_rows.append(dict(
            p=int(p), setting=setting, strength=strength, R=int(len(g)),
            MSE=float(g.MSE.mean()), MSE_se=float(g.MSE.sem()) if len(g) > 1 else 0.0,
            Q=float(g.Q.mean()), truth_Q=float(g.truth_Q.mean()),
            level_sq=float(g.level_sq.mean()), H=float(g.H.mean()),
            corr=float(g["corr"].mean()) if g["corr"].notna().any() else None,
            psi_var=float(g.psi_var.mean()), e_sd=float(g.e_sd.mean()),
            seconds=float(g.seconds.mean()),
        ))
    summary = pd.DataFrame(out_rows).sort_values(["setting", "p"])
    summary.to_csv(a.out / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
