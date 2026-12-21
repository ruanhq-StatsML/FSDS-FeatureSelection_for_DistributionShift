"""Summarize tau RCA diagnostics by p and setting."""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    folder = a.raw / "raw" if (a.raw / "raw").is_dir() else a.raw
    rows = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
    if not rows:
        raise SystemExit("No checkpoints")
    frame = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(a.out / "replicates.csv", index=False)
    cols = ["MSE", "Q", "truth_Q", "corr", "mu_r2", "e_sd", "psi_var", "psi_tau_corr",
            "n_used", "used_frac", "support_hit", "support_split_share"]
    summary = frame.groupby(["p", "setting", "strength"], dropna=False)[cols].mean().reset_index()
    summary.insert(3, "R", frame.groupby(["p", "setting", "strength"], dropna=False).size().to_numpy())
    summary.to_csv(a.out / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
