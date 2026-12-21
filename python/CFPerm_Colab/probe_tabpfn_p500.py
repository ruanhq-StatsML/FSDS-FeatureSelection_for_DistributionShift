"""Time one p=500 TabPFN outcome fit and record the checkpoint that actually loaded."""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))
sys.path.insert(0, str(HERE))
from run_p_sensitivity import seeds
from tabpfn_outcome import fit_tabpfn_outcome, predict_tabpfn_outcome


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--version", default="auto", choices=("auto", "default", "v2"))
    a = ap.parse_args()
    from CFPerm_AB import DGP, configs

    p = 500
    s = seeds(p, "A2", 2.0, 1)
    kw = configs(p)["A2"](2.0)
    df = DGP(p=p, seed=s["data"], **kw)
    X = np.ascontiguousarray(df.iloc[:, :p].to_numpy(), float)
    Y = df.Y.to_numpy(float)
    W = df["T"].to_numpy(int)
    train, test = np.array_split(np.random.default_rng(s["split"]).permutation(len(X)), 2)
    arm = train[W[train] == 0]
    t0 = time.time()
    model = fit_tabpfn_outcome(X[arm], Y[arm], seed=s["fit"], version=a.version)
    fit_seconds = time.time() - t0
    t1 = time.time()
    pred = predict_tabpfn_outcome(model, X[test])
    predict_seconds = time.time() - t1
    row = dict(
        version_requested=a.version,
        version_loaded=getattr(model, "_cfperm_tabpfn_version", None),
        fallback=getattr(model, "_cfperm_tabpfn_fallback", None),
        n_arm=int(len(arm)),
        p=p,
        fit_seconds=round(fit_seconds, 3),
        predict_seconds=round(predict_seconds, 3),
        pred_mean=float(np.mean(pred)),
        pred_sd=float(np.std(pred)),
        finite=bool(np.isfinite(pred).all()),
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
