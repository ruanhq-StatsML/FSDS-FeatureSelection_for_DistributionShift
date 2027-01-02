"""Aggregate main-stage CFPerm checkpoints into the A/B delivery tables.

SIGNED_SUM is recomputed from the saved VIMP matrix and is not a protocol test.
The four protocol tests are absolute SUM, MAX, calibrated SUM-MAX, and Q.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))
from CFPerm_AB import DGP, DGPs, baseline, grid, seeds
from check_design import check, design as design_row
from summarize import wilson

TESTS = ("SIGNED_SUM", "SUM", "MAX", "SUMMAX", "Q")
PROTOCOL_TESTS = ("SUM", "MAX", "SUMMAX", "Q")
FEATURES = [f"X_{j}" for j in range(1, 21)]
ALPHA = 0.05
R_MAIN = 500
B_MAIN = 999


def signed_stats(V):
    return np.asarray(V, float).sum(axis=1)


def protocol_pvalues(scores):
    V = np.asarray(scores[:, :20], float)
    Q = np.asarray(scores[:, 20], float)
    L = len(V)
    S = np.abs(V).sum(axis=1)
    M = np.abs(V).max(axis=1)
    pS = rankdata(-S, method="max") / L
    pM = rankdata(-M, method="max") / L
    q = np.minimum(pS, pM)
    signed = signed_stats(V)
    p_signed = float((1 + np.sum(signed[1:] >= signed[0])) / L)
    return dict(
        S=S, M=M, Q=Q, signed=signed, pS=pS, pM=pM, q=q,
        p_SUM=float(pS[0]), p_MAX=float(pM[0]), p_SUMMAX=float(np.mean(q <= q[0])),
        p_Q=float(np.mean(Q >= Q[0])), p_SIGNED_SUM=p_signed,
    )


def locate(raw_roots):
    found = {}
    failed = []
    for root in raw_roots:
        root = Path(root)
        raw = root / "raw" if (root / "raw").is_dir() else root
        fail_dir = root / "failed" if (root / "failed").is_dir() else root.parent / "failed"
        if fail_dir.is_dir():
            failed.extend(sorted(fail_dir.glob("*.json")))
        for path in sorted(raw.glob("s*_r*.npz")):
            i = int(path.stem[1:3])
            r = int(path.stem.split("_r")[1])
            key = (i, r)
            if key in found:
                raise ValueError(f"duplicate checkpoint {path} and {found[key]}")
            found[key] = path
    return found, failed


def truth_on_star(i, r):
    name, d = grid[i]
    kw = DGPs[name](d)
    s = seeds(i, r, "main")
    star = np.random.default_rng(s["star"]).normal(size=(1000, 20))
    beta0 = baseline(20)
    return kw.get("mean_shift", 0) + star @ (kw.get("beta1", beta0) - beta0)


def dgp_frame(i, r):
    name, d = grid[i]
    return DGP(**DGPs[name](d), seed=seeds(i, r, "main")["data"], epsilon=1)


def load_replicate(path, i, r, statistics):
    s = seeds(i, r, "main")
    with np.load(path, allow_pickle=False) as z:
        if str(z["stage"]) != "main" or int(z["grid_id"]) != i or int(z["rep"]) != r:
            raise ValueError(f"header mismatch in {path}")
        if int(z["n_perm"]) != B_MAIN or str(z["model_e"]) != "rf_classifier":
            raise ValueError(f"protocol mismatch in {path}")
        if any(int(z["seed_" + k]) != v for k, v in s.items()):
            raise ValueError(f"seed mismatch in {path}")
        scores = np.asarray(z["scores"], float)
        tau = np.asarray(z["tau0"], float)
        truth = np.asarray(z["truth"], float)
        propensity = np.asarray(z["propensity"], float)
        pseudo = np.asarray(z["pseudo"], float)
        train = np.asarray(z["train"])
        test = np.asarray(z["test"])
        stored = {k: float(z[k]) for k in ("p_sum", "p_max", "p_summax", "p_Q")}
        cpu_seconds = float(z["cpu_seconds"])
        feature_p = np.asarray(z["feature_specific_pval"], float)
        threshold = float(z["threshold"])
        rejected_feature = np.asarray(z["rejected_feature"])
        rej_alter = int(z["rej_alter"])
        rej_whole = int(z["rej_whole"])

    if scores.shape != (B_MAIN + 1, 24) or not np.isfinite(scores).all():
        raise ValueError(f"bad scores in {path}")
    if tau.shape != (1000,) or truth.shape != (1000,):
        raise ValueError(f"bad tau/truth in {path}")
    if propensity.shape != (500,) or pseudo.shape != (500,):
        raise ValueError(f"bad holdout vectors in {path}")
    if train.shape != (500,) or test.shape != (500,):
        raise ValueError(f"bad split in {path}")
    if set(train).intersection(test) or len(set(train).union(test)) != 1000:
        raise ValueError(f"split is not a partition in {path}")

    calc = protocol_pvalues(scores)
    for name, key in (("p_SUM", "p_sum"), ("p_MAX", "p_max"), ("p_SUMMAX", "p_summax"), ("p_Q", "p_Q")):
        if abs(calc[name] - stored[key]) > 1e-12:
            raise ValueError(f"{name} mismatch in {path}: {calc[name]} vs {stored[key]}")
        if not (0 < calc[name] <= 1):
            raise ValueError(f"nonpositive p-value in {path}")
    if not (0 < calc["p_SIGNED_SUM"] <= 1):
        raise ValueError(f"nonpositive SIGNED_SUM p-value in {path}")

    expected_truth = truth_on_star(i, r)
    if not np.allclose(truth, expected_truth, atol=1e-12, rtol=0):
        raise ValueError(f"truth mismatch in {path}")
    df = dgp_frame(i, r)
    W = df["T"].to_numpy()
    if W[train].sum() != scores[0, 23]:
        raise ValueError(f"observed train labeling is not row 0 in {path}")

    name, strength = grid[i]
    err = tau - truth
    row = dict(
        stage="main", **design_row(i), rep=r, master=20261221, n_perm=B_MAIN, alpha=ALPHA,
        status="valid", path=str(path), cpu_seconds=cpu_seconds,
        S=float(calc["S"][0]), M=float(calc["M"][0]), Q=float(calc["Q"][0]),
        SIGNED=float(calc["signed"][0]),
        theta=float(tau.mean()), tau_sd=float(tau.std(ddof=0)),
        level_sq=float(tau.mean() ** 2), H=float(tau.var()),
        truth_mean=float(truth.mean()), truth_Q=float(np.mean(truth ** 2)),
        MSE=float(np.mean(err ** 2)),
        S_perm50=float(np.median(calc["S"][1:])), S_perm95=float(np.quantile(calc["S"][1:], 0.95)),
        M_perm50=float(np.median(calc["M"][1:])), M_perm95=float(np.quantile(calc["M"][1:], 0.95)),
        Q_perm50=float(np.median(calc["Q"][1:])), Q_perm95=float(np.quantile(calc["Q"][1:], 0.95)),
        SIGNED_perm50=float(np.median(calc["signed"][1:])),
        SIGNED_perm95=float(np.quantile(calc["signed"][1:], 0.95)),
        threshold=threshold, n_selected=int(len(rejected_feature)),
        rej_alter=rej_alter, rej_whole=rej_whole,
        **{"seed_" + k: v for k, v in s.items()},
    )
    for test_name in TESTS:
        p = calc["p_" + test_name]
        row["p_" + test_name] = p
        row["reject_" + test_name] = int(p <= ALPHA)
    for j, v in enumerate(scores[0, :20], 1):
        row[f"V_{j}"] = float(v)
        row[f"feature_p_{j}"] = float(feature_p[j - 1])
    for t in (0, 1):
        idx = (test >= 500) == t
        e, y = propensity[idx], pseudo[idx]
        row[f"holdout_n{t}"] = int(idx.sum())
        for pct in (5, 50, 95):
            row[f"e{t}_p{pct:02d}"] = float(np.percentile(e, pct))
        row[f"e{t}_clip"] = float(np.mean((e < 0.01) | (e > 0.99)))
        row[f"psi{t}_mean"] = float(y.mean())
        row[f"psi{t}_sd"] = float(y.std(ddof=1))
        row[f"e{t}_mean"] = float(e.mean())
    statistics.writerows(
        (i, name, "" if strength is None else strength, r, b, int(b == 0),
         float(calc["S"][b]), float(calc["M"][b]), float(calc["Q"][b]),
         float(calc["signed"][b]), float(calc["pS"][b]), float(calc["pM"][b]),
         float(calc["q"][b]))
        for b in range(B_MAIN + 1)
    )
    return row


def rate_table(frame):
    rows = []
    for i, g in frame.groupby("grid_id"):
        base = design_row(int(i))
        for test in TESTS:
            k = int(g["reject_" + test].sum())
            w = wilson(k, len(g))
            rows.append(dict(**base, test=test, valid=len(g), **w))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--require-complete", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    found, failed_files = locate(a.raw)
    expected = {(i, r) for i in range(len(grid)) for r in range(1, R_MAIN + 1)}
    missing = sorted(expected - set(found))
    extra = sorted(set(found) - expected)
    inventory = dict(
        found=len(found), expected=len(expected), missing=len(missing), extra=len(extra),
        failed_files=len(failed_files),
        missing_examples=[f"s{i:02d}_r{r:03d}" for i, r in missing[:20]],
        failed_examples=[str(x) for x in failed_files[:20]],
    )
    (a.out / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    if extra:
        raise SystemExit(f"checkpoints outside the main grid: {extra[:5]}")
    if failed_files:
        raise SystemExit(f"{len(failed_files)} failed fits are recorded; do not drop them")
    if a.require_complete and missing:
        raise SystemExit(f"{len(missing)} checkpoints missing; first {missing[0]}")
    if not found:
        raise SystemExit("no checkpoints")

    stats_path = a.out / "statistics.csv.gz"
    rows = []
    with gzip.open(stats_path, "wt", compresslevel=2, newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow("grid_id setting strength rep b observed S M Q SIGNED pS pM q".split())
        for i, r in sorted(found):
            rows.append(load_replicate(found[(i, r)], i, r, writer))

    frame = pd.DataFrame(rows).sort_values(["grid_id", "rep"])
    frame.to_csv(a.out / "replicates.csv.gz", index=False)
    rates = rate_table(frame)
    rates.to_csv(a.out / "wilson.csv", index=False)

    summary = []
    for i, g in frame.groupby("grid_id"):
        row = dict(**design_row(int(i)), valid=len(g), n_perm=B_MAIN, alpha=ALPHA,
                   cpu_seconds=float(g.cpu_seconds.mean()),
                   MSE=float(g.MSE.mean()), Q=float(g.Q.mean()))
        for test in TESTS:
            w = wilson(int(g["reject_" + test].sum()), len(g))
            # Q is the mean observed statistic. Its rejection rate is Q_rate.
            rate_key = "Q_rate" if test == "Q" else test
            row[rate_key] = w["rate"]
            row[f"{test}_k"] = w["k"]
            row[f"{test}_mcse"] = w["mcse"]
            row[f"{test}_lo"] = w["lo"]
            row[f"{test}_hi"] = w["hi"]
        summary.append(row)
    pd.DataFrame(summary).sort_values("grid_id").to_csv(a.out / "summary.csv", index=False)

    diag_cols = [
        "theta", "tau_sd", "level_sq", "H", "Q", "truth_mean", "truth_Q", "MSE",
        "S", "M", "SIGNED", "S_perm50", "S_perm95", "M_perm50", "M_perm95",
        "Q_perm50", "Q_perm95", "SIGNED_perm50", "SIGNED_perm95",
    ]
    diag_cols += [c for c in frame.columns if c.startswith(("e0_", "e1_", "psi0_", "psi1_", "holdout_"))]
    frame.groupby(["grid_id", "setting"])[diag_cols].quantile([0.25, 0.5, 0.75]).rename_axis(
        ["grid_id", "setting", "quantile"]
    ).to_csv(a.out / "diagnostics.csv")

    v = frame.melt(["grid_id", "setting", "rep"], [f"V_{j}" for j in range(1, 21)], "feature", "V")
    v["absV"] = v.V.abs()
    v.groupby(["grid_id", "setting", "feature"])[["V", "absV"]].quantile([0.25, 0.5, 0.75]).rename_axis(
        ["grid_id", "setting", "feature", "quantile"]
    ).to_csv(a.out / "feature_summary.csv")

    # Moment audit regenerates the DGP from the recorded seeds. It does not refit CFPerm.
    if a.require_complete or not missing:
        checks = [check(i, "main", R_MAIN) for i in range(len(grid))]
        pd.concat(checks, ignore_index=True).to_csv(a.out / "design_check.csv", index=False)
    pd.DataFrame([design_row(i) for i in range(len(grid))]).to_csv(a.out / "design.csv", index=False)

    runtime = dict(
        valid=len(frame),
        cpu_seconds=float(frame.cpu_seconds.sum()),
        cpu_hours=float(frame.cpu_seconds.sum() / 3600),
        mean_cpu_seconds=float(frame.cpu_seconds.mean()),
        complete=not missing and not failed_files,
        missing=len(missing),
    )
    (a.out / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")
    print(json.dumps(dict(inventory, **runtime), indent=2))


if __name__ == "__main__":
    main()
