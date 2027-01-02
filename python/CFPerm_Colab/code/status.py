"""Audit existing checkpoints without fitting, retrying or replacing a dataset."""
import argparse
import json
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from CFPerm_AB import STAGES, grid, seeds
from uploaded_rules import uploaded_rules

STATES = ("valid", "unverified", "failed", "pending")
T = np.repeat([0, 1], 500)


def check_scores(z, B, s, row):
    a = z["scores"]
    if a.shape != (B + 1, 24):
        raise ValueError(f"scores shape {a.shape}, expected {(B + 1, 24)}")
    train, test = np.split(np.random.default_rng(s["split"]).permutation(len(T)), 2)
    for key, idx in (("train", train), ("test", test)):
        if not np.array_equal(z[key], idx):
            raise ValueError(f"{key} split mismatch")

    rng = np.random.default_rng(s["labels"])
    counts = np.empty(B + 1, int)
    for b in range(B + 1):
        labels = T if b == 0 else rng.permutation(T)
        counts[b] = labels[train].sum()
    for bad, reason in [
        (~np.isfinite(a).all(axis=1), "nonfinite score"),
        (a[:, 23] != counts, "train_n1 mismatch"),
        (~np.isclose(a[:, 20], a[:, 21]**2 + a[:, 22], rtol=1e-12, atol=1e-12), "Q mismatch"),
    ]:
        if bad.any():
            row["failed_b"] = int(np.flatnonzero(bad)[0])
            raise ValueError(reason)

    def tail(x):
        return len(x) - np.searchsorted(np.sort(x), x, side="left")

    V = np.abs(a[:, :20])
    S, M = tail(V.sum(axis=1)), tail(V.max(axis=1))
    q = np.minimum(S, M)
    hits = dict(sum=S[0], max=M[0], summax=(q <= q[0]).sum(), Q=(a[:, 20] >= a[0, 20]).sum())
    for test, k in hits.items():
        p = k / (B + 1)
        if not np.array_equal(z["p_" + test], p) or not np.array_equal(z["rej_" + test], int(p <= .05)):
            raise ValueError(f"{test} rank or decision mismatch")
    rules = uploaded_rules(a[0, :20], a[1:, :20].T)
    for k in ("threshold", "rejected_feature", "rejected", "rej_alter", "rej_whole", "feature_specific_pval"):
        if not np.array_equal(z[k], rules[k]):
            raise ValueError(f"{k} mismatch")


def inspect(path, stage, B, i, r, s, row):
    with np.load(path, allow_pickle=False) as data:
        z = {k: data[k] for k in data.files}
    expected = dict(stage=stage, grid_id=i, rep=r, n_perm=B, model_e="rf_classifier",
                    epsilon=1, **{"seed_" + k: v for k, v in s.items()})
    if z["scores"].ndim:
        row["n_labelings"] = len(z["scores"])
    for k, value in expected.items():
        if not np.array_equal(z[k], value):
            raise ValueError(f"{k} mismatch")
    for k in ("start", "end", "cpu_seconds"):
        if z[k].shape or not np.isfinite(z[k]) or z[k] < 0:
            raise ValueError(f"invalid {k}")
    if z["end"] < z["start"]:
        raise ValueError("end before start")
    row.update({k: float(z[k]) for k in ("start", "end", "cpu_seconds")})
    check_scores(z, B, s, row)
    for k, n in dict(tau0=1000, truth=1000, propensity=500, pseudo=500,
                     q1_upper=20, feature_specific_pval=20).items():
        if z[k].shape != (n,) or not np.isfinite(z[k]).all():
            if k in ("tau0", "propensity", "pseudo"):
                row["failed_b"] = 0
            raise ValueError(f"invalid {k}")
    if not np.isclose(np.mean(z["tau0"]**2), z["scores"][0, 20], rtol=1e-12, atol=1e-12):
        row["failed_b"] = 0
        raise ValueError("observed Q differs from tau0")


def manifest(root, stage, quick):
    R, B, ids = STAGES[stage]
    raw = {f.stem: f for f in (root / "raw").glob("*.npz")}
    failed = {f.stem: f for f in (root / "failed").glob("*.json")}
    for i in ids:
        name, d = grid[i]
        for r in range(1, R + 1):
            key = f"s{i:02}_r{r:03}"
            s = seeds(i, r, stage)
            row = dict(stage=stage, grid_id=i, setting=name, strength=d, rep=r,
                       **{"seed_" + k: v for k, v in s.items()},
                       expected_labelings=B + 1, present=int(key in raw), n_labelings=None,
                       status="pending", failed_b=None, reason="", start=None, end=None, cpu_seconds=None)
            try:
                if key in failed:
                    mark = json.loads(failed[key].read_text())
                    b = mark.get("b", mark.get("failed_b"))
                    if b is not None and (type(b) is not int or not 0 <= b <= B):
                        raise ValueError("Invalid failed labeling index")
                    row.update(status="failed", failed_b=b, reason=str(mark.get("reason") or "Fit failed"))
                    for k in ("start", "end", "cpu_seconds"):
                        value = mark.get(k)
                        if isinstance(value, (float, int)) and np.isfinite(value) and value >= 0:
                            row[k] = value
                    if key in raw:
                        row["reason"] += " | Failure record retained despite checkpoint"
                elif key not in raw:
                    row["reason"] = "No committed checkpoint"
                elif quick:
                    row["status"] = "unverified"
                else:
                    inspect(raw[key], stage, B, i, r, s, row)
                    row["status"] = "valid"
            except Exception as exc:
                row.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
            n = row["n_labelings"]
            row["n_observed"] = int(n > 0) if n is not None else None
            row["n_permuted"] = max(n - 1, 0) if n is not None else None
            yield row


def by_cell(df):
    x = df.assign(**{k: df.status.eq(k) for k in STATES})
    x["valid_labelings"] = x.n_labelings.where(x.valid, 0)
    x["expected"] = 1
    columns = ["expected", "present", *STATES, "expected_labelings", "n_labelings",
               "valid_labelings", "cpu_seconds"]
    cells = x.groupby(["stage", "grid_id", "setting", "strength"], dropna=False,
                      as_index=False)[columns].sum(min_count=1)
    cells["complete"] = cells.valid.eq(cells.expected).astype(int)
    return cells


def processor():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def runtime(root, stage, quick, df, cells):
    R, B, ids = STAGES[stage]
    runs = [json.loads(p.read_text()) for p in sorted(root.glob("run_*.json"))]
    runs = sorted((r for r in runs if r["stage"] == stage), key=lambda r: r["start"])
    first = runs[0]["start"] if runs else None
    last = float(df.end.max()) if not quick and df.end.notna().any() else None
    elapsed = last - first if first is not None and last is not None and last >= first else None
    timings = df.cpu_seconds.dropna()
    streams = df.filter(regex="^seed_")
    return dict(stage=stage, quick=quick, complete=bool(df.status.eq("valid").all()),
                R=R, B=B, expected_cells=len(ids), complete_cells=int(cells.complete.sum()),
                expected_rows=len(df), expected_labelings=len(df) * (B + 1),
                present_rows=int(df.present.sum()), valid_labelings=int(cells.valid_labelings.sum()),
                **{k + "_rows": int(df.status.eq(k).sum()) for k in STATES},
                distinct_seed_tuples=len(streams.drop_duplicates()),
                distinct_seeds=int(np.unique(streams.to_numpy()).size),
                run_count=len(runs), workers=runs[-1]["workers"] if runs else None,
                workers_by_run=[r["workers"] for r in runs], threads_per_worker=1,
                cpu_count=runs[-1].get("available_cpu") if runs else os.cpu_count(),
                os=platform.system(), architecture=platform.machine(), processor=processor(),
                python=platform.python_version(), start=first, end=last, elapsed_seconds=elapsed,
                timed_rows=len(timings), cpu_seconds=float(timings.sum()) if len(timings) else None,
                timing="First run start to last recorded draw end, including pauses. CPU sums timed draws only.",
                notes="Hardware describes the audit environment. Quick mode skips NPZ files. Blank fields are unknown.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--quick", action="store_true", help="Check presence only. Never mark a draw valid.")
    a = p.parse_args()
    root = a.root or Path(a.stage)
    out = a.out or root / "results"
    df = pd.DataFrame(manifest(root, a.stage, a.quick))
    for k in ("n_labelings", "n_observed", "n_permuted", "failed_b"):
        df[k] = df[k].astype("Int64")
    cells = by_cell(df)
    bad = df[df.status.isin(["failed", "pending"])]
    report = runtime(root, a.stage, a.quick, df, cells)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in [("status_manifest", df), ("status_by_cell", cells), ("failed_or_missing", bad)]:
        file = out / (name + ".csv")
        tmp = file.with_suffix(".csv.tmp")
        table.to_csv(tmp, index=False)
        tmp.replace(file)
    tmp = out / "runtime.json.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(out / "runtime.json")
    print(a.stage, *(f"{report[k + '_rows']} {k}" for k in STATES))
    return int(report["failed_rows"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
