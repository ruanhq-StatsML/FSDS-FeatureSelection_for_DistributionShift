"""End-to-end Gotcha toy: DoReMi vs PO-ReMi under Web CS + Code CD.

Simulates a Pythia-160M-style mixing loop at the (hidden-state, next-token-loss)
interface the real HF trainer would feed into ``POReMiEngine`` every 200 steps.

Usage
-----
    python run_toy_pipeline.py --out results/po_remi_gotcha
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from make_gotcha_data import build_reference_and_stream, simulate_downstream
from po_remi_engine import DoReMiEngine, POReMiEngine


def _write_csv(path: Path, rows: list, fieldnames: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run_method(method: str, pack: dict, steps: list[int], inject_step: int, seed: int):
    domains = pack["domains"]
    if method == "doremi":
        eng = DoReMiEngine(domains=domains, step_size=0.65, floor=0.06)
        eng.set_reference(pack["reference"])
    else:
        eng = POReMiEngine(
            domains=domains,
            ntree=80,
            n_folds=3,
            step_size=0.85,
            floor=0.06,
            ood_clip=0.08,
            seed=seed,
        )
        eng.set_reference(pack["reference"])

    traj = []
    for step in steps:
        phase = "pre" if step < inject_step else "post"
        snaps = pack["draw"](phase, step)
        upd = eng.update(step, snaps)
        row = {"step": step, "method": method, "phase": phase}
        for d in domains:
            row[f"w_{d}"] = upd.domain_probs[d]
            rep = upd.reports[d]
            row[f"loss_{d}"] = rep.mean_loss
            row[f"po_shift_{d}"] = rep.po_shift
            row[f"po_risk_{d}"] = rep.po_risk
            row[f"ood_{d}"] = rep.ood_frac
            row[f"overlap_{d}"] = rep.overlap
        traj.append(row)
    forget = simulate_downstream(eng.history, inject_step=inject_step)
    return traj, forget, eng


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=str(_HERE / "results" / "po_remi_gotcha"))
    ap.add_argument("--inject-step", type=int, default=1000)
    ap.add_argument("--end-step", type=int, default=2000)
    ap.add_argument("--every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n-ref", type=int, default=160)
    ap.add_argument("--n-val", type=int, default=120)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    steps = list(range(0, args.end_step + 1, args.every))
    if args.inject_step not in steps:
        steps.append(args.inject_step)
        steps = sorted(set(steps))

    pack = build_reference_and_stream(n_ref=args.n_ref, n_val=args.n_val, seed=args.seed)

    all_rows = []
    forget_rows = []
    summaries = {}
    for method in ("doremi", "po_remi"):
        print(f"[run] {method} ...", flush=True)
        traj, forget, eng = run_method(method, pack, steps, args.inject_step, args.seed)
        all_rows.extend(traj)
        for i, step in enumerate(forget["step"]):
            forget_rows.append(
                {
                    "method": method,
                    "step": step,
                    "humaneval": forget["humaneval"][i],
                    "mmlu": forget["mmlu"][i],
                }
            )
        # Highlight numbers after inject.
        post = [r for r in traj if r["step"] >= args.inject_step]
        last = post[-1]
        summaries[method] = {
            "final_weights": {d: last[f"w_{d}"] for d in pack["domains"]},
            "post_mean_loss": {d: float(np.mean([r[f"loss_{d}"] for r in post])) for d in pack["domains"]},
            "post_mean_po_shift": {
                d: float(np.nanmean([r[f"po_shift_{d}"] for r in post]))
                if method == "po_remi"
                else None
                for d in pack["domains"]
            },
            "final_humaneval": forget["humaneval"][-1],
            "final_mmlu": forget["mmlu"][-1],
        }
        print(
            f"  final w={summaries[method]['final_weights']} "
            f"HE={summaries[method]['final_humaneval']:.3f} "
            f"MMLU={summaries[method]['final_mmlu']:.3f}",
            flush=True,
        )

    fields = sorted({k for r in all_rows for k in r})
    _write_csv(out / "trajectory.csv", all_rows, fields)
    _write_csv(out / "forgetting.csv", forget_rows, ["method", "step", "humaneval", "mmlu"])
    (out / "summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=False))
    print(f"[done] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
