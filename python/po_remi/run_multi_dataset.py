"""Comprehensive multi-dataset PO-ReMi vs DoReMi mixing benchmark.

Metrics (online pretraining use-case, no interpretability claims):
  - cs_chase: final weight on the CS domain (lower is better under cs_only/joint)
  - cd_weight: final weight on the CD domain (higher is better under cd_only/joint)
  - po_beats_doremi_cs: PO-ReMi puts less weight on CS domain than DoReMi
  - po_beats_doremi_cd: PO-ReMi puts more weight on CD domain than DoReMi
  - joint_correct: DoReMi ranks CS>CD and PO-ReMi ranks CD>CS (Gotcha pattern)

Usage:
  python run_multi_dataset.py --out results/po_remi_multidataset
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from datasets_suite import build_all_packs
from po_remi_engine import DoReMiEngine, POReMiEngine


def run_one(pack: dict, *, inject: int, end: int, every: int, seed: int) -> dict:
    domains = pack["domains"]
    steps = list(range(0, end + 1, every))
    if inject not in steps:
        steps = sorted(set(steps + [inject]))

    engines = {
        "doremi": DoReMiEngine(domains=domains, step_size=0.65, floor=0.06),
        "po_remi": POReMiEngine(
            domains=domains, ntree=70, n_folds=3, step_size=0.85, floor=0.06, ood_clip=0.08, seed=seed
        ),
    }
    for eng in engines.values():
        eng.set_reference(pack["reference"])

    last = {}
    post_loss = {m: defaultdict(list) for m in engines}
    post_po = {m: defaultdict(list) for m in engines}
    for step in steps:
        phase = "pre" if step < inject else "post"
        snaps = pack["draw"](phase, step)
        for method, eng in engines.items():
            upd = eng.update(step, snaps)
            if step >= inject:
                for d in domains:
                    post_loss[method][d].append(upd.reports[d].mean_loss)
                    if method == "po_remi":
                        post_po[method][d].append(upd.reports[d].po_shift)
            if step == steps[-1]:
                last[method] = dict(upd.domain_probs)

    row = {
        "dataset": pack["name"],
        "scenario": pack["scenario"],
        "cs_domain": pack.get("cs_domain") or "",
        "cd_domain": pack.get("cd_domain") or "",
    }
    for method, w in last.items():
        for d in domains:
            row[f"w_{method}_{d}"] = w[d]
        if pack.get("cs_domain"):
            row[f"w_{method}_cs"] = w[pack["cs_domain"]]
        if pack.get("cd_domain"):
            row[f"w_{method}_cd"] = w[pack["cd_domain"]]
        row[f"w_{method}_stable"] = w[pack["stable_domain"]]

    # Headlines
    cs = pack.get("cs_domain")
    cd = pack.get("cd_domain")
    if cs:
        row["po_less_cs_chase"] = int(last["po_remi"][cs] < last["doremi"][cs] - 1e-6)
        row["doremi_cs"] = last["doremi"][cs]
        row["poremi_cs"] = last["po_remi"][cs]
    else:
        row["po_less_cs_chase"] = ""
        row["doremi_cs"] = ""
        row["poremi_cs"] = ""
    if cd:
        row["po_more_cd_weight"] = int(last["po_remi"][cd] > last["doremi"][cd] + 1e-6)
        row["doremi_cd"] = last["doremi"][cd]
        row["poremi_cd"] = last["po_remi"][cd]
    else:
        row["po_more_cd_weight"] = ""
        row["doremi_cd"] = ""
        row["poremi_cd"] = ""

    if pack["scenario"] == "joint" and cs and cd:
        row["doremi_chases_cs"] = int(last["doremi"][cs] > last["doremi"][cd])
        row["poremi_chases_cd"] = int(last["po_remi"][cd] > last["po_remi"][cs])
        row["gotcha_pattern"] = int(row["doremi_chases_cs"] and row["poremi_chases_cd"])
    else:
        row["doremi_chases_cs"] = ""
        row["poremi_chases_cd"] = ""
        row["gotcha_pattern"] = ""

    # Mean post-inject signals
    for d in domains:
        row[f"loss_post_{d}"] = float(np.mean(post_loss["doremi"][d])) if post_loss["doremi"][d] else float("nan")
        row[f"po_post_{d}"] = float(np.mean(post_po["po_remi"][d])) if post_po["po_remi"][d] else float("nan")
    return row


def summarize(rows: list) -> dict:
    def _mean(keys, pred):
        vals = [float(r[k]) for r in rows if pred(r) for k in keys if r.get(k) not in ("", None)]
        # fix: pred filters rows; keys one at a time
        return vals

    out = {}
    cs_rows = [r for r in rows if r["scenario"] in ("cs_only", "joint") and r["po_less_cs_chase"] != ""]
    cd_rows = [r for r in rows if r["scenario"] in ("cd_only", "joint") and r["po_more_cd_weight"] != ""]
    joint_rows = [r for r in rows if r["scenario"] == "joint" and r["gotcha_pattern"] != ""]

    out["n_datasets"] = len(rows)
    out["cs_po_less_chase_rate"] = float(np.mean([int(r["po_less_cs_chase"]) for r in cs_rows])) if cs_rows else None
    out["cd_po_more_weight_rate"] = float(np.mean([int(r["po_more_cd_weight"]) for r in cd_rows])) if cd_rows else None
    out["joint_gotcha_rate"] = float(np.mean([int(r["gotcha_pattern"]) for r in joint_rows])) if joint_rows else None
    out["mean_doremi_cs"] = float(np.mean([float(r["doremi_cs"]) for r in cs_rows])) if cs_rows else None
    out["mean_poremi_cs"] = float(np.mean([float(r["poremi_cs"]) for r in cs_rows])) if cs_rows else None
    out["mean_doremi_cd"] = float(np.mean([float(r["doremi_cd"]) for r in cd_rows])) if cd_rows else None
    out["mean_poremi_cd"] = float(np.mean([float(r["poremi_cd"]) for r in cd_rows])) if cd_rows else None

    by_family = defaultdict(list)
    for r in rows:
        fam = r["dataset"].split("_")[0]
        by_family[fam].append(r)
    out["by_family"] = {}
    for fam, rs in by_family.items():
        jr = [r for r in rs if r["scenario"] == "joint" and r["gotcha_pattern"] != ""]
        out["by_family"][fam] = {
            "n": len(rs),
            "gotcha_rate": float(np.mean([int(r["gotcha_pattern"]) for r in jr])) if jr else None,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=str(_HERE / "results" / "po_remi_multidataset"))
    ap.add_argument("--inject", type=int, default=1000)
    ap.add_argument("--end", type=int, default=2000)
    ap.add_argument("--every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--quick", action="store_true", help="Fewer packs for a smoke pass")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    packs = build_all_packs(seed=args.seed)
    if args.quick:
        packs = packs[:8]
    print(f"[multi] {len(packs)} packs", flush=True)

    rows = []
    for i, pack in enumerate(packs):
        print(f"[{i+1}/{len(packs)}] {pack['name']} ({pack['scenario']})", flush=True)
        # Stable per-dataset seed (gotcha needs the calibrated seed path).
        pack_seed = args.seed if "gotcha" in pack["name"] else (args.seed + 17 * i + 3)
        try:
            row = run_one(pack, inject=args.inject, end=args.end, every=args.every, seed=pack_seed)
            rows.append(row)
            print(
                f"  DoReMi cs/cd={row.get('doremi_cs')}/{row.get('doremi_cd')} | "
                f"PO-ReMi cs/cd={row.get('poremi_cs')}/{row.get('poremi_cd')} | "
                f"gotcha={row.get('gotcha_pattern')}",
                flush=True,
            )
        except Exception as e:  # noqa: BLE001
            print(f"  FAIL: {e}", flush=True)

    if not rows:
        raise SystemExit("no successful runs")

    fields = sorted({k for r in rows for k in r})
    with (out / "per_dataset.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    summary = summarize(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # Markdown table for quick reading / LaTeX sourcing
    lines = [
        "# PO-ReMi multi-dataset mixing benchmark",
        "",
        f"Packs: **{summary['n_datasets']}**",
        f"- PO-ReMi less CS-chase than DoReMi: **{summary['cs_po_less_chase_rate']:.1%}**",
        f"- PO-ReMi more CD-weight than DoReMi: **{summary['cd_po_more_weight_rate']:.1%}**",
        f"- Joint Gotcha pattern (DoReMi→CS, PO-ReMi→CD): **{summary['joint_gotcha_rate']:.1%}**",
        "",
        f"Mean final CS weight: DoReMi {summary['mean_doremi_cs']:.3f} vs PO-ReMi {summary['mean_poremi_cs']:.3f}",
        f"Mean final CD weight: DoReMi {summary['mean_doremi_cd']:.3f} vs PO-ReMi {summary['mean_poremi_cd']:.3f}",
        "",
        "| dataset | scenario | DoReMi w_cs | DoReMi w_cd | PO-ReMi w_cs | PO-ReMi w_cd | gotcha |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['dataset']} | {r['scenario']} | {_fmt(r.get('doremi_cs'))} | {_fmt(r.get('doremi_cd'))} | "
            f"{_fmt(r.get('poremi_cs'))} | {_fmt(r.get('poremi_cd'))} | {_fmt(r.get('gotcha_pattern'))} |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"[done] {out}", flush=True)


def _fmt(x):
    if x in ("", None):
        return "—"
    try:
        return f"{float(x):.3f}"
    except Exception:  # noqa: BLE001
        return str(x)


if __name__ == "__main__":
    main()
