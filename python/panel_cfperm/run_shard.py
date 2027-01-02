"""Resumable shard runner for the panel CFPerm grid and localization.

Each grid cell is (grid_step, isolation, tau_scale). Cells are assigned by
linear index modulo nshards, so several machines can split the same frozen panels.
Existing rows in --out are skipped.
"""
import argparse
import os
import sys
import time
from itertools import product

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cfperm_panel_benchmark import GRID, run_cell, run_localization  # noqa: E402


def cell_key(gs, iso, tau, rep):
    return (round(float(gs), 6), round(float(iso), 6), round(float(tau), 6), int(rep))


def load_done(path, cols):
    if not os.path.exists(path):
        return [], set()
    df = pd.read_csv(path)
    done = set()
    for rec in df.to_dict("records"):
        done.add(tuple(rec[c] if c == "rep" else round(float(rec[c]), 6) for c in cols))
    return df.to_dict("records"), done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--mode", choices=["grid", "localize"], default="grid")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--n_perm", type=int, default=20)
    ap.add_argument("--n_estimators", type=int, default=100)
    ap.add_argument("--nuisance_trees", type=int, default=50)
    ap.add_argument("--method", default="cf_feature_importance")
    ap.add_argument("--tau_scales", type=float, nargs="+", default=[1.0, 0.3])
    ap.add_argument("--grid_step", type=float, nargs="*", default=list(GRID))
    ap.add_argument("--isolation", type=float, nargs="*", default=list(GRID))
    ap.add_argument("--delta", type=float, default=1.5)
    ap.add_argument("--phi_loc", type=float, default=0.5)
    ap.add_argument("--iso_loc", type=int, default=20)
    a = ap.parse_args()
    if not (0 <= a.shard < a.nshards):
        raise SystemExit("shard must be in [0, nshards)")

    d = np.load(a.panels)
    panels = d["X"]
    tag = (f"{a.tag}/" if a.tag else "") + str(d["gen"])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    t0 = time.time()

    if a.mode == "grid":
        rows, done = load_done(a.out, ["grid_step", "isolation", "tau_scale", "rep"])
        cells = list(product(a.tau_scales, a.grid_step, a.isolation))
        mine = [c for i, c in enumerate(cells) if i % a.nshards == a.shard]
        print(f"shard {a.shard}/{a.nshards}: {len(mine)} cells x {a.reps} reps; panels {panels.shape}", flush=True)
        for tau, gs, iso in mine:
            for r in range(a.reps):
                key = cell_key(gs, iso, tau, r)
                if key in done:
                    continue
                args = argparse.Namespace(
                    method=a.method, n_perm=a.n_perm, n_estimators=a.n_estimators,
                    nuisance_trees=a.nuisance_trees, tau_scale=tau,
                )
                rec = run_cell(panels[r % len(panels)], gs / 100.0, iso, seed=1000 * r + 7, args=args)
                rows.append(dict(gen=tag, tau_scale=tau, grid_step=gs, isolation=iso, rep=r, **rec))
                done.add(key)
                pd.DataFrame(rows).to_csv(a.out, index=False)
            print(f"[{time.time() - t0:6.0f}s] tau={tau} gs={gs:5.1f} iso={iso:5.1f} rows={len(rows)}", flush=True)
    else:
        rows, done = load_done(a.out, ["tau_scale", "rep"])
        jobs = [(tau, r) for tau in a.tau_scales for r in range(a.reps)]
        mine = [j for i, j in enumerate(jobs) if i % a.nshards == a.shard]
        print(f"localize shard {a.shard}/{a.nshards}: {len(mine)} jobs", flush=True)
        for tau, r in mine:
            key = (round(float(tau), 6), int(r))
            if key in done:
                continue
            args = argparse.Namespace(
                method=a.method, n_perm=a.n_perm, n_estimators=a.n_estimators,
                nuisance_trees=a.nuisance_trees, tau_scale=tau,
            )
            for rec in run_localization(panels[r % len(panels)], a.phi_loc, a.iso_loc, 1000 * r + 7, a.delta, args):
                rows.append(dict(gen=tag, tau_scale=tau, rep=r, delta=a.delta, **rec))
            done.add(key)
            pd.DataFrame(rows).to_csv(a.out, index=False)
            print(f"[{time.time() - t0:6.0f}s] tau={tau} rep={r} rows={len(rows)}", flush=True)

    print(f"done shard {a.shard} in {time.time() - t0:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
