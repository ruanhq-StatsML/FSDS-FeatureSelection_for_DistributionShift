"""Aggregate cfperm_panel_benchmark.py outputs into markdown tables (+ heatmap png for grids).

usage: python summarize_cfperm_panel.py --grid grid_*.csv --loc loc_*.csv --out summary.md [--png grid.png]
"""
import argparse

import numpy as np
import pandas as pd


def md(df, floatfmt="{:.2f}"):
    df = df.copy()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(lines)


def grid_section(paths, png):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    out = []
    for g, d in df.groupby("gen"):
        out.append(f"### Grid: generator `{g}` ({d.groupby(['grid_step', 'isolation']).ngroups} cells, {d.rep.nunique()} reps)\n")
        out.append(f"overall: power={d.power.mean():.3f}, top-|S| recall={d.top_s_recall.mean():.3f}, AUC(S vs non-S)={d.auc.mean():.3f}, power@p<0.05={d.power_p05.mean():.3f}, FDR={d.fdr.mean():.3f}, "
                   f"any-FP={d.any_fp.mean():.3f}, exact-recovery={d.exact.mean():.3f}\n")
        for metric in ["power", "auc", "fdr"]:
            pv = d.pivot_table(index="grid_step", columns="isolation", values=metric, aggfunc="mean")
            pv.index = [f"phi={v / 100:.1f}" for v in pv.index]
            pv.columns = [f"iso={int(v)}" for v in pv.columns]
            out.append(f"{metric} (rows = noise AR(1) coefficient = GRID_STEP/100, cols = isolation_size)\n")
            out.append(md(pv.reset_index().rename(columns={"index": ""})) + "\n")
        by_iso = d.groupby("isolation")[["power", "top_s_recall", "auc", "power_p05", "fdr", "any_fp"]].mean().reset_index()
        by_gs = d.groupby("grid_step")[["power", "top_s_recall", "auc", "power_p05", "fdr", "any_fp"]].mean().reset_index()
        out.append("marginal over GRID_STEP, by isolation_size\n")
        out.append(md(by_iso) + "\n")
        out.append("marginal over isolation_size, by GRID_STEP\n")
        out.append(md(by_gs) + "\n")
        hi = d[d.grid_step >= 70]
        if len(hi):
            out.append("high dependence only (GRID_STEP >= 70): isolation 0 vs rest\n")
            out.append(md(hi.assign(iso0=hi.isolation == 0).groupby("iso0")[["power", "fdr", "any_fp"]].mean().reset_index()) + "\n")
    if png:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        gens = list(df.gen.unique())
        fig, ax = plt.subplots(len(gens), 2, figsize=(11, 4 * len(gens)), squeeze=False)
        for i, g in enumerate(gens):
            for k, metric in enumerate(["power", "fdr"]):
                pv = df[df.gen == g].pivot_table(index="grid_step", columns="isolation", values=metric)
                im = ax[i, k].imshow(pv.values, origin="lower", vmin=0, vmax=1, cmap="viridis" if metric == "power" else "magma")
                ax[i, k].set_xticks(range(pv.shape[1]), [int(c) for c in pv.columns], fontsize=7)
                ax[i, k].set_yticks(range(pv.shape[0]), [int(c) for c in pv.index], fontsize=7)
                ax[i, k].set_xlabel("isolation_size")
                ax[i, k].set_ylabel("GRID_STEP (noise AR coef x100)")
                ax[i, k].set_title(f"{g}: {metric}")
                fig.colorbar(im, ax=ax[i, k])
        fig.tight_layout()
        fig.savefig(png, dpi=130)
    return "\n".join(out)


def loc_section(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    cols = [c for c in ["n_sel", "recall_S", "precision_S", "loc_ratio_true", "loc_ratio_null", "argmax_in_region"] if c in df]
    out = ["### Localization (posthoc_fsds_subset_localization)\n",
           "loc_ratio = mean |SMD| inside the shifted region (z-cut groups >= 3) / outside, over the selected S features; "
           "`true` cuts on the feature that defines the region, `null` cuts on an unrelated feature (should be ~1). "
           "argmax_in_region = share of selected features whose largest-|SMD| group lies in the true region.\n"]
    if "source" in df:
        keys = ["source", "gen", "selector"]
    else:
        keys = ["gen", "selector"]
    out.append(md(df.groupby(keys)[cols].mean().reset_index()) + "\n")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", nargs="*", default=[])
    ap.add_argument("--loc", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--png")
    a = ap.parse_args()
    parts = []
    if a.grid:
        parts.append(grid_section(a.grid, a.png))
    if a.loc:
        parts.append(loc_section(a.loc))
    open(a.out, "w").write("\n".join(parts))
    print("\n".join(parts))
