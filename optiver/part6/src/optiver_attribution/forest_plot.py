"""Temporal RF attribution plots in model-output units."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from .report import TEAL, AMBER, MUTED, NAVY, PALE, style, foot


def plot_forest(output):
    root = Path(output)
    figs = root / "figures"
    figs.mkdir(exist_ok=True)

    def panel(title, subtitle):
        f = plt.figure(figsize=(13, 7.5), facecolor="white")
        f.text(
            0.047,
            0.936,
            "OPTIVER     /     RF     /     TIME AND FEATURE ATTRIBUTION",
            fontsize=12,
            color=TEAL,
            weight="bold",
        )
        f.text(0.045, 0.866, title, fontsize=22, color=NAVY, weight="bold")
        f.text(0.047, 0.815, subtitle, fontsize=12, color=MUTED)
        return f

    tables = []
    factors = []
    for name in ["early", "late"]:
        path = root / ("rf_" + name)
        tables.append(pd.read_csv(path / "time_comparison.csv"))
        factors.append(
            pd.read_csv(path / "factor.csv").set_index("feature").tree_bp.rename(name)
        )
    t = pd.concat(tables, ignore_index=True)
    importance = pd.concat(factors, axis=1)
    importance.to_csv(root / "rf_factors.csv")
    t.to_csv(root / "rf_time.csv", index=False)
    perf = json.loads((root / "rf_contrast.json").read_text())
    f = panel(
        "Which 30 seconds matter to the forecast?",
        f"Mean absolute contribution in bp over {perf['n']:,} held-out keys. Each model sees ten consecutive time bins.",
    )
    for j, (name, d) in enumerate(zip(["Earlier window", "Later window"], tables)):
        ax = f.add_axes([0.086 + 0.465 * j, 0.254, 0.391, 0.397])
        style(ax)
        pos = np.arange(10)
        for idx, (col, colname, color) in enumerate(
            [
                ("tree_bp", "Summed TreeSHAP", TEAL),
                ("group_bp", "Whole-bin Shapley", AMBER),
            ]
        ):
            ax.bar(
                pos + (idx - 0.5) * 0.39, d[col], width=0.37, color=color, label=colname
            )
        ax.set_xticks(pos, d.start.astype(int).astype(str), fontsize=9.1)
        ax.set_ylim(0, t[["tree_bp", "group_bp"]].max().max() * 1.1)
        ax.set_title(
            name + f"     /     RMSPE {perf[['ref', 'alt'][j]]:.4f}",
            loc="left",
            pad=13,
            color=NAVY,
            weight="bold",
            fontsize=13,
        )
        ax.grid(axis="y", color=PALE, lw=0.75)
        ax.set_xlabel(
            "Bin start relative to forecast origin (s)",
            fontsize=11,
            color=MUTED,
            labelpad=9,
        )
        if j == 0:
            ax.set_ylabel("Mean absolute contribution (bp)", fontsize=11, color=MUTED)
        else:
            ax.legend(
                ncol=2,
                frameon=False,
                fontsize=9.5,
                loc="lower left",
                bbox_to_anchor=(-0.04, 1.16),
            )
    foot(
        f,
        "Teal sums signed contributions of the 21 inputs per bin before taking absolute values. Orange treats each whole bin as one player.",
        "The two decompositions use different reference distributions. Whole-bin values average over eight fixed training histories.",
    )
    f.savefig(figs / "rf_time.png", dpi=145)
    plt.close(f)
    f = panel(
        "How volatility, liquidity and pressure enter the forecast",
        "Mean absolute TreeSHAP in bp per time-feature cell. Each row has its own color scale. Values are rounded to three decimals.",
    )
    names = [
        "trade_rv",
        "mid_rv",
        "spread",
        "depth",
        "active_share",
        "pressure",
        "signed_pressure",
        "peak_pressure",
        "high_pressure_rate",
    ]
    for j, view in enumerate(["early", "late"]):
        d = pd.read_csv(root / ("rf_" + view) / "cells.csv")
        values = d[names].to_numpy().T
        if not j:
            more = pd.read_csv(root / "rf_late" / "cells.csv")[names].to_numpy().T
            scales = np.maximum(1e-9, np.maximum(values.max(1), more.max(1)))[:, None]
        ratio = values / scales
        ax = f.add_axes([0.172 + 0.403 * j, 0.206, 0.382, 0.471])
        style(ax)
        ax.imshow(ratio, aspect="auto", vmin=0, vmax=1, cmap="BuGn")
        for i, k in np.ndindex(values.shape):
            ax.text(
                k,
                i,
                f"{values[i, k]:.3f}",
                ha="center",
                va="center",
                fontsize=8.15,
                color="white" if ratio[i, k] > 0.62 else NAVY,
            )
        ax.set_yticks(np.arange(len(names)), names if not j else [""] * len(names))
        ax.set_xticks(np.arange(10), d.start.astype(int).astype(str), fontsize=9.2)
        ax.set_title(
            ["Earlier window", "Later window"][j],
            loc="left",
            pad=12,
            color=NAVY,
            weight="bold",
            fontsize=13,
        )
    foot(
        f,
        "The horizontal axis gives the start of each 30-second interval relative to the forecast origin. The darkest cell is the maximum in each row.",
        "A pressure ratio above one means traded size exceeds prior displayed top-level depth. Contributions explain predictions, not price impact.",
    )
    f.savefig(figs / "rf_cells.png", dpi=145)
    plt.close(f)
    return figs
