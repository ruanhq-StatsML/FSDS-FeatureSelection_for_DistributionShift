#!/usr/bin/env python3
"""Manuscript figures: tokenShap × PO-risk vs hardness baselines (product monitor)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Clean print palette (no purple-on-white AI default)
C_OURS = "#0B6E4F"
C_SHAP = "#1B4F72"
C_PO = "#2E86AB"
C_BASE = "#6C757D"
C_BAD = "#A23B72"
C_PLANTED = "#0B6E4F"
C_DECOY = "#C45C26"
C_OTHER = "#8D99AE"


METHOD_ORDER = [
    "two_stage_tokenshap_porisk",
    "two_stage_with_subgroup_quota",
    "tokenshap_alone",
    "po_risk_alone",
    "shuffled_po_neg_control",
    "loss_proxy",
    "uncertainty",
    "random",
]

METHOD_LABEL = {
    "two_stage_tokenshap_porisk": "two-stage (tokenShap × PO-risk)",
    "two_stage_with_subgroup_quota": "two-stage + subgroup quota",
    "tokenshap_alone": "tokenShap alone",
    "po_risk_alone": "PO-risk alone",
    "shuffled_po_neg_control": "shuffled-PO control",
    "loss_proxy": "loss / hardness",
    "uncertainty": "uncertainty (audio)",
    "random": "random",
}


def _style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 140,
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
        }
    )


def _method_color(name: str) -> str:
    if name.startswith("two_stage"):
        return C_OURS
    if name == "tokenshap_alone":
        return C_SHAP
    if name == "po_risk_alone":
        return C_PO
    if name in {"loss_proxy", "uncertainty"}:
        return C_BAD
    return C_BASE


def fig_methods(summary: pd.DataFrame, out: Path, metric: str = "mean_true_tau") -> None:
    """Bar chart: mean true τ @ budget B — Shap×PO vs baselines."""
    mean_col = f"{metric}_mean"
    std_col = f"{metric}_std"
    if mean_col not in summary.columns:
        # single-rep fallback from method_comparison.csv schema
        summary = summary.rename(columns={metric: mean_col})
        summary[std_col] = 0.0
    order = [m for m in METHOD_ORDER if m in set(summary["method"])]
    d = summary.set_index("method").loc[order].reset_index()
    y = np.arange(len(d))[::-1]
    colors = [_method_color(m) for m in d["method"]]
    err = d[std_col].fillna(0.0).to_numpy() if std_col in d.columns else np.zeros(len(d))

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.barh(
        y,
        d[mean_col],
        xerr=err,
        color=colors,
        edgecolor="white",
        linewidth=0.6,
        height=0.72,
        capsize=3,
    )
    ax.set_yticks(y)
    ax.set_yticklabels([METHOD_LABEL.get(m, m) for m in d["method"]], fontsize=9)
    ax.set_xlabel(r"mean true audit gain $\tau$ among top-$B$ tickets")
    ax.set_title("Product monitor: tokenShap × PO-risk vs hardness baselines")
    # annotate ours
    for yi, row in zip(y, d.itertuples()):
        if row.method.startswith("two_stage"):
            ax.text(
                float(getattr(row, mean_col)) + 0.01,
                yi,
                f"{float(getattr(row, mean_col)):.2f}",
                va="center",
                fontsize=8,
                color=C_OURS,
                fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(out / "fig_methods_vs_baseline.pdf")
    fig.savefig(out / "fig_methods_vs_baseline.png")
    plt.close(fig)


def fig_atoms(atom_csv: Path, out: Path, planted=("text_atom0", "image_atom1")) -> None:
    """Atom |ϕ| board: planted cross-modal atoms vs audio decoys."""
    s = pd.read_csv(atom_csv, index_col=0).iloc[:, 0].sort_values(ascending=True)
    colors = []
    for name in s.index:
        if name in planted:
            colors.append(C_PLANTED)
        elif str(name).startswith("audio"):
            colors.append(C_DECOY)
        else:
            colors.append(C_OTHER)

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.barh(s.index, s.values, color=colors, edgecolor="white", height=0.75)
    ax.set_xlabel(r"global hierarchical $|\phi|$ (tokenShap)")
    ax.set_title("Alert board: planted text×image vs audio decoys")
    # legend proxies
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(facecolor=C_PLANTED, label="planted (text_atom0 / image_atom1)"),
            Patch(facecolor=C_DECOY, label="audio decoy atoms"),
            Patch(facecolor=C_OTHER, label="other atoms"),
        ],
        fontsize=8,
        frameon=False,
        loc="lower right",
    )
    fig.tight_layout()
    fig.savefig(out / "fig_atom_shap_vs_decoy.pdf")
    fig.savefig(out / "fig_atom_shap_vs_decoy.png")
    plt.close(fig)


def fig_unit_board(board_csv: Path, out: Path, budget: int) -> None:
    """Scatter: diagnosis s vs PO-risk; mark top-B two-stage vs loss chase."""
    d = pd.read_csv(board_csv)
    B = min(int(budget), len(d))
    two_sel = set(np.argsort(-d["two_stage_score"].to_numpy())[:B])
    loss_sel = set(np.argsort(-d["loss_proxy"].to_numpy())[:B])

    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    val = d["valuable"].to_numpy().astype(bool)
    ax.scatter(
        d.loc[~val, "s"],
        d.loc[~val, "po_risk"],
        s=18,
        c="#ADB5BD",
        alpha=0.55,
        label="not valuable",
        zorder=1,
    )
    ax.scatter(
        d.loc[val, "s"],
        d.loc[val, "po_risk"],
        s=28,
        c=C_PLANTED,
        alpha=0.85,
        label="planted high-$\\tau$",
        zorder=2,
    )
    # highlight selections
    for i in two_sel:
        ax.scatter(
            d.iloc[i]["s"],
            d.iloc[i]["po_risk"],
            s=70,
            facecolors="none",
            edgecolors=C_OURS,
            linewidths=1.4,
            zorder=3,
        )
    for i in loss_sel:
        ax.scatter(
            d.iloc[i]["s"],
            d.iloc[i]["po_risk"],
            s=55,
            marker="x",
            c=C_BAD,
            linewidths=1.2,
            zorder=4,
        )
    ax.set_xlabel(r"tokenShap row score $s_i$")
    ax.set_ylabel(r"PO-risk $\hat\tau(X_i)$")
    ax.set_title("Unit board: two-stage tickets (○) vs loss baseline (×)")
    ax.legend(fontsize=8, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(out / "fig_unit_board_shap_vs_baseline.pdf")
    fig.savefig(out / "fig_unit_board_shap_vs_baseline.png")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results",
        default="results/token_shap_po_risk_audit",
        help="directory with method_summary / atom_importance / test_unit_board",
    )
    args = ap.parse_args(argv)
    _style()
    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)

    summary_path = out / "method_summary.csv"
    if not summary_path.exists():
        summary_path = out / "method_comparison.csv"
    summary = pd.read_csv(summary_path)
    fig_methods(summary, out)

    atom_path = out / "atom_importance.csv"
    if atom_path.exists():
        fig_atoms(atom_path, out)

    board_path = out / "test_unit_board.csv"
    meta_path = out / "meta.json"
    budget = 36
    if meta_path.exists():
        budget = int(json.loads(meta_path.read_text()).get("budget", budget))
    if board_path.exists():
        fig_unit_board(board_path, out, budget=budget)

    print(f"wrote figures under {out}")
    for p in sorted(out.glob("fig_*.png")):
        print(" ", p.name)


if __name__ == "__main__":
    main()
