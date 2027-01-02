"""Bar summary for the multi-dataset mixing benchmark."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    d = Path(args.dir)
    rows = list(csv.DictReader((d / "per_dataset.csv").open()))
    summary = json.loads((d / "summary.json").read_text())

    # Figure 1: headline rates
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    labels = ["Less CS-chase\n(vs DoReMi)", "More CD-weight\n(vs DoReMi)", "Joint Gotcha\npattern"]
    vals = [
        summary["cs_po_less_chase_rate"],
        summary["cd_po_more_weight_rate"],
        summary["joint_gotcha_rate"],
    ]
    ax.bar(np.arange(3), vals, color=["#4C72B0", "#55A868", "#C44E52"])
    ax.set_ylim(0, 1.05)
    ax.set_xticks(np.arange(3), labels)
    ax.set_ylabel("rate across datasets")
    ax.set_title(f"PO-ReMi vs DoReMi across {summary['n_datasets']} packs")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.03, f"{v:.0%}", ha="center")
    fig.tight_layout()
    fig.savefig(d / "headline_rates.png", dpi=160, bbox_inches="tight")
    fig.savefig(d / "headline_rates.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: mean final weights
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5), sharey=True)
    axes[0].bar([0, 1], [summary["mean_doremi_cs"], summary["mean_poremi_cs"]], color=["#888", "#222"])
    axes[0].set_xticks([0, 1], ["DoReMi", "PO-ReMi"])
    axes[0].set_title("Mean final weight on CS domain")
    axes[0].set_ylabel("sampling weight")
    axes[1].bar([0, 1], [summary["mean_doremi_cd"], summary["mean_poremi_cd"]], color=["#888", "#222"])
    axes[1].set_xticks([0, 1], ["DoReMi", "PO-ReMi"])
    axes[1].set_title("Mean final weight on CD domain")
    fig.tight_layout()
    fig.savefig(d / "mean_weights.png", dpi=160, bbox_inches="tight")
    fig.savefig(d / "mean_weights.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: joint packs scatter-ish bars
    joint = [r for r in rows if r["scenario"] == "joint" and r.get("gotcha_pattern") != ""]
    if joint:
        fig, ax = plt.subplots(figsize=(max(8, 0.45 * len(joint)), 3.8))
        x = np.arange(len(joint))
        ax.bar(x - 0.2, [float(r["doremi_cs"]) for r in joint], width=0.2, label="DoReMi $w_{cs}$", color="#C44E52")
        ax.bar(x, [float(r["doremi_cd"]) for r in joint], width=0.2, label="DoReMi $w_{cd}$", color="#E8A0A2")
        ax.bar(x + 0.2, [float(r["poremi_cd"]) for r in joint], width=0.2, label="PO-ReMi $w_{cd}$", color="#4C72B0")
        ax.bar(x + 0.4, [float(r["poremi_cs"]) for r in joint], width=0.2, label="PO-ReMi $w_{cs}$", color="#A7C1E0")
        ax.set_xticks(x, [r["dataset"].replace("_joint", "") for r in joint], rotation=55, ha="right")
        ax.set_ylabel("final weight")
        ax.set_title("Joint CS+CD packs: who gets the mass?")
        ax.legend(frameon=False, ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(d / "joint_weights.png", dpi=160, bbox_inches="tight")
        fig.savefig(d / "joint_weights.pdf", bbox_inches="tight")
        plt.close(fig)

    print(f"[plot] wrote figures under {d}")


if __name__ == "__main__":
    main()
