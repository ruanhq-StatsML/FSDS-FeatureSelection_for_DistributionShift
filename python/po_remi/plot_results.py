"""Highlight figures for the Gotcha script: weight trajectory + forgetting curve."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DOMAINS = ("web", "code", "math")
COLORS = {"web": "#C44E52", "code": "#4C72B0", "math": "#55A868"}
METHOD_STYLE = {"doremi": "-", "po_remi": "--"}
METHOD_LABEL = {"doremi": "DoReMi (loss)", "po_remi": "PO-ReMi (PO-shift)"}


def _read(path: Path):
    with path.open() as f:
        return list(csv.DictReader(f))


def plot_weights(rows, out: Path, inject: int):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    for ax, method in zip(axes, ("doremi", "po_remi")):
        sub = [r for r in rows if r["method"] == method]
        steps = [int(r["step"]) for r in sub]
        for d in DOMAINS:
            ax.plot(steps, [float(r[f"w_{d}"]) for r in sub], color=COLORS[d], lw=2.2, label=d)
        ax.axvline(inject, color="0.4", ls=":", lw=1.2)
        ax.set_title(METHOD_LABEL[method])
        ax.set_xlabel("training step")
        ax.set_xlim(min(steps), max(steps))
        ymax = max(float(r[f"w_{d}"]) for r in sub for d in DOMAINS)
        ax.set_ylim(0, min(1.0, ymax * 1.08 + 0.02))
    axes[0].set_ylabel("domain sampling weight")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Weight trajectory under Web covariate shift + Code concept drift", y=1.02)
    fig.tight_layout()
    fig.savefig(out / "weight_trajectory.png", dpi=160, bbox_inches="tight")
    fig.savefig(out / "weight_trajectory.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_signals(rows, out: Path, inject: int):
    """Loss vs PO-shift after inject — the statistical gotcha."""
    post = [r for r in rows if r["method"] == "po_remi" and int(r["step"]) >= inject]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    x = np.arange(len(DOMAINS))
    loss = [float(np.mean([float(r[f"loss_{d}"]) for r in post])) for d in DOMAINS]
    po = [float(np.nanmean([float(r[f"po_shift_{d}"]) for r in post])) for d in DOMAINS]
    axes[0].bar(x, loss, color=[COLORS[d] for d in DOMAINS])
    axes[0].set_xticks(x, DOMAINS)
    axes[0].set_ylabel("mean next-token loss")
    axes[0].set_title("What DoReMi sees (marginal loss)")
    axes[1].bar(x, po, color=[COLORS[d] for d in DOMAINS])
    axes[1].set_xticks(x, DOMAINS)
    axes[1].set_ylabel(r"PO-shift $E[\psi^2]$")
    axes[1].set_title("What PO-ReMi sees (conditional shift)")
    fig.suptitle("Same post-inject batches; orthogonal signals", y=1.02)
    fig.tight_layout()
    fig.savefig(out / "signal_contrast.png", dpi=160, bbox_inches="tight")
    fig.savefig(out / "signal_contrast.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_forgetting(rows, out: Path, inject: int):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharex=True)
    for metric, ax, ylabel in (
        ("humaneval", axes[0], "HumanEval (proxy)"),
        ("mmlu", axes[1], "MMLU (proxy)"),
    ):
        for method in ("doremi", "po_remi"):
            sub = [r for r in rows if r["method"] == method]
            ax.plot(
                [int(r["step"]) for r in sub],
                [float(r[metric]) for r in sub],
                METHOD_STYLE[method],
                color="#222222" if method == "po_remi" else "#888888",
                lw=2.4,
                label=METHOD_LABEL[method],
            )
        ax.axvline(inject, color="0.4", ls=":", lw=1.2)
        ax.set_xlabel("training step")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel.split()[0] + " forgetting curve")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "forgetting_curve.png", dpi=160, bbox_inches="tight")
    fig.savefig(out / "forgetting_curve.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=str, required=True)
    ap.add_argument("--inject-step", type=int, default=1000)
    args = ap.parse_args()
    d = Path(args.dir)
    traj = _read(d / "trajectory.csv")
    forget = _read(d / "forgetting.csv")
    plot_weights(traj, d, args.inject_step)
    plot_signals(traj, d, args.inject_step)
    plot_forgetting(forget, d, args.inject_step)
    print(f"[plot] wrote figures under {d}")


if __name__ == "__main__":
    main()
