"""Generate every figure and number used in shap_po_regression.tex.

Runs ``ood_shap_wrapper`` on the synthetic DGPs, writes figures (PDF) and
LaTeX fragments (numbers.tex, table_selection.tex, table_controls.tex) next to
this file, so the document never contains hand-typed results.

Usage:  python make_report.py [--reps 5 --control_reps 20]
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))

from fsds_porisk_rf import selection_metrics  # noqa: E402
from OOD_shap_wrapper import compact, ood_shap_wrapper  # noqa: E402
from run_porisk_rf_benchmark import SYNTHETIC  # noqa: E402
from synthetic_DGP import generate_concept_drift_dgp  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY = "#1f77b4", "#ff7f0e", "#9aa0a6"


def split(X, Y, W):
    return np.c_[X[W == 0], Y[W == 0]], np.c_[X[W == 1], Y[W == 1]]


def run(gen, seed, **kw):
    X, Y, W = gen(seed)
    df1, df2 = split(X, Y, W)
    return ood_shap_wrapper(df1, df2, seed=seed, **kw)


def tex_escape(s):
    return s.replace("_", r"\_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--control_reps", type=int, default=20)
    ap.add_argument("--uniform_shift", type=float, default=1.0)
    args = ap.parse_args()
    num = {}

    sel_rows, example = [], {}
    for si, (name, (gen, truth)) in enumerate(SYNTHETIC.items()):
        truth = np.asarray(truth)
        f_tau, f_pi, ok = [], [], 0
        for rep in range(args.reps):
            seed = 10_000 + 100 * si + rep
            r = run(gen, seed)
            p = len(r["feature_names"])
            f_tau.append(selection_metrics(r["shap_vimp"], truth, p)["F1"])
            f_pi.append(selection_metrics(r["shap_pi_vimp"], truth, p)["F1"])
            ok += r["status"] == "ok"
            if rep == 0:
                example[name] = r
            print(f"[sel] {name} rep{rep} status={r['status']} F1_tau={f_tau[-1]:.2f} F1_pi={f_pi[-1]:.2f}", flush=True)
        sel_rows.append((name, np.mean(f_tau), np.mean(f_pi), ok, args.reps, float(np.max([example[name]["additivity_err"]]))))
    with open(os.path.join(HERE, "table_selection.tex"), "w") as f:
        f.write(" \\\\\n".join(f"{tex_escape(name)} & {ft:.2f} & {fp:.2f} & {ok}/{n}" for name, ft, fp, ok, n, _ in sel_rows) + "\n")
    num["maxadd"] = max(r[5] for r in sel_rows)

    controls = {
        "heterogeneous shift": lambda s: generate_concept_drift_dgp(delta_beta=0.5, rho=0.3, seed=s),
        "no shift": lambda s: generate_concept_drift_dgp(delta_beta=0.0, rho=0.3, seed=s),
        "uniform shift": lambda s: _uniform(s, args.uniform_shift),
    }
    ctrl = {}
    for ci, (name, gen) in enumerate(controls.items()):
        recs = []
        for rep in range(args.control_reps):
            r = run(gen, 40_000 + 100 * ci + rep, explain_pi=False)
            recs.append((r["po_r2"], r["mean_shift"], r["mean_shift_se"], r["status"] == "ok"))
            print(f"[ctrl] {name} rep{rep} status={r['status']} R2={r['po_r2']:.3f} mean={r['mean_shift']:.2f}", flush=True)
        ctrl[name] = np.array(recs, float)
    rows = []
    for name, a in ctrl.items():
        z = np.abs(a[:, 1] / a[:, 2])
        rows.append(f"{name} & {a[:, 3].sum():.0f}/{len(a)} & {np.median(a[:, 0]):.3f} & "
                    f"{np.mean(a[:, 1]):.2f} & {(z > 2).sum()}/{len(a)}")
    with open(os.path.join(HERE, "table_controls.tex"), "w") as f:
        f.write(" \\\\\n".join(rows) + "\n")

    # ---- figures -------------------------------------------------------
    ex = example["linear_concept_drift"]
    names = ex["feature_names"]
    truth_lcd = set(np.asarray(SYNTHETIC["linear_concept_drift"][1]).tolist())

    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    order = ex["rank"][:10][::-1]
    ax.barh([names[j] for j in order], ex["shap_vimp"][order],
            color=[ORANGE if j in truth_lcd else GREY for j in order])
    ax.set_xlabel(r"mean $|\mathrm{SHAP}|$ of the OOD score $\hat\tau(x)$")
    ax.set_title("Orange = truly shifted features", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_global.pdf"))
    plt.close(fig)

    plt.figure(figsize=(5.2, 3.6))
    shap.summary_plot(ex["shap_values"], ex["X_explained"], feature_names=names, max_display=8, show=False, plot_size=None)
    plt.xlabel("SHAP value (impact on the OOD score)")
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "fig_beeswarm.pdf"))
    plt.close("all")

    i = int(np.argmax(np.abs(ex["tau_hat"])))
    shap.plots.waterfall(
        shap.Explanation(values=ex["shap_values"][i], base_values=ex["shap_base_value"],
                         data=ex["X_explained"][i], feature_names=names),
        max_display=7, show=False)
    plt.gcf().set_size_inches(5.2, 3.4)
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "fig_waterfall.pdf"))
    plt.close("all")
    num["wfi"] = f"{ex['tau_hat'][i]:.2f}"
    num["wfbase"] = f"{ex['shap_base_value']:.2f}"

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=False)
    for ax, key, title in zip(axes, ["linear_concept_drift", "linear_covariate_shift"],
                              ["concept drift: outcome relation changes", "covariate shift: population changes"]):
        r = example[key]
        k = 10
        x = np.arange(k)
        tr = set(np.asarray(SYNTHETIC[key][1]).tolist())
        a = r["shap_vimp"][:k] / r["shap_vimp"].sum()
        b = r["shap_pi_vimp"][:k] / r["shap_pi_vimp"].sum()
        ax.bar(x - 0.2, a, 0.4, color=BLUE, label=r"$\hat\tau$ (PO regression)")
        ax.bar(x + 0.2, b, 0.4, color=ORANGE, label=r"$\hat\pi$ (batch classifier)")
        ax.set_xticks(x)
        ax.set_xticklabels([("*" if j in tr else "") + r["feature_names"][j] for j in range(k)], rotation=60)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("share of mean |SHAP|")
    axes[0].legend(fontsize=7, frameon=False)
    fig.text(0.5, 0.0, "* = truly shifted feature", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(HERE, "fig_two_scores.pdf"))
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    rng = np.random.default_rng(0)
    for k, (name, a) in enumerate(ctrl.items()):
        jit = rng.uniform(-0.12, 0.12, len(a))
        axes[0].scatter(np.full(len(a), k) + jit, a[:, 0], s=14, c=np.where(a[:, 3] == 1, BLUE, GREY))
        axes[1].errorbar(np.full(len(a), k) + jit, a[:, 1], yerr=2 * a[:, 2], fmt="o", ms=3, lw=0.6, color=ORANGE if k == 2 else GREY)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[1].axhline(0, color="k", lw=0.8)
    for ax in axes:
        ax.set_xticks(range(3))
        ax.set_xticklabels(list(ctrl), rotation=15)
    axes[0].set_ylabel(r"held-out PO $R^2$  (blue: status ok)")
    axes[1].set_ylabel(r"mean\_shift $\pm$ 2 s.e.".replace("\\_", "_"))
    axes[0].set_title("Is there a learnable heterogeneous shift?", fontsize=9)
    axes[1].set_title("Is there an average shift?", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_gate.pdf"))
    plt.close(fig)

    c = compact(ex)
    num["nreps"] = args.reps
    num["ctrlreps"] = args.control_reps
    num["ushift"] = f"{args.uniform_shift:g}"
    num["ntrain"] = ex["n_train"]
    num["ntest"] = ex["n_test"]
    num["exrsq"] = f"{ex['po_r2']:.3f}"
    num["extop"] = ", ".join(c["top_features"][:3]).replace("_", r"\_")
    num["exshare"] = f"{100 * c['top_share'][0]:.0f}"
    with open(os.path.join(HERE, "numbers.tex"), "w") as f:
        for k, v in num.items():
            val = f"{v:.1e}" if isinstance(v, float) else str(v)
            f.write(f"\\newcommand{{\\num{k}}}{{{val}}}\n")
    print("done")


def _uniform(seed, delta):
    X, Y, W = generate_concept_drift_dgp(delta_beta=0.0, rho=0.3, seed=seed)
    return X, Y + delta * W, W


if __name__ == "__main__":
    main()
