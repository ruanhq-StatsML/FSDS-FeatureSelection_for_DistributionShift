"""Figures and the headline table for report/report.tex, read from the three results folders."""
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "report/"
COL = {"spaCy": "#d95f02", "VADER": "#1b9e77", "VADER+spaCy": "#7570b3", "Z": "#666666"}


def headline():
    rows = []
    def add(ds, model, e, base, views):
        for lab, v in views.items():
            r = e[e.view == v].iloc[0]
            b = r.inc_delta / r.inc_rel
            rows.append(dict(dataset=ds, model=model, block=lab, rel=100 * r.inc_rel, lo=100 * r.inc_lo / b, hi=100 * r.inc_hi / b))
    for f in sorted(glob.glob("results/e2_*.csv")):
        e = pd.read_csv(f); e = e[e["head"] == "linear"]; add(e.task.iloc[0], e.model.iloc[0], e, None, {"spaCy": "Z+M_spacy", "VADER": "Z+vader"})
    e = pd.read_csv("results_modasense/e2.csv"); e = e[(e.split == "grouped") & (e["head"] == "linear")]
    for m, g in e.groupby("model"):
        add("modasense", m, g, None, {"spaCy": "Z+M_spacy", "VADER": "Z+vader"})
    e = pd.read_csv("results_chrono/e2.csv"); e = e[(e.proto == "block") & (e["head"] == "linear")]
    for m, g in e.groupby("model"):
        g = g.rename(columns={"mse": "x"}); add("chronoberg", m, g, None, {"spaCy": "Z+M_spacy", "VADER": "Z+vader", "VADER+spaCy": "Z+vader+spacy"})
    return pd.DataFrame(rows)


def forest(h):
    order = ["cola", "rotten_tomatoes", "emotion", "modasense", "chronoberg"]
    h = h.assign(d=h.dataset.map({k: i for i, k in enumerate(order)})).sort_values(["d", "model", "block"])
    keys = h[["dataset", "model"]].drop_duplicates().reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    for i, k in keys.iterrows():
        sub = h[(h.dataset == k.dataset) & (h.model == k.model)]
        for j, r in enumerate(sub.itertuples()):
            y = len(keys) - i + (j - (len(sub) - 1) / 2) * 0.22
            ax.errorbar(r.rel, y, xerr=[[r.rel - r.lo], [r.hi - r.rel]], fmt="o", ms=4, color=COL[r.block], capsize=2, label=r.block)
    ax.axvline(0, color="k", lw=.6)
    ax.set_yticks(len(keys) - np.arange(len(keys))); ax.set_yticklabels([f"{a} / {b}" for a, b in zip(keys.dataset, keys.model)], fontsize=8)
    hd, lb = ax.get_legend_handles_labels(); u = dict(zip(lb, hd)); ax.legend(u.values(), u.keys(), loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3, fontsize=8, frameon=False)
    ax.set_xlabel("held-out loss reduction relative to embedding alone (%), linear head, 95% CI"); ax.set_xscale("symlog", linthresh=1); ax.set_xlim(-1.5, 30); ax.grid(alpha=.3, axis="x")
    fig.tight_layout(); fig.savefig(OUT + "figures/headline.pdf"); plt.close(fig)


def curves():
    e = pd.read_csv("results_chrono/e4.csv"); m = e.groupby(["model", "view", "budget"]).risk.mean().reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 3), sharey=False)
    for ax, mod in zip(axs, ["leaf", "mpnet"]):
        for v, lab, c in [("Z", "Z", COL["Z"]), ("Z+M_spacy", "Z+spaCy", COL["spaCy"]), ("Z+vader", "Z+VADER", COL["VADER"]), ("Z+vader+spacy", "Z+VADER+spaCy", COL["VADER+spaCy"])]:
            d = m[(m.model == mod) & (m.view == v)]; ax.plot(d.budget, d.risk, "o-", color=c, label=lab, ms=3)
        ax.set_xscale("log"); ax.set_title(mod, fontsize=9); ax.set_xlabel("labelled sentences"); ax.grid(alpha=.3)
    axs[0].set_ylabel("held-out MSE"); axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT + "figures/curves.pdf"); plt.close(fig)


def features():
    d = pd.read_csv("results_chrono/screen.csv"); fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.4), sharex=True)
    for ax, mod in zip(axs, ["leaf", "mpnet"]):
        g = d[d.model == mod].sort_values("delta", ascending=False).head(10).iloc[::-1]
        ax.barh(g.feature, 1e4 * g.delta, xerr=[1e4 * (g.delta - g.lo), 1e4 * (g.hi - g.delta)], color=[COL["VADER"] if x == "vader" else COL["spaCy"] for x in g.group], capsize=2)
        ax.set_title(mod, fontsize=9); ax.tick_params(labelsize=7); ax.set_xlabel("MSE reduction given Z ($\\times10^{-4}$)", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT + "figures/features.pdf"); plt.close(fig)


def table(h):
    t = h.assign(c=h.apply(lambda r: f"{r.rel:.1f} [{r.lo:.1f}, {r.hi:.1f}]", axis=1)).pivot_table(index=["dataset", "model"], columns="block", values="c", aggfunc="first")
    cols = [c for c in ["spaCy", "VADER", "VADER+spaCy"] if c in t]
    lines = ["\\begin{tabular}{llccc}", "\\toprule", "dataset & embedding & +spaCy & +VADER & +VADER+spaCy \\\\", "\\midrule"]
    for (ds, m), r in t.iterrows():
        lines.append(f"{ds.replace('_', ' ')} & {m.replace('_', ' ')} & " + " & ".join(str(r.get(c, "--")) if isinstance(r.get(c, "--"), str) else "--" for c in ["spaCy", "VADER", "VADER+spaCy"]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(OUT + "headline_table.tex", "w").write("\n".join(lines))


if __name__ == "__main__":
    h = headline(); h.to_csv("results/headline.csv", index=False); forest(h); curves(); features(); table(h); print(h.round(2).to_string())
