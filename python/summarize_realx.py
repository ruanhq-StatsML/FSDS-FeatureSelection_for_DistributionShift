"""Aggregate results/realx/* (and optionally results/tdsrec/semisyn) into one table: AUC and AP lift over chance per dataset,
plus paired differences (mean over replicates, 95% t-CI) PermuCATE vs the others, per setting."""

import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
M = ["permucate", "sgshift_spec", "sgshift_misspec", "sgshift_path", "zscore"]


def load():
    frames = []
    for f in sorted(glob.glob(os.path.join(ROOT, "realx", "*", "results.csv"))):
        frames.append(pd.read_csv(f))
    f = os.path.join(ROOT, "tdsrec", "semisyn", "results.csv")
    if os.path.exists(f):
        t = pd.read_csv(f)
        t["dataset"] = "tdsrec"
        t["setting"] = t.setting.str.replace("tds_", "")
        frames.append(t)
    d = pd.concat(frames, ignore_index=True)
    d["lift"] = d.ap / (d.n_drift / d.p)
    return d


def ci(x):
    x = np.asarray(x, float)
    se = x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf(0.975, len(x) - 1) * se
    return x.mean(), x.mean() - h, x.mean() + h


def main():
    d = load()
    out = ["# Real-X semi-synthetic benchmark (injected sparse concept drift), all datasets\n"]
    for st in ["sr1", "sr0.25"]:
        g = d[d.setting == st]
        out.append(f"## shift {st}\n")
        for col, name in (("auc", "AUC"), ("lift", "AUPRC lift over chance (1 = chance)")):
            t = g.pivot_table(index="dataset", columns="method", values=col, aggfunc="mean")[M]
            t.loc["mean"] = t.mean()
            out += [f"**{name}**\n", t.round(3).to_markdown(), ""]
        n = g.groupby("dataset").rep.nunique()
        out.append("replicates: " + ", ".join(f"{k}={v}" for k, v in n.items()) + "\n")
        rows = []
        for col, name in (("auc", "AUC"), ("lift", "AP lift")):
            pv = g.pivot_table(index=["dataset", "rep"], columns="method", values=col)
            for b in ["sgshift_spec", "sgshift_path", "zscore"]:
                m, lo, hi = ci((pv["permucate"] - pv[b]).dropna())
                rows.append(
                    [
                        f"permucate - {b}",
                        name,
                        f"{m:+.3f}",
                        f"[{lo:+.3f}, {hi:+.3f}]",
                        f"{((pv['permucate'] - pv[b]) > 0).sum()}/{len(pv)}",
                    ]
                )
        out += [
            "Paired over all (dataset, replicate) pairs:\n",
            "| comparison | metric | mean diff | 95% CI | wins |",
            "|---|---|---|---|---|",
        ]
        out += ["| " + " | ".join(r) + " |" for r in rows] + [""]
    text = "\n".join(out)
    open(os.path.join(ROOT, "realx_summary.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
