"""Summarise results/hard_setting/{main,easier,harder}: mean +- s.e. over replicates, tests against chance (AUC = 0.5)
and paired differences of our methods (PermuCATE on all p, Screening-Enhanced FSDS) against every other method."""

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "hard_setting")
OURS = [("full_p", "permucate"), ("screen:nl_union", "permucate"), ("screen:dc_union", "permucate")]
NAMES = {
    "main": "clean features, drift strength x1 (75 alphas, 38 drifting = 0.25% of p)",
    "easier": "easier (30 alphas, 15 drifting)",
    "harder": "harder (150 alphas, 75 drifting)",
    "messy_sr0.25": "messy features, drift strength x0.25",
    "messy_sr0.06": "messy features, drift strength x0.06",
}


def ms(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return f"{x.mean():.3f} ({x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan:.3f})"


def t_stat(x, mu=0.5):
    x = np.asarray(x, float)
    return (x.mean() - mu) / (x.std(ddof=1) / np.sqrt(len(x)) + 1e-12) if len(x) > 1 else np.nan


def table(df, cols):
    return (
        "| "
        + " | ".join(cols)
        + " |\n|"
        + "|".join(["---"] * len(cols))
        + "|\n"
        + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.values)
    )


def one(name):
    d = pd.read_csv(os.path.join(ROOT, name, "results_long.csv"))
    d = d[d.stage != "screen_time"]
    R, nd = d.rep.nunique(), int(d.n_drift.iloc[0])
    out = [
        f"## {NAMES[name]}: {R} replicates, |D|={nd}, p={int(d.p.iloc[0])}, chance AUC 0.5, chance precision {nd / int(d.p.iloc[0]):.4f}\n"
    ]
    f = d[d.stage == "full_p"]
    rows = []
    for m, g in f.groupby("method"):
        rows.append(
            [
                m,
                ms(g.AUC),
                f"{t_stat(g.AUC):+.1f}",
                ms(g.precision),
                ms(g.lift),
                ms(g["recall@2k"]),
                ms(g.decoy_in_top) if "decoy_in_top" in g and g.decoy_in_top.notna().any() else "",
                f"{g.sec.mean():.0f}",
            ]
        )
    out += [
        "### All p features (mean (s.e.) over replicates)\n",
        table(
            pd.DataFrame(rows).sort_values(1, ascending=False),
            [
                "method",
                "AUC",
                "t vs 0.5",
                "precision@|D|",
                "lift",
                "recall@2|D|",
                "decoy share of top-|D| (chance .10)",
                "sec",
            ],
        ),
        "",
    ]
    s = d[d.stage.str.startswith("screen:")]
    rows = []
    for (st, m), g in s.groupby(["stage", "method"]):
        rows.append(
            [
                st[7:],
                m,
                ms(g.retained_recall),
                ms(g.stable_recall) if "stable_recall" in g and g.stable_recall.notna().any() else "",
                ms(g.AUC),
                f"{t_stat(g.AUC, g.mech_auc.mean()):+.1f}",
                ms(g.mech_auc),
                ms(g.within_auc),
                ms(g.precision),
            ]
        )
    out += [
        "### After screening to K=500 (aggregate AUC over all p; `t` tests AUC against the retention-only AUC; within = inside the retained set)\n",
        table(
            pd.DataFrame(rows),
            [
                "screen",
                "method",
                "retained D",
                "retained stable alphas",
                "AUC",
                "t vs retention-only",
                "retention-only AUC",
                "within AUC",
                "precision@|D|",
            ],
        ),
        "",
    ]
    piv = d.assign(k=d.stage + "|" + d.method).pivot_table(index="rep", columns="k", values="AUC")
    rows = []
    pairs = []
    for ko in ("full_p|permucate", "screen:nl_union|permucate"):
        if ko not in piv:
            continue
        pre = ko.split("|")[0]
        pairs += [(ko, k) for k in piv.columns if k.startswith(pre + "|") and k != ko]
    if "screen:nl_union|permucate" in piv and "full_p|permucate" in piv:
        pairs.append(("screen:nl_union|permucate", "full_p|permucate"))
    for ko, k in pairs:
        diff = (piv[ko] - piv[k]).dropna()
        rows.append(
            [
                ko.replace("|", " / "),
                k.replace("|", " / "),
                f"{diff.mean():+.3f}",
                f"{diff.std(ddof=1) / np.sqrt(len(diff)):.3f}" if len(diff) > 1 else "",
                f"{(diff > 0).sum()}/{len(diff)}",
            ]
        )
    out += [
        "### Paired AUC difference, PermuCATE minus other method on the same candidate set (mean, s.e., replicates won)\n",
        table(pd.DataFrame(rows), ["ours", "other", "diff", "s.e.", "wins"]),
        "",
    ]
    return "\n".join(out)


if __name__ == "__main__":
    parts = [one(n) for n in NAMES if os.path.exists(os.path.join(ROOT, n, "results_long.csv"))]
    text = (
        "# Hard setting: sparse weak non-linear concept drift, n_exist = n_new = 750, p = 15000, no PCA\n\n"
        + "\n".join(parts)
    )
    open(os.path.join(ROOT, "summary.md"), "w").write(text)
    print(text)
