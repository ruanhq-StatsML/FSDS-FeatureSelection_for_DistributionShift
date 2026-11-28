"""Summarise results/hard_setting/{main,easier,harder}: mean +- s.e. over replicates, tests against chance (AUC = 0.5)
and paired differences of our methods (PermuCATE on all p, Screening-Enhanced FSDS) against every other method."""

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "hard_setting")
OURS = [("full_p", "permucate"), ("screen:nl_union", "permucate"), ("screen:dc_union", "permucate")]
NAMES = {
    "main": "main (75 alphas, 38 drifting = 0.25% of p)",
    "easier": "easier (30 alphas, 15 drifting)",
    "harder": "harder (150 alphas, 75 drifting)",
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
                f"{g.sec.mean():.0f}",
            ]
        )
    out += [
        "### All p features (mean (s.e.) over replicates)\n",
        table(
            pd.DataFrame(rows).sort_values(1, ascending=False),
            ["method", "AUC", "t vs 0.5", "precision@|D|", "lift", "recall@2|D|", "sec"],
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
    for st, mo in OURS:
        ko = f"{st}|{mo}"
        if ko not in piv:
            continue
        for k in piv.columns:
            if k == ko or k.endswith("retention_only") or k.split("|")[0] in ("screen:oracle", "screen:random"):
                continue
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
        "### Paired AUC difference, ours minus other (mean, s.e., replicates won)\n",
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
