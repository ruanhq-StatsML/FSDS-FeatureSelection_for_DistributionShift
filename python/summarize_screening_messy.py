"""Markdown summary of results/screening_messy/*/screen.csv (+ fsds.csv): centre cell, one-factor-at-a-time axes, FSDS.
Usage: python3 summarize_screening_messy.py ../results/screening_messy"""

import glob, os, sys
import pandas as pd
from screening_messy import AXES, CENTRE

root = sys.argv[1]
cat = lambda name: pd.concat(
    [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(root, "*", name)))], ignore_index=True
)
d = cat("screen.csv").drop_duplicates(["p", "n", "rho", "pd", "ps", "nl", "cs", "sd", "conc", "messy", "rep", "method"])
KEY = list(CENTRE)
MAIN = [
    "random",
    "sis_union",
    "u_ip_union",
    "u_enet",
    "u_abess",
    "u_tppis",
    "u_dcsis_union",
    "u_hsic",
    "csis_union",
    "u_csis_fac_union",
    "csis_pooled",
    "csis_np_union",
    "drift_aware",
    "nl_union",
    "g_block",
    "g_block_noisy",
    "oracle",
]
out = ["# Messy-DGP screening ablation (K = 500; mean over 5 reps; recall = |S & drift| / min(|drift|, K))\n"]
at = lambda x, **kw: x[(x[list(kw)] == pd.Series(kw)).all(axis=1)]
ctr = at(d, **CENTRE)
out.append("## Centre cell (%s)\n" % ", ".join(f"{k}={v}" for k, v in CENTRE.items()))
t = ctr.groupby("method")[["size", "recall", "rec_lin", "rec_nl", "prec", "decoy", "stable", "sec"]].mean().round(3)
out.append(t.sort_values("recall", ascending=False).to_markdown() + "\n")
out.append("decoy chance = 0.10 (10% of features carry covariate shift only); stable chance = 0.02.\n")
for ax, levels in AXES.items():
    rest = {k: v for k, v in CENTRE.items() if k != ax}
    x = at(d, **rest)
    x = x[x.method.isin(MAIN)]
    if x[ax].nunique() < 2:
        continue
    out.append(f"\n## Axis `{ax}` (others at centre): recall\n")
    out.append(
        x.pivot_table(index="method", columns=ax, values="recall")
        .reindex([m for m in MAIN if m in set(x.method)])
        .round(2)
        .to_markdown()
        + "\n"
    )
    if ax in ("cs", "messy"):
        out.append(f"\n`{ax}`: decoy rate of retained set (chance 0.10)\n")
        out.append(
            x.pivot_table(index="method", columns=ax, values="decoy")
            .reindex([m for m in MAIN if m in set(x.method)])
            .round(2)
            .to_markdown()
            + "\n"
        )
tm = d[d.method.isin(MAIN)].groupby(["p", "n", "method"]).sec.mean().unstack(0).round(2)
out.append("\n## Seconds per replicate, by n and p (both batches; contended machine, see README)\n")
out.append(tm.to_markdown() + "\n")
try:
    f = cat("fsds.csv")
    f = f.drop_duplicates(["p", "n", "rho", "pd", "ps", "nl", "cs", "sd", "conc", "messy", "rep", "method"])
    out.append("\n## FSDS stage (AUC over all p; mech = retention-indicator AUC; mean over reps)\n")
    for ax in ("centre", "cs", "pd", "nl"):
        rest = {k: v for k, v in CENTRE.items() if k != ax}
        x = at(f, **rest) if ax != "centre" else at(f, **CENTRE)
        if ax != "centre" and x[ax].nunique() < 2:
            continue
        out.append(f"\n### {ax}\n")
        cols = ax if ax != "centre" else None
        for v in ("fsds_auc", "mech_auc"):
            out.append(
                f"\n{v}\n\n"
                + (
                    x.pivot_table(index="method", columns=cols, values=v).round(3).to_markdown()
                    if cols
                    else x.groupby("method")[v].mean().round(3).to_frame().to_markdown()
                )
                + "\n"
            )
except ValueError:
    pass
open(os.path.join(root, "summary.md"), "w").write("\n".join(out))
