import numpy as np, pandas as pd
R = "results_modasense/"; out = []
def P(s=""): out.append(str(s)); print(s)
e2 = pd.read_csv(R + "e2.csv")
P("### 绝对表现 (logloss / AUC / acc), 每个 split x head")
P(e2[e2.view.isin(["Z", "Z+M_all", "M_spacy", "M_vader", "M_all"])].pivot_table(index=["split", "head", "model"], columns="view", values="logloss").round(4).to_markdown()); P()
P(e2[e2.view.isin(["Z", "Z+M_all"])].pivot_table(index=["split", "head", "model"], columns="view", values=["auc", "acc"]).round(4).to_markdown()); P()
for sp in ["random", "grouped"]:
    for hd in ["linear", "nonlinear"]:
        d = e2[(e2.split == sp) & (e2["head"] == hd) & e2.inc_delta.notna()].copy()
        d["cell"] = d.apply(lambda r: f"{1000*r.inc_delta:.2f} [{1000*r.inc_lo:.2f},{1000*r.inc_hi:.2f}]", axis=1)
        P(f"### Δ(M|Z) x1000 logloss [cluster-bootstrap 95% CI], split={sp}, head={hd}")
        P(d.pivot_table(index="model", columns="view", values="cell", aggfunc="first").to_markdown()); P()
        P("相对 Z 的 logloss 增益 (%)"); P((100 * d.pivot_table(index="model", columns="view", values="inc_rel")).round(2).to_markdown()); P()
e1 = pd.read_csv(R + "e1.csv")
P("### E1: meta-feature 当 Y, 由 Z 回归 (grouped 5 折平均 U, 各组中位数 / 特征)")
P(e1.groupby("group")[["U_linear", "U_nonlinear"]].median().round(2).to_markdown()); P()
P(e1.groupby(["feature", "group"])[["U_linear", "U_nonlinear"]].median().sort_values("U_nonlinear", ascending=False).round(2).to_markdown()); P()
sc = pd.read_csv(R + "screen.csv"); sc["sig"] = sc.lo > 0
P("### 逐特征 stacked 增量 (grouped), top-6 / 模型")
for m, d in sc.groupby("model"):
    P(f"- {m}: 显著 {int(d.sig.sum())} 个; " + ", ".join(f"{r.feature}({1000*r.delta:.1f})" for r in d.sort_values('delta', ascending=False).head(6).itertuples()))
P()
e4 = pd.read_csv(R + "e4.csv"); m = e4.groupby(["model", "view", "budget"]).risk.agg(["mean", "sem"]).reset_index()
P("### 学习曲线 (held-out logloss, 20 次重复; 均值)")
P(m.pivot_table(index=["model", "view"], columns="budget", values="mean").round(3).to_markdown()); P()
z = e4.pivot_table(index=["model", "rep", "budget"], columns="view", values="risk").reset_index()
P("Z+M_all 相对 Z 在各预算的配对差 x1000 (均值 ± 标准误, 20 次重复)")
for v in ["Z+M_all", "Z+vader", "Z+M_spacy"]:
    t = z.assign(d=1000 * (z["Z"] - z[v])).groupby(["model", "budget"]).d.agg(["mean", "sem"]); t["cell"] = t.apply(lambda r: f"{r['mean']:.1f}±{r['sem']:.1f}", axis=1)
    P(f"**{v}**"); P(t.cell.unstack("budget").to_markdown()); P()
open(R + "summary.md", "w").write("\n".join(out))
