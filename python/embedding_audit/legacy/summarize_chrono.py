import pandas as pd
R = "results_chrono/"; out = []
def P(s=""): out.append(str(s)); print(s)
e2 = pd.read_csv(R + "e2.csv")
P("### 绝对 MSE 与 skill (1-MSE/null)")
P(e2.pivot_table(index=["proto", "head", "model"], columns="view", values="skill").round(3).to_markdown()); P()
for proto in ["block", "temporal"]:
    for head in ["linear", "nonlinear"]:
        d = e2[(e2.proto == proto) & (e2["head"] == head) & e2.inc_delta.notna()].copy()
        d["cell"] = d.apply(lambda r: f"{1e4*r.inc_delta:.1f} [{1e4*r.inc_lo:.1f},{1e4*r.inc_hi:.1f}] ({100*r.inc_rel:.2f}%)", axis=1)
        P(f"### Δ(M|Z) x1e4 MSE [cluster-bootstrap 95% CI] (相对%), proto={proto}, head={head}")
        P(d.pivot_table(index="model", columns="view", values="cell", aggfunc="first").to_markdown()); P()
        v = e2[(e2.proto == proto) & (e2["head"] == head) & (e2.view == "Z+vader+spacy")]
        P("spaCy 在 Z+VADER 之上的增量 (Δ(spacy | Z+vader)) x1e4 MSE: " + "; ".join(f"{r.model}: {1e4*r.incV_delta:.1f} [{1e4*r.incV_lo:.1f},{1e4*r.incV_hi:.1f}]" for r in v.itertuples())); P()
e1 = pd.read_csv(R + "e1.csv")
P("### E1: meta-feature 当 Y (block 分组 5 折平均 U), 组中位数")
P(e1.groupby(["model", "group"])[["U_linear", "U_nonlinear"]].median().round(2).to_markdown()); P()
f = e1.groupby(["feature", "group"])[["U_linear", "U_nonlinear"]].median().sort_values("U_linear", ascending=False).round(2); P(f.to_markdown()); P()
e4 = pd.read_csv(R + "e4.csv"); z = e4.pivot_table(index=["model", "rep", "budget"], columns="view", values="risk").reset_index()
P("### 学习曲线: MSE x1e4 (均值) 与 相对 Z 的配对降幅 x1e4 (均值±se)")
P((1e4 * e4.groupby(["model", "view", "budget"]).risk.mean().unstack("budget")).round(0).to_markdown()); P()
for v in ["Z+M_spacy", "Z+vader", "Z+vader+spacy"]:
    t = z.assign(d=1e4 * (z["Z"] - z[v])).groupby(["model", "budget"]).d.agg(["mean", "sem"]); t["c"] = t.apply(lambda r: f"{r['mean']:.1f}±{r['sem']:.1f}", axis=1)
    P(f"**{v}**"); P(t.c.unstack("budget").to_markdown()); P()
open(R + "summary.md", "w").write("\n".join(out))
