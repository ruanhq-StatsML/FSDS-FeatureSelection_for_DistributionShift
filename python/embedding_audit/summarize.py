import glob, numpy as np, pandas as pd
cat = lambda p: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"results/{p}_*.csv"))], ignore_index=True)
out = []
def P(s=""): out.append(s); print(s)
fmt = lambda d: d.round(2).to_markdown()

e2 = cat("e2"); lin = e2[e2["head"] == "linear"]; nl = e2[e2["head"] != "linear"]
for name, d in [("linear head (Z full)", lin), ("nonlinear head (PCA-30(Z) + M)", nl)]:
    P(f"### E2 增量 Δ(M|Z) x1000 logloss [95% CI], {name}")
    t = d[~d.view.isin(["Z", "M_spacy", "M_all"])].copy()
    t["cell"] = t.apply(lambda r: f"{1000*r.inc_delta:.1f} [{1000*r.inc_lo:.1f},{1000*r.inc_hi:.1f}]", axis=1)
    P(t.pivot_table(index=["task", "model"], columns="view", values="cell", aggfunc="first").to_markdown()); P()
    P("相对增益 (%)"); P(fmt(100*d[d.view != "Z"].pivot_table(index=["task", "model"], columns="view", values="inc_rel"))); P()

P("### M 单独的 skill (1 - logloss/null), linear head")
P(fmt(lin[lin.view.isin(["M_spacy", "M_all"])].pivot_table(index=["task", "model"], columns="view", values="skill"))); P()

e1 = cat("e1"); e1 = e1[e1.test_var > 0.05]
P("### E1 可恢复性 U_j(Z) (把 meta-feature 当 Y), 各组中位数 (test_var>0.05 的特征)")
P(fmt(e1.groupby(["task", "group"])[["U_linear", "U_nonlinear"]].median())); P()
P("全部 (任务、模型) 的单特征中位数 U")
f = e1.groupby(["feature", "group"])[["U_linear", "U_nonlinear"]].median().sort_values("U_nonlinear", ascending=False)
P(fmt(f)); P()

sc = cat("screen"); sc = sc[sc.test_var > 0.05] if "test_var" in sc else sc
P("### 单特征 stacked 增量 (给定 Z-only 的 OOF logit), x1000, CI 排除 0 的个数 / 31 与 top-5")
sc["sig"] = sc.lo > 0
for (t, m), d in sc.groupby(["task", "model"]):
    top = d.sort_values("delta", ascending=False).head(5)
    P(f"- {t}/{m}: 显著为正 {int(d.sig.sum())} 个 (其中 spaCy 类 {int(d[d.group!='vader'].sig.sum())}); top: " + ", ".join(f"{r.feature}({1000*r.delta:.1f})" for r in top.itertuples()))
P()
P("Spearman(U_j, 单特征增量 Δ_j) by task/model (U_linear):")
rows = [(t, m, d[["U_linear", "delta"]].corr("spearman").iloc[0, 1]) for (t, m), d in sc.groupby(["task", "model"])]
P(fmt(pd.DataFrame(rows, columns=["task", "model", "rho"]).pivot(index="task", columns="model", values="rho"))); P()

e4 = cat("e4"); mean = e4.groupby(["task", "model", "view", "budget"]).risk.mean().reset_index()
P("### E4 标签等价: Z+M 在预算 b 的 logloss 相当于只用 Z 需要多少标注 (log-linear 插值, 取预算 1000 与 3000)")
rows = []
for (t, m), d in mean.groupby(["task", "model"]):
    z = d[d.view == "Z"].sort_values("budget"); 
    for v in ["Z+M_spacy", "Z+M_all"]:
        w = d[d.view == v].set_index("budget")
        for b in [1000, 3000]:
            r = w.risk[b]; zb = z.budget.to_numpy(float); zr = z.risk.to_numpy()
            lo_, hi_ = zr.min(), zr.max()
            if r < zr.min(): eq = ">%d" % zb.max()
            else:
                # budget where Z reaches r: first crossing
                idx = np.where(zr <= r)[0][0]
                eq = f"{zb[idx]:.0f}" if idx == 0 else f"{np.exp(np.interp(r, [zr[idx], zr[idx-1]], [np.log(zb[idx]), np.log(zb[idx-1])])):.0f}"
            rows.append((t, m, v, b, round(r, 4), round(float(z.set_index('budget').risk[b]), 4), eq))
P(pd.DataFrame(rows, columns=["task", "model", "view", "budget", "risk(Z+M)", "risk(Z)", "Z需要的标注数"]).to_markdown(index=False)); P()

s = pd.read_csv("results/sens_c.csv")
base = e2[(e2["head"] == "linear") & e2.view.isin(["Z+M_spacy", "Z+M_all"])].assign(C=0.01, seed=0)[["task", "model", "C", "seed", "view", "inc_delta", "inc_lo", "inc_hi", "inc_rel"]].rename(columns={"inc_delta": "delta", "inc_lo": "lo", "inc_hi": "hi", "inc_rel": "rel"})
s = pd.concat([s, base]); s["C"] = s.C.astype(float)
P("### 对 C 与 CV 种子的稳健性: Δ x1000 (按 task, view; 3 个 model 的中位数 [min,max])")
g = s[s.seed == 0].groupby(["task", "view", "C"]).delta.agg(["median", "min", "max"]) * 1000
P(g.round(2).to_markdown()); P()
P("其中 CI 下界>0 的组合数 (每个 task 共 3 个 model):")
P(s[s.seed == 0].assign(pos=lambda d: d.lo > 0).groupby(["task", "view", "C"]).pos.sum().unstack("C").to_markdown()); P()
P("CV 种子 1,2 (C=0.01) Δ x1000 中位数:"); P((1000*s[s.C == 0.01].groupby(["task", "view", "seed"]).delta.median()).round(2).unstack("seed").to_markdown())
open("results/summary.md", "w").write("\n".join(out))
