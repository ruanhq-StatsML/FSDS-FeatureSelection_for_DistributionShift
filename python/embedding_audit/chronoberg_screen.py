"""Per-feature stacked screen on ChronoBerg (regression), plus how Y relates to sentence length (mechanism check)."""
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
import embedding_audit as ea
from chronoberg_audit import load
from text_meta import GROUPS

def main():
    rows = []; 
    for model in ["leaf", "mpnet"]:
        df, y, Z, Mq, V, keep = load(model); groups = df.block.to_numpy(); fo = ea.group_folds(groups, 0)
        _, pz = ea.oof_loss(Z, y, fo, "linear", "reg", Z.shape[1])
        base = lambda F: np.concatenate([ (lambda m: (y[te]-m.predict(F[te]))**2)(LinearRegression().fit(F[tr], y[tr])) for tr, te in fo ])
        order = np.concatenate([te for _, te in fo]); L0 = base(pz[:, None]); gi = groups[order]
        for nm in keep:
            L1 = base(np.c_[pz, Mq[nm].to_numpy()]); r = ea.cluster_increment(L0, L1, gi, B=500)
            rows.append(dict(model=model, feature=nm, group={f: g for g, fs in GROUPS.items() for f in fs}[nm], **r, corr_y=np.corrcoef(Mq[nm], y)[0, 1], corr_absy=np.corrcoef(Mq[nm], np.abs(y))[0, 1]))
    d = pd.DataFrame(rows); d["sig"] = d.lo > 0; d.to_csv("results_chrono/screen.csv", index=False)
    out = []
    for m, g in d.groupby("model"):
        out.append(f"**{m}**: 显著 {int(g.sig.sum())}/{len(g)}; top 8 (Δ x1e4 MSE | corr(M,y) | corr(M,|y|)): " + "; ".join(f"{r.feature}({1e4*r.delta:.1f}|{r.corr_y:.2f}|{r.corr_absy:.2f})" for r in g.sort_values("delta", ascending=False).head(8).itertuples()))
    df, y, *_ = load("leaf"); wc = df.text.str.split().str.len()
    bins = pd.qcut(wc, 5); out.append("\n句长分位 -> mean|y|, sd(y):\n" + pd.DataFrame({"abs": np.abs(y), "y": y}).groupby(bins, observed=True).agg(abs_mean=("abs", "mean"), y_sd=("y", "std")).round(3).to_markdown())
    print("\n".join(out)); open("results_chrono/screen.md", "w").write("\n".join(out))


if __name__ == "__main__":
    main()
