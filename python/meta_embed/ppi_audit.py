"""PPI + OOD-score audit wrapper on top of text embeddings and meta-features.

Question: given a history of audited items (text, y) and an unlabelled pool, how much can embeddings / hand-built
meta-features help (a) the PPI proxy g(x) and residual-sd model v(x) and (b) the OOD score that tilts audit sampling?
Everything else (Poisson IPW-PPI, t interval, top-OOD subgroup) is `ood_eval/ood_audit.py`, imported unchanged.

    ta = TextAudit(model="minilm", blocks=("emb", "meta")).fit(hist_df, pool_df)   # cols: text, y (hist); text (pool); optional f (judge score)
    idx = ta.draw(budget=200, lam=0.5)                                            # pool positions to send to humans
    ta.estimate(idx, y_audited)                                                    # {'all': {...}, 'top20_ood': {...}}
    ta.shift_report()                                                              # which meta-features separate pool from history

    python ppi_audit.py data/chronoberg.parquet --reg --t0 8 --model minilm --budgets 100 300     # forward-in-time pool
    python ppi_audit.py data/emotion.parquet --model minilm --budgets 100 300                     # pool = longest 40% of texts
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import meta_embed as me

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent / "ood_eval")]
import ood_audit as oa  # noqa: E402


class TextAudit:
    def __init__(self, model="minilm", blocks=("emb", "meta"), emb_dim=10, reg=False, cache="data", name="audit"):
        self.model, self.blocks, self.k, self.reg, self.cache, self.name = model, tuple(blocks), emb_dim, reg, Path(cache), name

    def _raw(self, texts, tag):
        """Cached meta-features and embeddings for a list of texts (label-free)."""
        self.cache.mkdir(exist_ok=True)
        fm, fz = self.cache / f"{self.name}_{tag}_meta.parquet", self.cache / f"{self.name}_{tag}_{self.model}.npy"
        meta = pd.read_parquet(fm) if fm.exists() else me.text_meta(list(texts)); meta.to_parquet(fm)
        Z = np.load(fz) if fz.exists() else me.embed(texts, self.model); np.save(fz, Z)
        return meta, Z

    def fit(self, hist, pool):
        (mh, Zh), (mp, Zp) = self._raw(hist.text, "hist"), self._raw(pool.text, "pool")
        cols = [c for c in me.SURFACE + me.SYNTAX + me.VADER if pd.concat([mh[c], mp[c]]).std() > 1e-9]
        self.meta_names = cols
        Mq = me.qnorm(pd.concat([mh[cols], mp[cols]]).to_numpy(float))
        pca = PCA(self.k, random_state=0).fit(Zh)
        blk = {"meta": (Mq[:len(mh)], Mq[len(mh):]), "emb": (pca.transform(Zh), pca.transform(Zp))}
        self.Xh = np.column_stack([blk[b][0] for b in self.blocks]) if self.blocks else None
        self.X = np.column_stack([blk[b][1] for b in self.blocks]) if self.blocks else None
        self.blk = blk
        self.yh = hist.y.to_numpy(float)
        if "f" in hist and "f" in pool:
            self.fh, self.f = hist.f.to_numpy(float), pool.f.to_numpy(float)
        else:
            self.fh, self.f = self._judge(Zh, self.yh, Zp)
        return self

    def _judge(self, Zh, yh, Zp):
        """Stand-in for the evaluated model: ridge / logistic on the embedding, cross-fitted on history."""
        m = make_pipeline(StandardScaler(), Ridge(1e3) if self.reg else LogisticRegression(C=.01, max_iter=200))
        if self.reg:
            return cross_val_predict(m, Zh, yh, cv=KFold(5, shuffle=True, random_state=0)), m.fit(Zh, yh).predict(Zp)
        yi = yh.astype(int)
        return cross_val_predict(m, Zh, yi, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1], m.fit(Zh, yi).predict_proba(Zp)[:, 1]

    def plan(self, budget, lam=0.5, alpha=0.5, seed=0):
        Xh, X = (self.Xh, self.X) if self.blocks else (self.fh[:, None], self.f[:, None])
        self.P = oa.plan(Xh, self.fh, self.yh, X, self.f, budget, lam, alpha, seed)
        return self.P

    def draw(self, budget, lam=0.5, alpha=0.5, seed=0):
        return np.where(oa.draw(self.plan(budget, lam, alpha, seed), seed))[0]

    def estimate(self, idx, y_audited, top=0.2, ci="t"):
        a = np.zeros(len(self.P), bool); a[idx] = True; y = np.zeros(len(self.P)); y[idx] = np.asarray(y_audited, float)
        return oa.estimate(self.P, a, y, top=top, ci=ci)

    def shift_report(self, top=8):
        """Domain classifier history-vs-pool on meta-features: cross-fitted AUC and RF importances (which features carry the shift)."""
        Xm = np.vstack(self.blk["meta"]); d = np.r_[np.zeros(len(self.blk["meta"][0])), np.ones(len(self.blk["meta"][1]))]
        p, imp = np.zeros(len(d)), np.zeros(Xm.shape[1])
        for tr, te in StratifiedKFold(3, shuffle=True, random_state=0).split(Xm, d):
            rf = RandomForestClassifier(100, max_depth=6, min_samples_leaf=10, class_weight="balanced", n_jobs=2, random_state=0).fit(Xm[tr], d[tr])
            p[te] = rf.predict_proba(Xm[te])[:, 1]; imp += rf.feature_importances_ / 3
        return roc_auc_score(d, p), pd.Series(imp, self.meta_names).sort_values(ascending=False).head(top)


DESIGNS = {"PPI[f]": (), "PPI[f+emb]": ("emb",), "PPI[f+meta]": ("meta",), "PPI[f+emb+meta]": ("emb", "meta")}


def compare(hist, pool, y, model="minilm", reg=False, budgets=(100, 300), lams=(0.0, 0.5), reps=300, cache="data", name="audit"):
    """Repeated Poisson audit draws on a fixed pool with known y: coverage / width / RMSE of IPW-PPI by feature set and OOD tilt `lam`.
    SRS = uniform audits with a constant proxy. The top-OOD subgroup is fixed across designs (OOD rank of the f+emb+meta design)."""
    ref = TextAudit(model, ("emb", "meta"), reg=reg, cache=cache, name=name).fit(hist, pool)
    ref_rank = ref.plan(max(budgets), 0.0).ood_rank.to_numpy(); top = ref_rank >= .8
    truth = {"all": y.mean(), "top20_ood": y[top].mean()}
    rows = []
    for B in budgets:
        srs = ref.plan(B, 0.0).assign(proxy=hist.y.mean(), pi=B / len(y), ood_rank=ref_rank)
        base = _run(srs, y, truth, reps, ref); base_w = {k: v["width"] for k, v in base.items()}
        rows += [dict(budget=B, design="SRS", lam=0.0, metric=k, **v, rel_width=1.0) for k, v in base.items()]
        for dn, blocks in DESIGNS.items():
            ta = TextAudit(model, blocks, reg=reg, cache=cache, name=name).fit(hist, pool)
            for lam in lams:
                P = ta.plan(B, lam).assign(ood_rank=ref_rank)
                res = _run(P, y, truth, reps, ref)
                rows += [dict(budget=B, design=dn, lam=lam, metric=k, **v, rel_width=v["width"] / base_w[k]) for k, v in res.items()]
    return pd.DataFrame(rows)


def _run(P, y, truth, reps, ta):
    ta.P = P; out = {k: dict(hit=[], width=[], err=[]) for k in truth}
    for s in range(reps):
        idx = np.where(oa.draw(P, s))[0]
        if len(idx) < 3:
            continue
        e = ta.estimate(idx, y[idx])
        for k in truth:
            out[k]["hit"].append(e[k]["lo"] <= truth[k] <= e[k]["hi"]); out[k]["width"].append(e[k]["hi"] - e[k]["lo"]); out[k]["err"].append((e[k]["estimate"] - truth[k]) ** 2)
    return {k: dict(coverage=np.mean(v["hit"]), width=np.mean(v["width"]), rmse=np.sqrt(np.mean(v["err"]))) for k, v in out.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data"); ap.add_argument("--model", default="minilm", choices=list(me.MODELS)); ap.add_argument("--reg", action="store_true")
    ap.add_argument("--t0", type=float, help="history = time < t0, pool = time >= t0 (else: pool = longest 40%% of texts)")
    ap.add_argument("--budgets", type=int, nargs="+", default=[100, 300]); ap.add_argument("--lams", type=float, nargs="+", default=[0.0, 0.5])
    ap.add_argument("--reps", type=int, default=300); ap.add_argument("--out")
    a = ap.parse_args(); p = Path(a.data); df = pd.read_parquet(p)
    if a.t0 is not None:
        hm = (df.time < a.t0).to_numpy()
    else:
        L = df.text.str.split().str.len(); hm = (L <= L.quantile(.6)).to_numpy()
    hist, pool = df[hm].reset_index(drop=True), df[~hm].reset_index(drop=True)
    y = pool.y.to_numpy(float)
    out = compare(hist, pool, y, a.model, a.reg, a.budgets, a.lams, a.reps, p.parent, p.stem)
    ta = TextAudit(a.model, ("emb", "meta"), reg=a.reg, cache=p.parent, name=p.stem).fit(hist, pool)
    auc, imp = ta.shift_report()
    print(f"history n={len(hist)}, pool n={len(pool)}; domain AUC (meta-features) = {auc:.3f}; top shift features:\n{imp.round(3).to_string()}")
    pd.set_option("display.width", 200)
    print(out[out.metric == "all"].drop(columns="metric").round(4).to_string(index=False))
    print("top-20% OOD subgroup"); print(out[out.metric == "top20_ood"].drop(columns="metric").round(4).to_string(index=False))
    if a.out:
        out.to_csv(a.out, index=False)
