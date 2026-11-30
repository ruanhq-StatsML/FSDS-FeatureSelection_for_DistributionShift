"""Do hand-built text meta-features (spaCy + VADER) add to a frozen sentence embedding?

    python meta_embed.py data/chrono.parquet --reg --model leaf mpnet
    python meta_embed.py data/emotion.parquet --model minilm

Input parquet: `text`, `y` (0/1, or float with --reg); optional `group` (rows sharing a group are held out and
bootstrapped together) and `time` (with --t0: train on time < t0, test on time >= t0, single fit).
Output: for every embedding x head x view, held-out loss, Delta = loss(Z) - loss(view) (positive = view helps),
95% cluster-bootstrap CI and relative gain. `Z+spacy_shuffled` is the null control.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODELS = {"minilm": "sentence-transformers/all-MiniLM-L6-v2", "bge_small": "BAAI/bge-small-en-v1.5",
          "mpnet": "sentence-transformers/all-mpnet-base-v2", "leaf": "MongoDB/mdbr-leaf-ir"}
SURFACE = ["char_len", "word_count", "space_ratio", "digit_ratio", "upper_ratio", "token_count", "sent_count", "avg_token_len", "avg_sent_len",
           "type_token_ratio", "hapax_ratio", "punct_ratio", "exclam_ratio", "question_ratio"]
SYNTAX = ["noun_ratio", "verb_ratio", "entity_density", "avg_dep_depth", "max_dep_depth", "avg_dep_distance", "neg_ratio", "clause_ratio",
          "hedge_ratio", "contrast_ratio", "modal_ratio"]
VADER = ["vader_neg", "vader_neu", "vader_pos", "vader_compound", "polar_gap", "sentiment_std"]


def text_meta(texts, n_process=3):
    import spacy
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    nlp, vader = spacy.load("en_core_web_sm", disable=["lemmatizer"]), SentimentIntensityAnalyzer()
    neg = {"no", "not", "n't", "never", "neither", "nor", "nobody", "nothing", "nowhere", "none"}
    clause = {"advcl", "ccomp", "xcomp", "relcl", "acl", "csubj", "csubjpass"}
    hedge = {"perhaps", "maybe", "possibly", "probably", "apparently", "seem", "somewhat"}
    contrast = {"but", "however", "although", "though", "nevertheless", "whereas", "yet"}
    rows = []
    for doc in nlp.pipe(texts, batch_size=128, n_process=n_process):
        s, nc = doc.text, max(len(doc.text), 1)
        toks = [t for t in doc if not t.is_space]; words = [t for t in toks if not t.is_punct]; sents = list(doc.sents)
        nt, ns = max(len(toks), 1), max(len(sents), 1)
        freq = Counter(t.lower_ for t in words if t.is_alpha)
        depth = [sum(1 for _ in t.ancestors) for t in words]; dist = [abs(t.i - t.head.i) for t in words if t.head != t]
        v = vader.polarity_scores(s); sc = [vader.polarity_scores(x.text)["compound"] for x in sents]
        rows.append({
            "char_len": len(s), "word_count": len(s.split()), "space_ratio": s.count(" ") / nc, "digit_ratio": sum(c.isdigit() for c in s) / nc,
            "upper_ratio": sum(c.isupper() for c in s) / nc, "token_count": len(toks), "sent_count": len(sents),
            "avg_token_len": sum(len(t.text) for t in toks) / nt, "avg_sent_len": len(toks) / ns,
            "type_token_ratio": len(freq) / max(sum(freq.values()), 1), "hapax_ratio": sum(c == 1 for c in freq.values()) / max(len(freq), 1),
            "punct_ratio": sum(t.is_punct for t in toks) / nt, "exclam_ratio": sum(t.text == "!" for t in toks) / nt,
            "question_ratio": sum(t.text == "?" for t in toks) / nt,
            "noun_ratio": sum(t.pos_ == "NOUN" for t in toks) / nt, "verb_ratio": sum(t.pos_ == "VERB" for t in toks) / nt,
            "entity_density": len(doc.ents) / nt, "avg_dep_depth": np.mean(depth) if depth else 0.0, "max_dep_depth": max(depth, default=0),
            "avg_dep_distance": np.mean(dist) if dist else 0.0,
            "neg_ratio": sum(t.dep_ == "neg" or t.lower_ in neg for t in toks) / nt, "clause_ratio": sum(t.dep_ in clause for t in toks) / nt,
            "hedge_ratio": sum(t.lower_ in hedge for t in toks) / nt, "contrast_ratio": sum(t.lower_ in contrast for t in toks) / nt,
            "modal_ratio": sum(t.tag_ == "MD" for t in toks) / nt,
            "vader_neg": v["neg"], "vader_neu": v["neu"], "vader_pos": v["pos"], "vader_compound": v["compound"], "polar_gap": v["pos"] - v["neg"],
            "sentiment_std": np.std(sc) if sc else 0.0})
    return pd.DataFrame(rows, dtype=float)


def embed(texts, alias):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODELS[alias], device="cpu").encode(list(texts), batch_size=64, show_progress_bar=False, normalize_embeddings=True)


def qnorm(M):
    """Column-wise rank -> normal score (label-free), so skewed ratio/count features suit linear heads."""
    return np.column_stack([norm.ppf((rankdata(c) - .5) / len(c)) for c in np.asarray(M, float).T])


def views(Z, M):
    """M: dict block -> qnormed array. Z+spacy = surface + syntax."""
    sp, vd = np.c_[M["surface"], M["syntax"]], M["vader"]
    shuffled = sp[np.random.default_rng(0).permutation(len(Z))]
    return {"Z": Z, "Z+spacy": np.c_[Z, sp], "Z+vader": np.c_[Z, vd], "Z+vader+spacy": np.c_[Z, vd, sp], "Z+spacy_shuffled": np.c_[Z, shuffled]}


class Registry(BaseEstimator):
    """sklearn shim over ModelRegistry (../model_registry_class.py) adapters: rf / xgb / mlp, hyper-parameters as in benchmark_config.py."""
    def __init__(self, name="rf_regressor"):
        self.name = name

    def fit(self, X, y):
        here = Path(__file__).resolve().parent
        sys.path[:0] = [str(here), str(here.parent)]
        from model_registry_class import ModelRegistry
        reg = ModelRegistry(ntree=150, ridge_alpha=.25, nthread=4, maxit=200, max_depth=5, gamma=.25, eta=.15,
                            mlp_hidden_size=4, mlp_decay=1e-5, mlp_max_iter=500, positive_class=1)
        self.ad_ = reg.adapters()[self.name]; self.fit_ = self.ad_.fit(X, y, 0)
        return self

    def predict(self, X):
        return self.ad_.predict(self.fit_, X)

    def predict_proba(self, X):
        p = self.ad_.predict(self.fit_, X)
        return np.c_[1 - p, p]


def head(kind, reg, dz):
    """linear: standardized ridge / logistic(C=.01); nonlinear: PCA-30 of the embedding block + meta passthrough -> boosted trees (the build_X setup);
    rf / xgb / mlp: same PCA-30 + meta input, model from ModelRegistry; rf_full / xgb_full / mlp_full: no PCA, the full embedding + meta."""
    if kind == "linear":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 11)) if reg else LogisticRegression(C=.01, max_iter=200, tol=1e-3))
    pca = ColumnTransformer([("z", PCA(30, random_state=0), slice(0, dz)), ("m", "passthrough", slice(dz, None))])
    if kind in ("rf", "xgb", "mlp"):
        return make_pipeline(pca, Registry(f"{kind}_{'regressor' if reg else 'classifier'}"))
    if kind.endswith("_full"):
        return Registry(f"{kind[:-5]}_{'regressor' if reg else 'classifier'}")
    gb = HistGradientBoostingRegressor(max_iter=100, learning_rate=.06, max_depth=3, random_state=0) if reg else \
        HistGradientBoostingClassifier(max_iter=150, learning_rate=.06, max_depth=3, random_state=0)
    return make_pipeline(pca, gb)


def fit_loss(X, y, tr, te, kind, reg, dz):
    m = head(kind, reg, dz).fit(X[tr], y[tr])
    if reg:
        return (y[te] - m.predict(X[te])) ** 2
    p = np.clip(m.predict_proba(X[te])[:, 1], 1e-6, 1 - 1e-6)
    return -(y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p))


def folds(y, g, seed, k=5):
    if g is None and not (y.dtype.kind == "f" and len(np.unique(y)) > 2):
        return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(y, y))
    g = np.arange(len(y)) if g is None else np.asarray(g)
    u = np.unique(g); lab = dict(zip(u, np.random.default_rng(seed).permutation(len(u)))); gi = np.array([lab[x] for x in g])
    return list(GroupKFold(k).split(gi, gi, gi))


def cv_loss(X, y, g, kind, reg, dz, reps):
    """Per-row out-of-fold loss, averaged over `reps` re-shuffled K-fold splits (groups held out together)."""
    L = np.zeros(len(y))
    for r in range(reps):
        for tr, te in folds(y, g, r):
            L[te] += fit_loss(X, y, tr, te, kind, reg, dz) / reps
    return L


def increment(base, new, g, B=2000, seed=0):
    d = np.asarray(base) - np.asarray(new); u, inv = np.unique(g, return_inverse=True)
    s, c = np.bincount(inv, d), np.bincount(inv).astype(float); rng = np.random.default_rng(seed)
    bs = [s[i].sum() / c[i].sum() for i in (rng.integers(0, len(u), len(u)) for _ in range(B))]
    return dict(delta=d.mean(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), rel=d.mean() / np.mean(base))


def recover(df, alias, kinds=("linear", "rf_full", "xgb_full", "mlp_full"), reps=1, cache="data", name="data"):
    """Meta-features as the response: out-of-fold MSE of M_j ~ Z (full embedding, no PCA), M_j rank-normalized to unit variance.
    mse_base is the out-of-fold train-mean predictor; d_* = mse_base - mse_kind with a cluster-bootstrap CI (positive = Z predicts M_j)."""
    g = df["group"].to_numpy() if "group" in df else np.arange(len(df)); y = df.y.to_numpy()
    meta = pd.read_parquet(Path(cache) / f"{name}_meta.parquet"); names = [c for c in SURFACE + SYNTAX + VADER if meta[c].std() > 1e-9]
    M = qnorm(meta[names]); f = Path(cache) / f"{name}_{alias}.npy"
    Z = np.load(f) if f.exists() else embed(df.text, alias); np.save(f, Z)
    L = {k: np.zeros(M.shape) for k in ("base",) + tuple(kinds)}
    for r in range(reps):
        for tr, te in folds(y, g, r):
            mu = M[tr].mean(0); L["base"][te] += (M[te] - mu) ** 2 / reps
            sc = StandardScaler().fit(Z[tr])
            for k in kinds:
                if k == "linear":
                    P = RidgeCV(alphas=np.logspace(0, 4, 9), alpha_per_target=True).fit(sc.transform(Z[tr]), M[tr] - mu).predict(sc.transform(Z[te])) + mu
                else:
                    P = np.column_stack([Registry(k[:-5] + "_regressor").fit(Z[tr], M[tr, j]).predict(Z[te]) for j in range(M.shape[1])])
                L[k][te] += (M[te] - P) ** 2 / reps
    rows = [dict(feature=n, mse_base=L["base"][:, j].mean(), **{f"mse_{k}": L[k][:, j].mean() for k in kinds},
                 **{f"d_{k}_{s}": v for k in kinds for s, v in increment(L["base"][:, j], L[k][:, j], g, B=500).items() if s != "rel"}) for j, n in enumerate(names)]
    return pd.DataFrame(rows).assign(feature=names)


def audit(df, models, heads=("linear", "nonlinear"), reg=False, reps=6, t0=None, cache="data", name="data"):
    """df: text, y, optional group / time. Returns one row per model x head x view."""
    y = df.y.to_numpy(float if reg else int); g = df["group"].to_numpy() if "group" in df else None
    cols = Path(cache) / f"{name}_meta.parquet"
    meta = pd.read_parquet(cols) if cols.exists() else text_meta(df.text.tolist())
    meta.to_parquet(cols)
    keep = lambda names: [c for c in names if meta[c].std() > 1e-9]
    M = {k: qnorm(meta[keep(v)]) for k, v in dict(surface=SURFACE, syntax=SYNTAX, vader=VADER).items()}
    rows = []
    for alias in models:
        f = Path(cache) / f"{name}_{alias}.npy"
        Z = np.load(f) if f.exists() else embed(df.text, alias)
        np.save(f, Z)
        V = views(Z, M)
        for kind in heads:
            n = reps if kind == "linear" else max(2, reps // 3)
            if t0 is None:
                L = {k: cv_loss(X, y, g, kind, reg, Z.shape[1], n) for k, X in V.items()}; gg = g if g is not None else np.arange(len(y))
            else:
                tr, te = np.where(df.time < t0)[0], np.where(df.time >= t0)[0]
                L = {k: fit_loss(X, y, tr, te, kind, reg, Z.shape[1]) for k, X in V.items()}; gg = (g if g is not None else np.arange(len(y)))[te]
            for k in V:
                rows.append(dict(model=alias, head=kind, view=k, loss=L[k].mean(), **({} if k == "Z" else increment(L["Z"], L[k], gg))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data"); ap.add_argument("--model", nargs="+", default=["minilm"], choices=list(MODELS)); ap.add_argument("--reg", action="store_true")
    ap.add_argument("--heads", nargs="+", default=["linear", "nonlinear"], choices=["linear", "nonlinear", "rf", "xgb", "mlp", "rf_full", "xgb_full", "mlp_full"]); ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--e1", action="store_true", help="meta-features as response: MSE of M_j ~ Z (full embedding)")
    ap.add_argument("--t0", type=float, help="train on time < t0, test on time >= t0"); ap.add_argument("--out")
    a = ap.parse_args(); p = Path(a.data)
    if a.e1:
        out = pd.concat([recover(pd.read_parquet(p), m, ("linear", "rf_full", "xgb_full", "mlp_full") if a.heads == ["linear", "nonlinear"] else a.heads, a.reps, p.parent, p.stem).assign(model=m) for m in a.model])
    else:
        out = audit(pd.read_parquet(p), a.model, a.heads, a.reg, a.reps, a.t0, p.parent, p.stem)
    pd.set_option("display.width", 200); print(out.round(5).to_string(index=False))
    if a.out:
        out.to_csv(a.out, index=False)
