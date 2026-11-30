"""ModaSense (text modality) audit: do spaCy/VADER meta-features add information to frozen text embeddings?

Setup mirrors ModaSense.py: X = text_propositional, Y = text_label in {fear, sad, angry, disgust} (negative emotion).
Only n=500 rows, and the texts are templated (116 unique strings), so the evaluation is built for small, clustered data:
  * repeated stratified K-fold ("random": same split protocol as ModaSense.py) and repeated GroupKFold by text string ("grouped": unseen texts);
  * cluster (by text string) paired bootstrap for every increment;
  * sample-efficiency curves with 20 repeated subsamples per budget;
  * E1 (meta-features as Y) with grouped 5-fold averaging.

    python modasense_audit.py --jobs 3
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

import embedding_audit as ea
from text_meta import GROUPS, SENTIMENT, SURFACE, SYNTAX, text_meta

SRC = "data/modasense/data/test-00000-of-00001.parquet"
NEG = {"fear", "sad", "angry", "disgust"}
MODELS = {"minilm": "sentence-transformers/all-MiniLM-L6-v2", "bge_small": "BAAI/bge-small-en-v1.5", "mpnet": "sentence-transformers/all-mpnet-base-v2"}
SPACY = SURFACE + SYNTAX
OUT = Path("results_modasense")


def prepare(data=Path("data")):
    f = data / "modasense_text.parquet"
    if not f.exists():
        df = pd.read_parquet(SRC, columns=["id", "text_propositional", "text_label"])
        df = df.rename(columns={"text_propositional": "text"}); df["y"] = df.text_label.str.lower().isin(NEG).astype(int)
        df.to_parquet(f)
    df = pd.read_parquet(f)
    if not (data / "modasense_meta.parquet").exists():
        text_meta(df.text.tolist(), n_process=3).to_parquet(data / "modasense_meta.parquet")
    from sentence_transformers import SentenceTransformer
    for m, name in MODELS.items():
        p = data / f"modasense_{m}.npy"
        if not p.exists():
            np.save(p, SentenceTransformer(name, device="cpu").encode(df.text.tolist(), batch_size=64, show_progress_bar=False, normalize_embeddings=True))
    return df


def make_folds(kind, y, groups, reps, k=5):
    out = []
    for r in range(reps):
        if kind == "random":
            out.append(list(StratifiedKFold(k, shuffle=True, random_state=r).split(y, y)))
        else:
            rng = np.random.default_rng(r); u = np.unique(groups); lab = dict(zip(u, rng.permutation(len(u))))
            g = np.array([lab[x] for x in groups])
            out.append(list(GroupKFold(k).split(y, y, g)))
    return out


def repeated_loss(X, y, fold_sets, head, dz):
    L = np.zeros(len(y)); P = np.zeros(len(y))
    for fs in fold_sets:
        l, p = ea.oof_loss(X, y, fs, head, "binary", dz); L += l; P += p
    return L / len(fold_sets), P / len(fold_sets)


def cluster_increment(base, with_, groups, B=2000, seed=0):
    d = base - with_; u, inv = np.unique(groups, return_inverse=True)
    s = np.bincount(inv, d); c = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed); bs = np.empty(B)
    for b in range(B):
        i = rng.integers(0, len(u), len(u)); bs[b] = s[i].sum() / c[i].sum()
    return dict(delta=d.mean(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), rel=d.mean() / base.mean())


def run_model(model, reps, data=Path("data")):
    df = pd.read_parquet(data / "modasense_text.parquet"); y = df.y.to_numpy(int); groups = df.text.to_numpy()
    meta = pd.read_parquet(data / "modasense_meta.parquet"); names = SPACY + SENTIMENT
    Mq = pd.DataFrame(ea.qnorm(meta[names].to_numpy()), columns=names); blk = lambda c: Mq[c].to_numpy()
    Z = np.load(data / f"modasense_{model}.npy"); dz = Z.shape[1]
    rng = np.random.default_rng(0); perm = rng.permutation(len(y))
    views = {"Z": Z, "Z+M_spacy": np.c_[Z, blk(SPACY)], "Z+M_all": np.c_[Z, blk(names)], "Z+surface": np.c_[Z, blk(SURFACE)],
             "Z+syntax": np.c_[Z, blk(SYNTAX)], "Z+vader": np.c_[Z, blk(SENTIMENT)], "Z+M_spacy_shuffled": np.c_[Z, blk(SPACY)[perm]],
             "M_spacy": blk(SPACY), "M_vader": blk(SENTIMENT), "M_all": blk(names)}
    rows = []
    for kind in ["random", "grouped"]:
        fsets = make_folds(kind, y, groups, reps)
        L0 = np.mean([ea.null_loss(y, fs) for fs in fsets], axis=0)
        for head in ["linear", "nonlinear"]:
            fs_h = fsets if head == "linear" else fsets[: max(2, reps // 4)]
            L, P = {}, {}
            for k, X in views.items():
                L[k], P[k] = repeated_loss(X, y, fs_h, head, 0 if k.startswith("M") else dz)
            for k in views:
                r = dict(model=model, split=kind, head=head, view=k, logloss=L[k].mean(), auc=roc_auc_score(y, P[k]), skill=1 - L[k].mean() / L0.mean(),
                         acc=((P[k] > .5) == y).mean())
                if not k.startswith("M") and k != "Z":
                    r.update({f"inc_{a}": b for a, b in cluster_increment(L["Z"], L[k], groups).items()})
                rows.append(r)
    e2 = pd.DataFrame(rows)

    sc, fs0 = [], make_folds("grouped", y, groups, 1)[0]
    pz = np.clip(repeated_loss(Z, y, make_folds("grouped", y, groups, 3), "linear", dz)[1], 1e-4, 1 - 1e-4); off = np.log(pz / (1 - pz))
    for nm in names:
        if Mq[nm].std() < 1e-9:
            continue
        sc.append(dict(model=model, feature=nm, group={f: g for g, fs in GROUPS.items() for f in fs}[nm], **ea.stacked_screen(off, y, Mq[nm].to_numpy(), fs0, B=500)))
    sc = pd.DataFrame(sc)

    U = []
    for tr, te in fs0:
        U.append(ea.recoverability(Z, Mq.to_numpy(), names, tr, te).set_index("feature"))
    e1 = sum(U) / len(U); e1.loc[e1.test_var < 0.05, ["U_linear", "U_nonlinear"]] = np.nan
    e1 = e1.reset_index().assign(model=model, group=lambda d: d.feature.map({f: g for g, fs in GROUPS.items() for f in fs}))

    lc = []
    budgets = [10, 20, 50, 100, 200, 400]
    lc_views = {k: views[k] for k in ["Z", "Z+M_spacy", "Z+M_all", "Z+vader", "M_all"]}
    for r in range(20):
        tr, te = next(iter(StratifiedKFold(5, shuffle=True, random_state=100 + r).split(y, y)))
        for b in budgets:
            sub = np.random.default_rng(1000 * r + b).choice(tr, b, replace=False)
            if y[sub].min() == y[sub].max():
                continue
            for k, X in lc_views.items():
                p = ea._fit_predict("linear", "binary", X[sub], y[sub], X[te], 0 if k.startswith("M") else dz)
                lc.append(dict(model=model, rep=r, budget=b, view=k, risk=ea.row_loss(y[te], p, "binary").mean()))
    return e2, sc, e1, pd.DataFrame(lc)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=20); ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args(); OUT.mkdir(exist_ok=True)
    prepare()
    res = Parallel(n_jobs=a.jobs)(delayed(run_model)(m, a.reps) for m in MODELS)
    for i, n in enumerate(["e2", "screen", "e1", "e4"]):
        pd.concat([r[i] for r in res]).to_csv(OUT / f"{n}.csv", index=False)


if __name__ == "__main__":
    main()
