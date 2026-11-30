"""Do spaCy meta-features help embeddings on ChronoBerg valence (regression)? Block-grouped CV and a forward-in-time split."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

import embedding_audit as ea
from modasense_audit import cluster_increment
from text_meta import GROUPS, SENTIMENT, SURFACE, SYNTAX

SPACY = SURFACE + SYNTAX
OUT = Path("results_chrono")


def load(model, data=Path("data")):
    df = pd.read_parquet(data / "chrono.parquet"); meta = pd.read_parquet(data / "chrono_meta.parquet"); Z = np.load(data / f"chrono_{model}.npy")
    names = SPACY + SENTIMENT
    keep = [n for n in names if meta[n].std() > 1e-9]
    Mq = pd.DataFrame(ea.qnorm(meta[keep].to_numpy()), columns=keep)
    blk = lambda c: Mq[[x for x in c if x in keep]].to_numpy()
    y = df.y.to_numpy(float)
    perm = np.random.default_rng(0).permutation(len(y))
    V = {"Z": Z, "Z+M_spacy": np.c_[Z, blk(SPACY)], "Z+surface": np.c_[Z, blk(SURFACE)], "Z+syntax": np.c_[Z, blk(SYNTAX)], "Z+vader": np.c_[Z, blk(SENTIMENT)],
         "Z+vader+spacy": np.c_[Z, blk(SENTIMENT), blk(SPACY)], "Z+M_spacy_shuffled": np.c_[Z, blk(SPACY)[perm]],
         "M_spacy": blk(SPACY), "M_vader": blk(SENTIMENT), "M_vader+spacy": np.c_[blk(SENTIMENT), blk(SPACY)]}
    return df, y, Z, Mq, V, keep


def block_folds(groups, r, k=5):
    u = np.unique(groups); lab = dict(zip(u, np.random.default_rng(r).permutation(len(u)))); g = np.array([lab[x] for x in groups])
    return list(GroupKFold(k).split(groups, groups, g))


def run(model, reps):
    df, y, Z, Mq, V, keep = load(model); dz = Z.shape[1]; groups = df.block.to_numpy(); rows = []
    dzf = lambda k: 0 if k.startswith("M") else dz
    tr_t, te_t = np.where(df.pt < 8)[0], np.where(df.pt >= 8)[0]
    for proto in ["block", "temporal"]:
        for head in ["linear", "nonlinear"]:
            L = {}
            for k, X in V.items():
                if proto == "block":
                    fs = [block_folds(groups, r) for r in range(reps if head == "linear" else max(2, reps // 3))]
                    L[k] = np.mean([ea.oof_loss(X, y, f, head, "reg", dzf(k))[0] for f in fs], axis=0); idx = np.arange(len(y)); base_tr = None
                else:
                    p = ea._fit_predict(head, "reg", X[tr_t], y[tr_t], X[te_t], dzf(k)); L[k] = ea.row_loss(y[te_t], p, "reg"); idx = te_t
            if proto == "block":
                L0 = np.mean([ea.null_loss(y, f, "reg") for f in [block_folds(groups, r) for r in range(2)]], axis=0)
            else:
                L0 = ea.row_loss(y[te_t], np.full(len(te_t), y[tr_t].mean()), "reg")
            g = groups[idx]
            for k in V:
                r = dict(model=model, proto=proto, head=head, view=k, mse=L[k].mean(), skill=1 - L[k].mean() / L0.mean())
                if not k.startswith("M") and k != "Z":
                    r.update({f"inc_{a}": b for a, b in cluster_increment(L["Z"], L[k], g).items()})
                if k in ("Z+vader+spacy",):
                    r.update({f"incV_{a}": b for a, b in cluster_increment(L["Z+vader"], L[k], g).items()})
                rows.append(r)
    e2 = pd.DataFrame(rows)

    U = [ea.recoverability(Z, Mq.to_numpy(), keep, tr, te).set_index("feature") for tr, te in block_folds(groups, 0)]
    e1 = (sum(U) / len(U)).reset_index().assign(model=model, group=lambda d: d.feature.map({f: g for g, fs in GROUPS.items() for f in fs}))

    lc = []; tr, te = block_folds(groups, 100)[0]
    for r in range(10):
        for b in [50, 100, 300, 1000, 3000]:
            sub = np.random.default_rng(97 * r + b).choice(tr, min(b, len(tr)), replace=False)
            for k in ["Z", "Z+M_spacy", "Z+vader", "Z+vader+spacy"]:
                p = ea._fit_predict("linear", "reg", V[k][sub], y[sub], V[k][te], dz); lc.append(dict(model=model, rep=r, budget=b, view=k, risk=ea.row_loss(y[te], p, "reg").mean()))
    return e2, e1, pd.DataFrame(lc)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=6); ap.add_argument("--models", nargs="*", default=["leaf", "mpnet"]); a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    res = Parallel(n_jobs=len(a.models))(delayed(run)(m, a.reps) for m in a.models)
    for i, n in enumerate(["e2", "e1", "e4"]):
        pd.concat([r[i] for r in res]).to_csv(OUT / f"{n}.csv", index=False)
