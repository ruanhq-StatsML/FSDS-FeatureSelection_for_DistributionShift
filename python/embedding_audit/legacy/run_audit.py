"""Run E1 (recoverability), E2 (incremental risk), E4 (learning curves) for spaCy meta-features M on frozen embeddings Z.

    python run_audit.py --tasks rotten_tomatoes emotion cola --models minilm bge_small mpnet
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from embedding_audit import (folds, increment, learning_curve, null_loss, oof_loss, qnorm, recoverability, stacked_screen)
from text_meta import GROUPS, SENTIMENT, SURFACE, SYNTAX

SPACY = SURFACE + SYNTAX


def run_one(task, model, data, out, seed=0):
    t0 = time.time()
    d = pd.read_parquet(data / f"{task}.parquet"); y = d.y.to_numpy(int)
    meta = pd.read_parquet(data / f"{task}_meta.parquet")
    Z = np.load(data / f"{task}_{model}.npy")
    names = SPACY + SENTIMENT
    Mq = pd.DataFrame(qnorm(meta[names].to_numpy()), columns=names)
    blk = lambda cols: Mq[cols].to_numpy()
    rng = np.random.default_rng(seed); perm = rng.permutation(len(y))
    fo = folds(y, 5, seed)
    tag = dict(task=task, model=model, n=len(y), dz=Z.shape[1])

    # ---- E2 linear and nonlinear heads
    V_lin = {"Z": Z, "Z+M_spacy": np.c_[Z, blk(SPACY)], "Z+M_all": np.c_[Z, blk(names)], "Z+surface": np.c_[Z, blk(SURFACE)],
             "Z+syntax": np.c_[Z, blk(SYNTAX)], "Z+vader": np.c_[Z, blk(SENTIMENT)], "Z+M_spacy_shuffled": np.c_[Z, blk(SPACY)[perm]],
             "M_spacy": blk(SPACY), "M_all": blk(names)}
    L0 = null_loss(y, fo); rows, losses = [], {}
    for head, views, dzf in [("linear", V_lin, lambda k, X: None),
                             ("nonlinear", {"Z": Z, "Z+M_spacy": V_lin["Z+M_spacy"], "Z+M_all": V_lin["Z+M_all"], "Z+M_spacy_shuffled": V_lin["Z+M_spacy_shuffled"],
                                            "M_spacy": V_lin["M_spacy"], "M_all": V_lin["M_all"]},
                              lambda k, X: 0 if k.startswith("M") else Z.shape[1])]:
        L, P = {}, {}
        for k, X in views.items():
            L[k], P[k] = oof_loss(X, y, fo, head, "binary", dz=dzf(k, X))
        for k in views:
            r = dict(tag, head=head, view=k, logloss=L[k].mean(), auc=roc_auc_score(y, P[k]), skill=1 - L[k].mean() / L0.mean())
            if k not in ("Z",) and not k.startswith("M"):
                inc = increment(L["Z"], L[k], seed=seed); r.update({f"inc_{a}": b for a, b in inc.items()})
            rows.append(r)
        losses[head] = (L, P)
    e2 = pd.DataFrame(rows)
    e2.to_csv(out / f"e2_{task}_{model}.csv", index=False)

    # ---- per-feature conditional increment given the linear Z-only logit (stacked screen)
    pz = np.clip(losses["linear"][1]["Z"], 1e-4, 1 - 1e-4); off = np.log(pz / (1 - pz))
    scr = []
    for j, nm in enumerate(names):
        r = stacked_screen(off, y, Mq[nm].to_numpy(), fo, B=500); scr.append(dict(tag, feature=nm, **r))
    scr = pd.DataFrame(scr)

    # ---- E1 recoverability (held-out fold 0)
    tr, te = fo[0]
    e1 = recoverability(Z, Mq.to_numpy(), names, tr, te)
    e1.loc[e1.test_var < 1e-9, ["U_linear", "U_nonlinear"]] = np.nan
    e1 = e1.assign(**tag, group=e1.feature.map({f: g for g, fs in GROUPS.items() for f in fs}))
    e1.to_csv(out / f"e1_{task}_{model}.csv", index=False)
    scr = scr.merge(e1[["feature", "U_linear", "U_nonlinear", "group"]], on="feature")
    scr.to_csv(out / f"screen_{task}_{model}.csv", index=False)

    # ---- E4 learning curves (linear head)
    lc_views = {"Z": Z, "Z+M_spacy": V_lin["Z+M_spacy"], "Z+M_all": V_lin["Z+M_all"], "M": blk(SPACY)}
    lc = learning_curve(lc_views, y, tr, te, [100, 300, 1000, 3000, len(tr)], reps=5, seed=seed, dz=Z.shape[1])
    lc.assign(**tag).to_csv(out / f"e4_{task}_{model}.csv", index=False)
    print(task, model, f"{time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=["rotten_tomatoes", "emotion", "cola"])
    ap.add_argument("--models", nargs="*", default=["minilm", "bge_small", "mpnet"])
    ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    Parallel(n_jobs=a.jobs)(delayed(run_one)(t, m, Path(a.data), out) for t in a.tasks for m in a.models)


if __name__ == "__main__":
    main()
