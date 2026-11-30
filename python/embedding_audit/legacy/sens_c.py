"""Robustness of Delta(M|Z) to the linear-head penalty C and to the CV seed."""
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import embedding_audit as ea
from text_meta import SENTIMENT, SURFACE, SYNTAX

SP = SURFACE + SYNTAX


def one(task, model, C, seed):
    ea.LINEAR_C = C
    y = pd.read_parquet(f"data/{task}.parquet").y.to_numpy(int); Z = np.load(f"data/{task}_{model}.npy")
    meta = pd.read_parquet(f"data/{task}_meta.parquet"); fo = ea.folds(y, 5, seed)
    q = lambda cols: ea.qnorm(meta[cols].to_numpy())
    L = {k: ea.oof_loss(X, y, fo)[0] for k, X in {"Z": Z, "Z+M_spacy": np.c_[Z, q(SP)], "Z+M_all": np.c_[Z, q(SP + SENTIMENT)]}.items()}
    return [dict(task=task, model=model, C=C, seed=seed, view=k, **ea.increment(L["Z"], L[k], B=500)) for k in ["Z+M_spacy", "Z+M_all"]]


if __name__ == "__main__":
    jobs = [(t, m, C, s) for t in ["rotten_tomatoes", "emotion", "cola"] for m in ["minilm", "bge_small", "mpnet"] for C in [0.003, 0.03, 0.1] for s in [0]] + \
           [(t, m, 0.01, s) for t in ["rotten_tomatoes", "emotion", "cola"] for m in ["minilm", "bge_small", "mpnet"] for s in [1, 2]]
    rows = sum(Parallel(n_jobs=3)(delayed(one)(*j) for j in jobs), [])
    pd.DataFrame(rows).to_csv("results/sens_c.csv", index=False)
