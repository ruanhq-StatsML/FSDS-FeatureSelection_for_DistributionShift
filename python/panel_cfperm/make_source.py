"""Build a source panel of temporally dependent windows [M, T, p] for the time-series generators.

--source yfinance        : 1-minute bars of the last trading days for a basket of tickers; features are the
                           5-bar rolling mean of log returns (a one-day slice has real serial dependence).
--source tabular:<name>  : a tabular benchmark from real_data/tabular_datasets (df_<name>.csv). Rows are chained into
                           sequences by a k-NN random walk in feature space, so each window keeps the real
                           marginals / cross-feature structure but has serial dependence.
"""
import argparse
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TAB_DIR = os.path.join(HERE, "..", "..", "real_data", "tabular_datasets")
TICKERS = ["AAPL", "MSFT", "GOOG", "AMZN", "META", "NVDA", "JPM", "XOM"]


def windows_from_series(S, T, stride):
    return np.stack([S[i : i + T] for i in range(0, len(S) - T + 1, stride)])


def yfinance_source(T, stride, tickers=TICKERS):
    import yfinance as yf

    px = yf.download(tickers, period="5d", interval="1m", progress=False, auto_adjust=True)["Close"][tickers].dropna()
    r = np.log(px).diff().dropna()
    f = r.rolling(5).mean().dropna()
    f = (f - f.mean()) / f.std()
    return windows_from_series(f.to_numpy(float), T, stride), list(f.columns), f.index[0], f.index[-1]


def tabular_source(name, T, M, p_max, seed, k=50, pool=8000):
    from sklearn.neighbors import NearestNeighbors

    rng = np.random.default_rng(seed)
    df = pd.read_csv(os.path.join(TAB_DIR, f"df_{name}.csv"))
    X = df.drop(columns=["Y"]).to_numpy(float)
    cols = list(df.drop(columns=["Y"]).columns)
    keep = np.argsort(-X.std(0))[:p_max] if X.shape[1] > p_max else np.arange(X.shape[1])
    keep = np.sort(keep)
    X, cols = X[:, keep], [cols[j] for j in keep]
    idx = rng.choice(len(X), size=min(pool, len(X)), replace=False)
    X = X[idx]
    nbr = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X, return_distance=False)[:, 1:]
    W = np.zeros((M, T, X.shape[1]))
    for m in range(M):
        i = rng.integers(len(X))
        for t in range(T):
            W[m, t] = X[i]
            i = nbr[i, rng.integers(k)]
    return W, cols


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="yfinance")
    ap.add_argument("--T", type=int, default=100)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--M", type=int, default=300)
    ap.add_argument("--p_max", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.source == "yfinance":
        W, cols, t0, t1 = yfinance_source(a.T, a.stride)
        print("yfinance", W.shape, t0, t1)
    else:
        W, cols = tabular_source(a.source.split(":", 1)[1], a.T, a.M, a.p_max, a.seed)
        print(a.source, W.shape)
    np.savez(a.out, windows=W.astype(np.float32), cols=np.array(cols))
