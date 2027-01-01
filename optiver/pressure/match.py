"""Fixed-stock conditional pressure study. All inputs are pinned in ../sources.json."""
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build_features import SOURCE, BOOK, TRADE, download, ordered, require

H = (1, 5, 10, 30, 60)
BANDS = ((1, 1), (2, 5), (6, 10), (11, 30), (31, 60))
KEYS = ["time", "v", "rvbin", "sbin"]
MF = pd.read_csv(ROOT / "manifest.csv").set_index("stock_id")


def read(stock, kind, cols, root):
    ent = SOURCE["stocks"][str(stock)][kind]
    p = download(ent, root / (kind + ".parquet"))
    return ordered(pq.ParquetFile(p).read(columns=cols).to_pandas(), cols, stock)


def bins(a, n):
    return np.searchsorted(np.quantile(a, np.arange(1, n) / n), a, side="left")


def events(stock):
    with tempfile.TemporaryDirectory() as d:
        b = read(stock, "book", BOOK, Path(d))
        tr = read(stock, "trade", TRADE, Path(d))
    ref = MF.loc[stock]
    require(len(b) == ref.book_rows and len(tr) == ref.trade_rows, "wrong source size")
    require(tr.time_id.isin(b.time_id).all(), "bad time keys")
    require((tr.seconds_in_bucket == 0).sum() == ref.dropped_t0, "t=0 mismatch")
    ids, row = np.unique(b.time_id.to_numpy(), return_inverse=True)
    grid = np.full((len(ids), 600), -1, dtype=np.int32)
    grid[row, b.seconds_in_bucket.to_numpy(int)] = np.arange(len(b))
    require((grid[:, 0] >= 0).all(), "missing first quote")
    np.maximum.accumulate(grid, axis=1, out=grid)
    bid, ask, B, A = b[BOOK[2:]].to_numpy(float).T
    D = B + A
    require((D > 0).all() and (ask >= bid).all() and (bid > 0).all(), "invalid book")
    mid = .5 * (bid + ask)
    wap = (bid * A + ask * B) / D
    tr = tr.loc[tr.seconds_in_bucket.between(31, 539)]
    ti = tr.time_id.to_numpy()
    v = tr["size"].to_numpy(dtype=np.int64)
    require((v > 0).all() and np.array_equal(v, tr["size"].to_numpy()), "invalid size")
    t = tr.seconds_in_bucket.to_numpy(int)
    i = ids.searchsorted(ti)
    p = grid[i, t-1]
    depth = D[p]
    sp = (1e4 * (ask-bid)/mid)[p]

    def returns(price):
        z = np.log(price)[grid]
        return 1e4 * np.diff(z, axis=1, prepend=z[:, :1])

    r = returns(wap)
    c = (r*r).cumsum(axis=1)
    past = np.sqrt(np.maximum(0, c[i,t-1]-c[i,t-31]))
    del c
    q = bins(depth, 5)
    x = pd.DataFrame(dict(time=ti, v=v, t=t, i=i, depth=depth, q=q, past=past,
                          spread=sp, rvbin=bins(past, 10), sbin=bins(sp, 5),
                          pressure=v/depth))
    x = x.loc[x.q.isin([0, 4])].reset_index(drop=True)
    return x, r, returns(mid), len(t)


def overlap(x, keys):
    # Each side of a stratum has total weight min(n_high,n_low).
    g = x.groupby(keys, sort=False).ngroup().to_numpy()
    side = (x.q.to_numpy() == 4).astype(int)
    n = np.bincount(2*g + side, minlength=2*(int(g.max())+1)).reshape(-1, 2)
    w = n.min(1)
    return np.where(side == 0, 1., -1.) * w[g] / n[g,side]


def paired(x, main):
    # In the same joint strata use a 5% caliper on both continuous states.
    # Disjoint additionally separates the full quote ranges [t-31, t+60].
    u = x.loc[main != 0, KEYS+["t", "past", "spread"]]
    a, b = u.loc[main[u.index] > 0], u.loc[main[u.index] < 0]
    pairs = a.reset_index().merge(b.reset_index(), on=KEYS, suffixes=("_a", "_b"))
    keep = np.ones(len(pairs), bool)
    cost = np.zeros(len(pairs))
    for col in ("past", "spread"):
        h, l = pairs[col+"_a"].to_numpy(), pairs[col+"_b"].to_numpy()
        lo, hi = np.minimum(h,l), np.maximum(h,l)
        keep &= hi <= lo*1.05 + 1e-12
        cost += ((hi-lo) / np.maximum(lo, 1e-12))**2
    dist = (pairs.t_a - pairs.t_b).abs().to_numpy()
    a, b = pairs.index_a.to_numpy(), pairs.index_b.to_numpy()
    def pick(mask):
        w = np.zeros(len(x))
        ix = np.flatnonzero(mask)
        for k in ix[np.argsort(cost[ix], kind="stable")]:
            j, l = a[k], b[k]
            if w[j] == 0 and w[l] == 0:
                w[j], w[l] = 1., -1.
        return w
    return pick(keep), pick(keep & (dist >= 92)), pick(dist >= 92)


def summarize_stock(stock, root):
    x, rw, rm, eligible = events(stock)
    main = overlap(x, KEYS)
    strict, both, apart = paired(x, main)
    modes = dict(bucket=overlap(x, ["time","v"]), joint=main,
                 strict=strict, apart=apart, strict_apart=both)
    coverage = dict(stock=stock, eligible=eligible, tails=len(x))
    for mode, q in modes.items():
        matched = np.flatnonzero(q)
        coverage[mode+"_n"] = len(matched)
        coverage[mode+"_weight"] = int(round(q[q > 0].sum()))
        if not len(matched):
            continue
        z = x.iloc[matched]
        weights = q[matched]
        groups = z.groupby(KEYS if mode != "bucket" else KEYS[:2], sort=False).ngroup()
        require(np.abs(np.bincount(groups, weights=weights)).max() < 1e-8, "unbalanced cells")
        coverage[mode+"_cells"] = int(groups.max()+1)
        times, tm = np.unique(z.time.to_numpy(), return_inverse=True)
        wh, wl = weights.clip(min=0), (-weights).clip(min=0)
        out = dict(time_id=times, n=np.bincount(tm, wh))
        require(np.allclose(out["n"], np.bincount(tm, wl)), "unequal time weights")

        def add(name, vec):
            out["h_"+name] = np.bincount(tm, wh*vec)
            out["l_"+name] = np.bincount(tm, wl*vec)

        for col in ["v","depth","spread","pressure","past","t"]:
            add(col, z[col].to_numpy())
        ii, tt = z.i.to_numpy(), z.t.to_numpy()
        for name, r in [("wap",rw),("mid",rm)]:
            r2 = r[ii[:,None],tt[:,None]+np.arange(1,61)]**2
            for h in H:
                add(f"{name}_cum{h}", np.sqrt(r2[:,:h].sum(1)))
            for a, b in BANDS:
                block = r2[:,a-1:b]
                add(f"{name}_seg{b}", np.sqrt(block.sum(1)))
                add(f"{name}_rate{b}", np.sqrt(block.mean(1)))
            if mode in ("joint", "strict", "strict_apart"):
                for j in range(60):
                    add(f"{name}_sec{j+1}", np.sqrt(r2[:,j]))
                for j in range(0,60,5):
                    add(f"{name}_five{j+5}", np.sqrt(r2[:,j:j+5].mean(1)))
            add(f"{name}_pre",np.sqrt((r[ii[:,None],tt[:,None]+np.arange(-30,0)]**2).sum(1)))
        g = pd.DataFrame(out)
        require(np.isfinite(g.to_numpy()).all(), "nonfinite outputs")
        require(np.isclose(g.h_v.sum(),g.l_v.sum()),"volume mismatch")
        require(g.h_pressure.sum() > g.l_pressure.sum(), "pressure reversed")
        require(np.allclose(g.h_past,g.h_wap_pre,atol=1e-5), "history definition")
        g.to_parquet(root/f"{mode}-{stock:03d}.parquet", index=False, compression="zstd")
    return coverage


if __name__ == "__main__":
    part = int(sys.argv[1])
    root = Path("matched")
    root.mkdir(exist_ok=True)
    records = []
    for stock in MF.index[MF.part == part]:
        result = summarize_stock(stock, root)
        records.append(result)
        print("stock",stock, "eligible",result["eligible"],"joint",result["joint_weight"],
              "strict",result["strict_weight"],"apart",result["apart_weight"],flush=True)
    pd.DataFrame(records).to_csv(root/f"cover-{part}.csv",index=False)
