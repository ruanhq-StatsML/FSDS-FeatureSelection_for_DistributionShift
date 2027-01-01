"""Build sorted, trade-level Optiver features without crossing prefix boundaries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
SOURCE = json.loads((HERE / "sources.json").read_text())
WINDOWS = np.array([200, 400, 600], dtype=np.int16)
HORIZONS = (1, 5, 10, 30, 60)
ROLLING = (10, 30, 50)
KEY = ["time_id", "seconds_in_bucket"]
SORT = ["stock_id", *KEY, "window_seconds"]
BOOK = KEY + ["bid_price1", "ask_price1", "bid_size1", "ask_size1"]
TRADE = KEY + ["price", "size", "order_count"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ordered(df, cols, stock):
    if "stock_id" in df:
        require(df["stock_id"].astype(int).eq(stock).all(), "stock mismatch")
    x = df[cols].sort_values(KEY, ignore_index=True)
    require(not x.duplicated(KEY).any(), "duplicate time_id/second")
    require(x[KEY].notna().all().all(), "missing keys")
    for key in KEY:
        require(x[key].eq(x[key].astype("int64")).all(), "nonintegral key")
    require(x.seconds_in_bucket.between(0, 599).all(), "invalid second")
    return x


def rolling(x):
    # Only one row per observed trade second here, before any prefix copies.
    group = x.groupby("time_id", sort=False)[["depth_consumption", "is_large_trade"]]
    for w in ROLLING:
        means = group.rolling(w, min_periods=1).mean().droplevel(0)
        x[f"avg_depth_consumption_{w}"] = means["depth_consumption"]
        x[f"large_trade_rate_{w}"] = means["is_large_trade"]


def features(book, trade, stock):
    b = ordered(book, BOOK, stock)
    tr = ordered(trade, TRADE, stock)
    require(not b.empty and tr.time_id.isin(b.time_id).all(), "unmatched trades")
    x = tr.loc[tr.seconds_in_bucket.gt(0)].reset_index(drop=True)
    x.insert(0, "stock_id", np.int32(stock))
    ids, row = np.unique(b.time_id.to_numpy(), return_inverse=True)
    ix = np.full((len(ids), 600), -1, dtype=np.int32)
    ix[row, b.seconds_in_bucket.to_numpy(int)] = np.arange(len(b))
    require((ix[:, 0] >= 0).all(), "missing initial quote, cannot index -1")
    np.maximum.accumulate(ix, axis=1, out=ix)
    t = x.seconds_in_bucket.to_numpy(int)
    i = ids.searchsorted(x.time_id.to_numpy())
    p, c = ix[i, t-1], ix[i, t]

    bid, ask, B, A = b[BOOK[2:]].to_numpy(float).T
    D = B + A
    require(np.isfinite(bid + ask + D).all() and (bid > 0).all()
            and (ask > 0).all() and (D > 0).all(), "invalid book")
    mid = (bid + ask) / 2
    wap = (bid * A + ask * B) / D
    obi = (B - A) / D
    spread = 1e4 * (ask - bid) / mid
    v = x["size"].to_numpy(float)
    sign = np.sign(x.price.to_numpy(float) - mid[p])
    contra = np.where(sign > 0, A[p], np.where(sign < 0, B[p], np.nan))
    pressure = v / D[p]
    x["depth_prev"] = D[p]
    x["spread_prev"] = spread[p]
    x["obi_prev"] = obi[p]
    x["wap_prev"] = wap[p]
    x["wap"] = wap[c]
    x["mid"] = mid[c]
    x["depth_consumption"] = pressure
    x["pressure"] = pressure
    x["signed_pressure"] = sign * pressure
    x["side_pressure"] = v / np.where(contra > 0, contra, np.nan)
    x["alignment"] = sign * obi[p]
    x["stress"] = pressure * spread[p]
    x["wap_bias_bp"] = 0.5 * spread[p] * obi[p]
    x["depth_change"] = D[c] / D[p] - 1
    x["is_large_trade"] = (pressure > 0.02).astype(float)

    for name, prices in (("wap", wap), ("mid", mid)):
        z = np.log(prices)[ix]
        r = 1e4 * np.diff(z, axis=1, prepend=z[:, :1])
        x[f"r_{name}"] = r[i, t]
        np.square(r, out=r)
        np.cumsum(r, axis=1, out=r)

        def rv(a, e):
            valid = (t + a >= 0) & (t + e < 600)
            j, s = i[valid], t[valid]
            value = np.full(len(t), np.nan)
            value[valid] = np.sqrt(np.maximum(0, r[j, s+e] - r[j, s+a]))
            return value

        if name == "wap":
            x["past30"] = rv(-31, -1)
        for h in HORIZONS:
            x[f"future_{name}_{h}"] = rv(0, h)
        del z, r
    x["r_bias"] = x.r_wap - x.r_mid
    rolling(x)

    # np.nonzero enumerates each trade in order, then its allowed prefixes.
    rows, cols = np.nonzero(t[:, None] < WINDOWS[None, :])
    out = x.take(rows).reset_index(drop=True)
    win = WINDOWS[cols]
    out["window_seconds"] = win
    for h in HORIZONS:
        cutoff = t[rows] + h >= win
        for field in ("wap", "mid"):
            out.loc[cutoff, f"future_{field}_{h}"] = np.nan
    out["rv_ratio"] = out.future_wap_30 / out.past30.where(out.past30 > 0)
    return out


def check(out, trade, stock):
    require(len(out.columns) == 43, "wrong column count")
    require(out.stock_id.eq(stock).all(), "wrong stock")
    require(not out.duplicated(SORT).any(), "duplicate keys")
    require(pd.MultiIndex.from_frame(out[SORT]).is_monotonic_increasing, "unsorted")
    t = out.seconds_in_bucket.to_numpy(int)
    w = out.window_seconds.to_numpy(int)
    require(((t > 0) & (t < w)).all(), "prefix membership")
    counts = {}
    for limit in WINDOWS:
        expected = trade.seconds_in_bucket.between(1, int(limit)-1).sum()
        require((w == limit).sum() == expected, "prefix row count")
        counts[str(limit)] = int(expected)
    for h in HORIZONS:
        for field in ("wap", "mid"):
            actual = out[f"future_{field}_{h}"].notna().to_numpy()
            require(np.array_equal(actual, t + h < w), "future horizon mask")
    require(np.array_equal(out.past30.notna().to_numpy(), t >= 31), "past mask")
    ratio_ok = (t + 30 < w) & out.past30.gt(0).to_numpy()
    require(np.array_equal(out.rv_ratio.notna().to_numpy(), ratio_ok), "ratio mask")
    # Recompute from independent per-prefix streams on real buckets.
    sample = out[out.time_id.isin(out.time_id.unique()[:8])]
    for _, g in sample.groupby(["time_id", "window_seconds"], sort=False):
        for n in ROLLING:
            for source, dest in (("depth_consumption", "avg_depth_consumption"),
                                 ("is_large_trade", "large_trade_rate")):
                ref = g[source].rolling(n, min_periods=1).mean()
                np.testing.assert_allclose(g[f"{dest}_{n}"], ref, rtol=1e-11, atol=1e-12)
    return counts


def download(entry, path):
    url = "https://raw.githubusercontent.com/{}/{}/{}".format(
        SOURCE["repo"], SOURCE["commit"], entry["path"])
    for attempt in range(5):
        try:
            with urlopen(url, timeout=120) as res:
                data = res.read()
            require(len(data) == entry["size"], f"incorrect size for {url}")
            blob = hashlib.sha1(f"blob {len(data)}\0".encode())
            blob.update(data)
            require(blob.hexdigest() == entry["sha"], f"incorrect Git blob for {url}")
            path.write_bytes(data)
            return path
        except Exception as exc:
            if attempt == 4:
                raise
            print("retry", url, exc, flush=True)
            time.sleep(2**attempt)


def one_stock(stock, outdir, source_dir=None):
    with tempfile.TemporaryDirectory() as tmp:
        def read(kind, fields):
            if source_dir is None:
                entry = SOURCE["stocks"][str(stock)][kind]
                paths = [download(entry, Path(tmp) / (kind + ".parquet"))]
            else:
                folder = source_dir / f"{kind}_train.parquet" / f"stock_id={stock}"
                paths = sorted(folder.glob("*.parquet"))
                require(paths, f"no parquet in {folder}")
            frames = []
            for path in paths:
                pf = pq.ParquetFile(path)
                columns = fields + (["stock_id"] if "stock_id" in pf.schema.names else [])
                frames.append(pf.read(columns=columns).to_pandas())
            return pd.concat(frames, ignore_index=True)
        book, trade = read("book", BOOK), read("trade", TRADE)
    df = features(book, trade, stock)
    counts = check(df, trade, stock)
    file = outdir / f"stock_{stock:03d}.parquet"
    temp = file.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), temp,
                   compression="zstd", compression_level=3,
                   row_group_size=65536, use_dictionary=True)
    disk = pq.ParquetFile(temp)
    require(disk.metadata.num_rows == len(df) and disk.metadata.num_columns == 43, "schema")
    pd.testing.assert_frame_equal(disk.read(columns=SORT).to_pandas(), df[SORT])
    with temp.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    os.replace(temp, file)
    result = dict(stock_id=stock, file=file.name, book_rows=len(book), trade_rows=len(trade),
                  dropped_t0=int(trade.seconds_in_bucket.eq(0).sum()),
                  time_ids=int(df.time_id.nunique()), rows=len(df), windows=counts,
                  bytes=file.stat().st_size, sha256=digest)
    print(json.dumps(result), flush=True)
    return result


def assigned(part, parts):
    require(0 <= part < parts, "invalid shard")
    stocks = sorted(map(int, SOURCE["stocks"]))
    edges = np.linspace(0, len(stocks), parts + 1, dtype=int)
    return stocks[edges[part]:edges[part+1]]


def summarize(root):
    rows = []
    for file in sorted(root.rglob("manifest_*.json")):
        rows.extend(json.loads(file.read_text()))
    rows.sort(key=lambda item: item["stock_id"])
    require([r["stock_id"] for r in rows] == assigned(0, 1), "coverage mismatch")
    total = {key: sum(row[key] for row in rows)
             for key in ("book_rows", "trade_rows", "dropped_t0", "time_ids", "rows", "bytes")}
    total["windows"] = {str(w): sum(r["windows"][str(w)] for r in rows) for w in WINDOWS}
    require(total["trade_rows"] - total["dropped_t0"] == total["windows"]["600"],
            "trade count mismatch")
    require(sum(total["windows"].values()) == total["rows"], "total mismatch")
    print(json.dumps(dict(stocks=len(rows), **total)), flush=True)
    pd.json_normalize(rows).to_csv(root / "manifest.csv", index=False)
    (root / "summary.json").write_text(json.dumps(dict(stocks=len(rows), **total), indent=2))
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as handle:
            print(f"Verified {len(rows)} stocks and {total['rows']:,} rows, 43 columns.", file=handle)
            for w, n in total["windows"].items():
                print(f"- {w}s prefix — {n:,} rows", file=handle)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--stock", type=int)
    ap.add_argument("--source-dir", type=Path, help="Optional local Optiver data directory")
    ap.add_argument("--output", type=Path, default=Path("features_output_df"))
    ap.add_argument("--summarize", type=Path)
    args = ap.parse_args()
    if args.summarize:
        summarize(args.summarize)
    else:
        args.output.mkdir(exist_ok=True, parents=True)
        ids = [args.stock] if args.stock is not None else assigned(args.part, args.parts)
        records = [one_stock(s, args.output, args.source_dir) for s in ids]
        tag = f"stock{args.stock:03d}" if args.stock is not None else f"{args.part:02d}"
        (args.output / f"manifest_{tag}.json").write_text(json.dumps(records, indent=2))
