"""From repository root: PYTHONPATH=python:optiver python optiver/part6/ci/joined_bars_check.py"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from build_features import download, SOURCE, BOOK, TRADE
from joined_bars import START, KEY, SEC, build_bars, build_panel

MANIFEST = Path(__file__).resolve().parents[1] / "src/optiver_attribution/manifest.csv"


def check(bars, trade, start):
    raw = trade.loc[trade[SEC].between(start, start + 299)].copy()
    raw["bar_id"] = (raw[SEC] - start) // 30
    gb = raw.groupby(["time_id", "bar_id"])
    expected = gb.agg(volume=("size", "sum"), orders=("order_count", "sum"),
                      trade_seconds=(SEC, "size"))
    actual = bars.set_index(["time_id", "bar_id"], verify_integrity=True)
    expected = expected.reindex(actual.index, fill_value=0)
    np.testing.assert_array_equal(actual[expected.columns].to_numpy(), expected.to_numpy())
    no_trade = ~bars.has_trade
    quiet = no_trade & bars.has_book
    assert bars.book_seconds.between(0, 30).all()
    assert bars.matched_seconds.le(bars.trade_seconds).all()
    assert bars.loc[no_trade, "trade_rv"].eq(0).all()
    assert bars.loc[no_trade, "pressure"].isna().all()
    assert bars.loc[quiet, ["mid_rv", "depth", "spread", "wap_rv"]].notna().all().all()
    assert bars.loc[~bars.has_book, ["mid_rv", "depth", "spread", "wap_rv"]].isna().all().all()
    return dict(bars=len(bars), has_trade=int(bars.has_trade.sum()),
                no_trade=int(no_trade.sum()), book_only=int(quiet.sum()),
                book_only_mid_moves=int((quiet & bars.mid_rv.gt(0)).sum()),
                book_only_wap_moves=int((quiet & bars.wap_rv.gt(0)).sum()),
                trade_only=int((bars.has_trade & ~bars.has_book).sum()),
                neither=int((no_trade & ~bars.has_book).sum()),
                volume=int(bars.volume.sum()), orders=int(bars.orders.sum()))


def main(out=Path("joined")):
    mf = pd.read_csv(MANIFEST).query("part == 6").sort_values("stock_id")
    assert len(mf) == mf.stock_id.nunique() == 14
    out.mkdir(exist_ok=True, parents=True)
    audit, frames = [], {v: [] for v in START}
    for row in mf.itertuples():
        stock = row.stock_id
        entries = SOURCE["stocks"][str(stock)]
        with TemporaryDirectory() as tmp:
            def read(kind, cols):
                path = download(entries[kind], Path(tmp) / f"{kind}.parquet")
                return pq.ParquetFile(path).read(columns=cols).to_pandas()
            book, trade = read("book", BOOK), read("trade", TRADE)
        assert len(book) == row.book_rows and len(trade) == row.trade_rows
        assert trade[SEC].between(0, 599).all() and book[SEC].between(0, 599).all()
        for view, start in START.items():
            bars = build_bars(book, trade, stock, view)
            metrics = check(bars, trade, start)
            audit.append(dict(stock_id=stock, view=view, **metrics))
            frames[view].append(bars)
            print("CHECK", stock, view, metrics, flush=True)

    df = pd.DataFrame(audit)
    df.to_csv(out / "audit.csv", index=False)
    for view, shards in frames.items():
        merged = pd.concat(shards, ignore_index=True).sort_values(KEY, ignore_index=True)
        path = out / f"{view}.parquet"
        merged.to_parquet(path, index=False, compression="zstd")
        saved = pd.read_parquet(path)
        pd.testing.assert_frame_equal(saved, merged, check_exact=True)
        x, keys, active = build_panel(saved)
        assert keys.stock_id.nunique() == 14 and x.shape == (len(keys), 10, 21)
        assert active.sum() == (merged.has_book | merged.has_trade).sum()
        totals = df.loc[df.view == view].drop(columns=["stock_id", "view"]).sum().to_dict()
        print("TOTAL|" + json.dumps(dict(view=view, shape=x.shape, **totals)), flush=True)


if __name__ == "__main__":
    main()
