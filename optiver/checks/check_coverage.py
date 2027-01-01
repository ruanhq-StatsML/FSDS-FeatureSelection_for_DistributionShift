"""Reconcile the saved manifest with trade keys and train.csv, without reading target."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow.parquet as pq

from build_features import HERE, KEY, SOURCE, WINDOWS, download, require


def audit(root):
    table = pd.read_csv(HERE / "manifest.csv").set_index("stock_id", verify_integrity=True)
    train = pd.read_csv(download(SOURCE["train"], root / "train.csv"),
                        usecols=["stock_id", "time_id"])
    require(not train.duplicated().any(), "duplicate train key")
    require(set(train.stock_id) == set(table.index) == set(map(int, SOURCE["stocks"])),
            "stock mismatch")

    def check(stock):
        path = download(SOURCE["stocks"][str(stock)]["trade"], root / f"{stock}.parquet")
        df = pq.ParquetFile(path).read(columns=KEY).to_pandas()
        sec = df.seconds_in_bucket
        all_ids = set(df.time_id)
        used = set(df.loc[sec.gt(0), "time_id"])
        expected = set(train.loc[train.stock_id.eq(stock), "time_id"])
        row = table.loc[stock]
        require(all_ids <= expected, f"unknown time_id for stock {stock}")
        require(row.trade_rows == len(df) and row.dropped_t0 == sec.eq(0).sum()
                and row.time_ids == len(used), f"trade counts differ for stock {stock}")
        for w in WINDOWS:
            require(row[f"window_{w}"] == sec.between(1, int(w)-1).sum(),
                    f"{stock} count differs for {w}s prefix")
        return [(int(stock), int(t), "t0_only" if t in all_ids else "no_trades")
                for t in sorted(expected - used)]

    with ThreadPoolExecutor(max_workers=6) as pool:
        missing = [key for group in pool.map(check, sorted(table.index)) for key in group]
    require(len(train) == table.time_ids.sum() + len(missing), "coverage mismatch")
    report = pd.DataFrame(missing, columns=["stock_id", "time_id", "reason"])
    report.to_csv("unmatched_train_keys.csv", index=False)
    print(json.dumps(dict(train_keys=len(train), retained=int(table.time_ids.sum()),
                          counts=report.reason.value_counts().to_dict(), missing=missing)))


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        audit(Path(tmp))
