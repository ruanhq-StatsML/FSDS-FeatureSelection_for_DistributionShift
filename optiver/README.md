# Optiver trade features

This directory builds one Parquet file per stock from the [pinned public training mirror](https://github.com/Collinjia/TimeSeries-Volatility-Prediction/tree/0af2312992ea9b0e5b6f06941c15bf5e7065cd90). The manifest pairs book and trade files by stock ID, verifies file sizes and Git blob IDs, and covers 112 stocks. No model is fitted. The separate Kaggle train.csv target is not joined to the trades.

## Download

Open [GitHub Actions](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/actions/workflows/optiver-features.yml), choose a successful run and download optiver-features-0 through optiver-features-7. Each archive holds 14 stocks and a JSON manifest. The optiver-manifest archive includes the combined summary, per-stock row counts, file sizes and SHA-256 checksums. Retention is set to 30 days.

```sh
gh run download RUN_ID --repo ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift --pattern 'optiver-features-*' --dir features
gh run download RUN_ID --repo ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift --name optiver-manifest --dir features
```

```python
from pathlib import Path
import polars as pl

paths = sorted(Path("features").rglob("stock_*.parquet"), key=lambda p: p.name)
assert len(paths) == 112
df = pl.scan_parquet(paths)
print(df.filter(pl.col("window_seconds") == 600).head().collect())
```

## Row semantics

- Sorted by stock_id, time_id, seconds_in_bucket, window_seconds. Stock filenames use zero padding. Within a stock, time_id is an identifier and its numeric ordering does not establish chronology.
- The prefixes include trade seconds 1 through W-1 for W in 200, 400, 600. The same event may have three prefix copies. Filter window_seconds == 600 for one record per eligible trade second. Keep all copies of each time_id together for validation.
- The latest book at or before t-1 supplies depth, spread (bp), imbalance, WAP and the midpoint for the trade direction proxy. The current book is as of t. No forward fill crosses time_id. The 2% large-trade test uses a strict greater-than comparison.
- The six rolling columns use the last 10, 30 or 50 observed trade rows including the current one. They are calculated before prefix expansion. Tests recompute each prefix independently.
- past30 uses the 30 WAP returns ending at t-1, first available at t=31. future_wap_h and future_mid_h use returns from t+1 through t+h, missing when t+h >= W. All returns and realized volatilities are in bp. rv_ratio is missing if past30 is missing or zero or the 30-second future window is incomplete. **Exclude all future_* columns and rv_ratio from predictors at t.**
- A stock file has 43 columns. The builder verifies sorted unique keys, counts, rolling alignment and future masks, then reads back the saved keys.

## Rebuild

Python 3.12. The default source is the pinned mirror. For local files pass --source-dir /content/optiver, with book_train.parquet/stock_id=N and trade_train.parquet/stock_id=N subdirectories. Omit --stock to run all stocks.

```sh
python -m pip install -r optiver/requirements.txt
python optiver/test_features.py
python optiver/build_features.py --stock 3 --output features_output_df
```
