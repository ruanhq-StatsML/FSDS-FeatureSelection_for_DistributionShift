"""Change one weight at a time on the frozen 14-stock panel.

Run once per view. All four fits share the same seed, RF parameters, keys
and target. Deltas are alternative minus original default. Positive favors
the default. Intervals are conditional paired time-ID bootstrap intervals.
"""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from build_features import download, SOURCE, BOOK, TRADE
from joined_bars import KEY, FEATURES, BOOK_LEVELS, PRESSURE_MEANS, build_bars
from benchmark_config import MODEL_REGISTRY, RF_CONFIG, train
from compare_joined import compare

SEED = 20270101
PAIR = KEY[:2]
ROOT = Path(__file__).resolve().parents[1]


def design(d, view):
    # Rebuild just the alternative columns. All untouched features must match
    # the archived joined data exactly, including availability flags.
    base = pd.read_parquet(f"joined/{view}.parquet")
    manifest = pd.read_csv(ROOT / "src/optiver_attribution/manifest.csv").query("part == 6")
    assert len(manifest) == manifest.stock_id.nunique() == 14
    changed = BOOK_LEVELS + PRESSURE_MEANS
    blocks = []
    for row in manifest.itertuples():
        stock = row.stock_id
        entries = SOURCE["stocks"][str(stock)]
        with TemporaryDirectory() as tmp:
            def read(kind, cols):
                path = download(entries[kind], Path(tmp) / f"{kind}.parquet")
                return pq.ParquetFile(path).read(columns=cols).to_pandas()
            book, trade = read("book", BOOK), read("trade", TRADE)
        assert (len(book), len(trade)) == (row.book_rows, row.trade_rows)
        saved = base.loc[base.stock_id == stock].reset_index(drop=True)
        orig = build_bars(book, trade, stock, view)
        pd.testing.assert_frame_equal(saved, orig, check_exact=True)
        alt = build_bars(book, trade, stock, view,
                         book_weight="snapshot", pressure_weight="volume")
        pd.testing.assert_frame_equal(saved.drop(columns=changed), alt.drop(columns=changed),
                                      check_exact=True)
        blocks.append(alt[KEY + changed])

    idx = pd.MultiIndex.from_arrays([np.repeat(d.stock_id.to_numpy(), 10),
                                     np.repeat(d.time_id.to_numpy(), 10),
                                     np.tile(np.arange(10), len(d))], names=KEY)
    left = base.set_index(KEY, verify_integrity=True).loc[idx]
    right = pd.concat(blocks).set_index(KEY, verify_integrity=True).loc[idx]
    assert left.index.equals(idx) and right.index.equals(idx)
    return left, right


def run(view):
    cols = PAIR + ["target", "split"]
    d = pd.read_parquet(f"data/{view}.parquet", columns=cols).reset_index(drop=True)
    other = "early" if view == "late" else "late"
    pd.testing.assert_frame_equal(d, pd.read_parquet(f"data/{other}.parquet",
                                  columns=cols).reset_index(drop=True), check_exact=True)
    split = pd.read_csv("data/time_split.csv").set_index("time_id", verify_integrity=True)
    np.testing.assert_array_equal(d.split, d.time_id.map(split.split))
    fit, test = [d.split.eq(s).to_numpy() for s in ("fit", "test")]
    assert not d.duplicated(PAIR).any() and len(d) == 53547
    assert (fit.sum(), test.sum(), d.time_id[test].nunique()) == (37479, 10712, 766)
    y = d.target.to_numpy(float) * 1e4
    results = d.loc[test, PAIR + ["target"]].reset_index(drop=True)
    ref = pd.read_parquet(f"reference/{view}_full.parquet")
    pd.testing.assert_frame_equal(results, ref[results.columns], check_exact=True)
    base, alt = design(d, view)
    print("VERIFIED", view, "keys, split and raw features", flush=True)
    # Each row here changes at most one weighting decision.
    treatments = {"default": ([], "rmspe"), "mse": ([], "mse"),
                  "snapshot": (BOOK_LEVELS, "rmspe"), "volume": (PRESSURE_MEANS, "rmspe")}
    model0 = MODEL_REGISTRY["rf_regressor"]
    for name, (replace, loss) in treatments.items():
        frame = base[FEATURES].copy()
        if replace:
            frame[replace] = alt[replace]
        x = frame.to_numpy(np.float32).reshape(len(d), 10, 21)
        fit_obj, Y_pred = train(model0, x[fit], y[fit], x[test],
                                weighted = (loss == "rmspe"), seed = SEED, **RF_CONFIG)
        results[name] = Y_pred
        if name == "default":
            np.testing.assert_allclose(results[name], ref[f"weighted_rf_{SEED}"], rtol=1e-10)
        print("FITTED", view, name, flush=True)

    scores, reps = compare(results, list(treatments), SEED + 17)
    dest = Path("weight_scores")
    dest.mkdir(exist_ok=True)
    metrics = []
    for i, arm in enumerate(treatments):
        lo, hi = np.quantile(reps[:, i]-reps[:, 0], [.025, .975])
        errors = results[arm].to_numpy() - y[test]
        row = dict(view=view, arm=arm, rmspe=scores[i], delta=scores[i]-scores[0],
                   lo=lo, hi=hi, mae_bp=np.abs(errors).mean(), rmse_bp=np.sqrt((errors**2).mean()))
        metrics.append(row)
        print("WEIGHT|" + json.dumps(row), flush=True)
    pd.DataFrame(metrics).to_csv(dest / f"{view}.csv", index=False)
    results.to_parquet(dest / f"{view}.parquet", index=False)


if __name__ == "__main__":
    run(sys.argv[1])
