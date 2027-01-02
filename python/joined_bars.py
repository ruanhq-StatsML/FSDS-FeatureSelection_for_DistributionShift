"""Fixed 30-second bars from independent raw book and trade streams.

Use build_bars(book, trade, stock_id, view='early' or 'late') per instrument.
A view contains 10 half-open 30s bars. No cross-view or cross-time_id fill.
The model adapter at the end is optional. Only pandas and NumPy are needed
for feature construction.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEC = "seconds_in_bucket"
KEY = ["stock_id", "time_id", "bar_id"]
BOOK = ["bid_price1", "ask_price1", "bid_size1", "ask_size1"]
TRADE = ["price", "size", "order_count"]
START = {"early": 0, "late": 300}
BOOK_LEVELS = ["depth", "spread", "imbalance", "mean_obi", "wap_bias"]
PRESSURE_MEANS = ["pressure", "signed_pressure"]
FEATURES = [
    "volume", "orders", "avg_size", "depth", "spread", "imbalance", "mean_obi",
    "aligned", "wap_bias", "depth_loss", "pressure", "signed_pressure",
    "peak_pressure", "high_pressure_rate", "trade_rv", "mid_rv", "max_move",
    "abs_path", "net_move", "flow_imbalance", "active_share",
]


def _select(df, stock, start, fields):
    cols = ["time_id", SEC, *fields]
    if df.empty:
        return pd.DataFrame({k: pd.Series(dtype="int64" if k in cols[:2] else "float64")
                             for k in cols})
    if "stock_id" in df and not df.stock_id.eq(stock).fillna(False).all():
        raise ValueError("Pass a single matching stock")
    if "window_seconds" in df:
        raise ValueError("Use raw seconds, not duplicated feature prefixes")
    part = df.loc[df[SEC].between(start, start + 299), cols].copy()
    if part.duplicated(["time_id", SEC]).any():
        raise ValueError("Duplicate stock/time/second")
    if not np.isfinite(part.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite observations")
    if not part[SEC].eq(part[SEC].astype(int)).all():
        raise ValueError("Integer seconds required")
    part[SEC] = part[SEC].astype("int64") - start
    return part.sort_values(["time_id", SEC], ignore_index=True)


def _quotes(book, times):
    # A monotonically increasing clock with a separate 300-second block per key.
    tick = 300 * times.get_indexer(book.time_id) + book[SEC].to_numpy()
    bid, ask, b, a = book[BOOK].to_numpy(float).T
    depth = b + a
    if ((bid <= 0) | (ask < bid) | (a < 0) | (b < 0) | (depth <= 0)).any():
        raise ValueError("Invalid top of book")
    mid = (bid + ask) / 2.
    wap = (bid * a + ask * b) / depth
    obi = (b - a) / depth
    spread = 1e4 * (ask - bid) / mid
    # First observation in each half establishes a level and has no return.
    same = np.diff(tick // 300) == 0
    def changes(level):
        if not len(level):
            return np.empty(0, float)
        return np.r_[0., np.where(same, np.diff(np.log(level)) * 1e4, 0.)]
    loss = np.zeros_like(depth)
    loss[1:] = np.where(same, np.maximum(1. - depth[1:] / depth[:-1], 0.), 0.)
    return dict(tick=tick, depth=depth, mid=mid, obi=obi, spread=spread,
                rw=changes(wap), rm=changes(mid), loss=loss)


def _asof(q, tick, lag=0):
    # -1 is never used as a quote index. Never borrow another time_id's quote.
    index = np.searchsorted(q["tick"], tick - lag, side="right") - 1
    ok = index >= 0
    ok[ok] = q["tick"][index[ok]] // 300 == tick[ok] // 300
    return index, ok


def aggregate_book(q, grid, *, weight="duration"):
    """Average quote levels by seconds or by visible quote segments.

    A segment starts at a quote update or at the left edge of a bar if an
    earlier quote is still in effect. Return paths and coverage never change.
    """
    if weight not in ("duration", "snapshot"):
        raise ValueError("book_weight must be 'duration' or 'snapshot'")
    t = q["tick"]
    n = len(grid)
    # Split quote lifetimes at the 30s boundaries instead of expanding to seconds.
    edges = np.union1d(t, np.arange(n, dtype=np.int64) * 30)
    duration = np.diff(edges, append=n * 30)
    pos, ok = _asof(q, edges)
    bar, seconds, ix = edges[ok] // 30, duration[ok], pos[ok]
    mass = np.bincount(bar, weights=seconds, minlength=n).astype(np.int64)
    weights = seconds if weight == "duration" else np.ones_like(seconds)
    denominator = mass if weight == "duration" else np.bincount(bar, minlength=n)

    def average(values):
        sums = np.bincount(bar, weights=values[ix] * weights, minlength=n)
        return np.divide(sums, denominator, out=np.full(n, np.nan), where=denominator > 0)

    def total(values):
        vals = np.bincount(t // 30, weights=values, minlength=n)
        return np.where(mass > 0, vals, np.nan)

    max_move = np.zeros(n)
    np.maximum.at(max_move, t // 30, np.abs(q["rw"]))
    stats = grid.assign(
        book_seconds=mass, book_updates=np.bincount(t // 30, minlength=n),
        depth=average(q["depth"]), spread=average(q["spread"]),
        imbalance=average(np.abs(q["obi"])), mean_obi=average(q["obi"]),
        wap_bias=average(np.abs(.5 * q["spread"] * q["obi"])),
        depth_loss=total(q["loss"]) / np.maximum(mass, 1),
        wap_rv=np.sqrt(total(q["rw"] ** 2)), mid_rv=np.sqrt(total(q["rm"] ** 2)),
        max_move=np.where(mass > 0, max_move, np.nan),
        abs_path=total(np.abs(q["rm"])), net_move=total(q["rm"]))
    return stats.loc[mass > 0].copy()


def aggregate_trade(trade, q, times, stock_id, *, weight="equal"):
    """Average pressure over matched trade seconds, optionally weighted by size.

    The high-pressure rate remains a frequency. Average size is per active
    second. Flow imbalance always uses signed volume over matched volume.
    """
    if weight not in ("equal", "volume"):
        raise ValueError("pressure_weight must be 'equal' or 'volume'")
    tick = 300 * times.get_indexer(trade.time_id) + trade[SEC].to_numpy()
    v = trade["size"].to_numpy(float)
    px = trade["price"].to_numpy(float)
    if ((v <= 0) | (px <= 0) | (trade.order_count.to_numpy() < 0)).any():
        raise ValueError("Invalid trade")
    p, valid = _asof(q, tick, lag=1)
    pressure, sign, aligned, sq = np.full((4, len(tick)), np.nan)
    pressure[valid] = v[valid] / q["depth"][p[valid]]
    sign[valid] = np.sign(px[valid] - q["mid"][p[valid]])
    aligned[valid] = sign[valid] * q["obi"][p[valid]]
    # trade_rv uses only WAP changes on trade seconds, not transaction prices.
    sq[valid] = 0.
    c, current = _asof(q, tick)
    update = valid & current
    update[update] = q["tick"][c[update]] == tick[update]
    sq[update] = q["rw"][c[update]] ** 2

    events = trade.assign(
        stock_id=int(stock_id), bar_id=trade[SEC] // 30,
        pressure=pressure, signed_pressure=sign * pressure, aligned=aligned,
        high=np.where(valid, pressure > 1., np.nan), flow=sign * v,
        known_volume=np.where(valid, v, 0.), sq=sq)
    if weight == "volume":
        events["weighted"] = pressure * v
        events["weighted_signed"] = sign * pressure * v
    g = events.groupby(KEY, sort=False, observed=True)
    result = g.agg(
        trade_seconds=(SEC, "size"), matched_seconds=("pressure", "count"),
        volume=("size", "sum"), orders=("order_count", "sum"), avg_size=("size", "mean"),
        pressure=("pressure", "mean"), signed_pressure=("signed_pressure", "mean"),
        peak_pressure=("pressure", "max"), high_pressure_rate=("high", "mean"),
        aligned=("aligned", "mean"), flow=("flow", "sum"),
        known_volume=("known_volume", "sum"), sq=("sq", "sum"))
    denom = result.pop("known_volume").replace(0., np.nan)
    if weight == "volume":
        sums = g[["weighted", "weighted_signed"]].sum()
        result["pressure"] = sums.weighted / denom
        result["signed_pressure"] = sums.weighted_signed / denom
    result["flow_imbalance"] = result.pop("flow").abs() / denom
    result["trade_rv"] = np.sqrt(result.pop("sq")).where(result.matched_seconds > 0)
    return result.reset_index()


def build_bars(book, trade, stock_id, view="late", *,
               book_weight="duration", pressure_weight="equal"):
    """Return 10 bars per stock/time_id observed in either input in this half.

    Only flow totals are zero in silent bars. Unobserved conditional means
    remain NaN. has_book denotes available quotes, including carried quotes.
    book_updates counts fresh quotes and book_seconds records coverage.
    book_weight="duration" or "snapshot" affects only BOOK_LEVELS.
    pressure_weight="equal" or "volume" affects only PRESSURE_MEANS.
    Defaults reproduce the original joined-bars panel exactly.
    """
    start = START[view]
    b = _select(book, stock_id, start, BOOK)
    t = _select(trade, stock_id, start, TRADE)
    times = pd.Index(np.union1d(b.time_id.unique(), t.time_id.unique()))
    grid = pd.DataFrame({"stock_id": int(stock_id),
                         "time_id": np.repeat(times.to_numpy(), 10),
                         "bar_id": np.tile(np.arange(10), len(times))})
    q = _quotes(b, times)
    book_bars = aggregate_book(q, grid, weight=book_weight)
    trade_bars = aggregate_trade(t, q, times, stock_id, weight=pressure_weight)
    bars = (grid.merge(book_bars, how="left", on=KEY, validate="1:1")
                .merge(trade_bars, how="left", on=KEY, validate="1:1"))
    for col in ["book_seconds", "book_updates", "trade_seconds", "matched_seconds"]:
        bars[col] = bars[col].fillna(0).astype("int16")
    bars["has_trade"] = bars.trade_seconds > 0
    bars["has_book"] = bars.book_seconds > 0
    bars.loc[~bars.has_trade, ["volume", "orders", "trade_rv"]] = 0
    bars["active_share"] = bars.trade_seconds / 30.
    bars["view"] = view
    return bars


def build_panel(bars, features=FEATURES):
    """Return X[N,10,F], ordered keys, and a usable-bar mask[N,10] for one view."""
    if bars.empty or bars["view"].nunique(dropna=False) != 1:
        raise ValueError("Pass one nonempty view at a time")
    b = bars.sort_values(KEY, ignore_index=True)
    keys = b[KEY[:2]].drop_duplicates(ignore_index=True)
    if (b[KEY].isna().any().any() or len(b) != 10 * len(keys)
            or not np.array_equal(b.bar_id.to_numpy(), np.tile(np.arange(10), len(keys)))
            or b.duplicated(KEY).any()
            or not np.array_equal(b[KEY[:2]].to_numpy(), keys.to_numpy().repeat(10, axis=0))):
        raise ValueError("Expected exactly bars 0..9 per stock/time_id")
    x = b[list(features)].to_numpy(np.float32).reshape(len(keys), 10, len(features))
    active = (b.has_trade | b.has_book).to_numpy(bool).reshape(len(keys), 10)
    return x, keys, active


def load_view(folder, data, view, *, features=FEATURES, stocks=None):
    """Adapter to aligned_benchmark's frozen labels and time_split.csv.

    folder contains joined early.parquet and late.parquet. data contains
    the original paired targets. Unlabeled peers remain available to attention.
    """
    from aligned_attention import pack_panel
    pair = KEY[:2]
    frame = pd.read_parquet(Path(folder) / f"{view}.parquet")
    if not frame["view"].eq(view).all():
        raise ValueError("Unexpected view")
    x, keys, active = build_panel(frame, features)
    if stocks is None:
        stocks = np.sort(keys.stock_id.unique())
    labels = pd.read_parquet(Path(data) / f"{view}.parquet", columns=pair + ["target"])
    split = pd.read_csv(Path(data) / "time_split.csv", usecols=["time_id", "split"])
    keys = (keys.merge(split, on="time_id", how="left", validate="m:1")
                .merge(labels, on=pair, how="left", validate="1:1"))
    if (keys.target.notna().sum() != len(labels) or not labels.target.gt(0).all()
            or not keys.split.isin(["fit", "validation", "test"]).all()):
        raise ValueError("Unmatched labels or missing split")
    parts = {}
    for tag in ("fit", "validation", "test"):
        pick = keys.split.eq(tag).to_numpy()
        k = keys.loc[pick].reset_index(drop=True)
        panel = pack_panel(x[pick], k, stocks=stocks, active=active[pick])
        parts[tag] = panel, k.target.to_numpy(float) * 1e4, k
    return parts
