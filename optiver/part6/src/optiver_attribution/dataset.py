"""Rebuild the posted Part 6 sample in memory and align two independent 300s feature sets."""

from pathlib import Path
import hashlib
import json
import pandas as pd
import numpy as np

KEY = ["stock_id", "time_id"]
T = "seconds_in_bucket"


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def aggregate(d, start, end):
    # First second of each view lacks a prior quote within the view.
    # Do not import previous-window rolling statistics or any forward columns.
    keep = KEY + [
        T,
        "size",
        "order_count",
        "r_wap",
        "r_mid",
        "spread_prev",
        "depth_prev",
        "obi_prev",
        "wap_bias_bp",
        "pressure",
        "signed_pressure",
        "depth_change",
        "alignment",
    ]
    x = d.loc[d[T].gt(start) & d[T].lt(end), keep].copy()
    assert np.isfinite(x.to_numpy()).all()
    x["sq"] = x.r_wap**2
    x["sqmid"] = x.r_mid**2
    x["sq_end"] = x.sq.where(x[T] >= end - 60, 0.0)
    x["dip"] = x.depth_change.clip(upper=0.0).abs()
    x["imb"] = x.obi_prev.abs()
    x["bias"] = x.wap_bias_bp.abs()
    x["flow"] = np.sign(x.signed_pressure) * x["size"]
    x["over"] = x.pressure.gt(1.0).astype(float)
    x["path"] = x.r_mid.abs()
    x["peak"] = x.r_wap.abs()
    g = x.groupby(KEY, observed=True, sort=True)
    z = g.agg(
        n=(T, "size"),
        volume=("size", "sum"),
        orders=("order_count", "sum"),
        avg_size=("size", "mean"),
        depth=("depth_prev", "mean"),
        spread=("spread_prev", "mean"),
        imbalance=("imb", "mean"),
        mean_obi=("obi_prev", "mean"),
        aligned=("alignment", "mean"),
        wap_bias=("bias", "mean"),
        depth_loss=("dip", "mean"),
        pressure=("pressure", "mean"),
        signed_pressure=("signed_pressure", "mean"),
        peak_pressure=("pressure", "max"),
        high_pressure_rate=("over", "mean"),
        flow=("flow", "sum"),
        trade_rv=("sq", "sum"),
        mid_rv=("sqmid", "sum"),
        end60_rv=("sq_end", "sum"),
        max_move=("peak", "max"),
        abs_path=("path", "sum"),
        net_move=("r_mid", "sum"),
    )
    z["flow_imbalance"] = abs(z.pop("flow")) / z.volume
    z["active_share"] = z.pop("n") / (end - start - 1)
    for name in ("trade_rv", "mid_rv", "end60_rv"):
        z[name] = np.sqrt(z[name])
    assert np.isfinite(z.to_numpy()).all()
    return z.reset_index()


def prepare(input_dir, labels_path, dest="data"):
    """Build the four reproducible views from local Part 6 Parquet files and train.csv."""
    out = Path(dest)
    out.mkdir(exist_ok=True, parents=True)
    mf = (
        pd.read_csv(Path(__file__).with_name("manifest.csv"))
        .query("part==6")
        .sort_values("stock_id")
    )
    assert mf.stock_id.tolist() == [
        96,
        97,
        98,
        99,
        100,
        101,
        102,
        103,
        104,
        105,
        107,
        108,
        109,
        110,
    ]
    labels = pd.read_csv(Path(labels_path), usecols=KEY + ["target"])
    labels = (
        labels[labels.stock_id.isin(mf.stock_id)]
        .sort_values(KEY)
        .reset_index(drop=True)
    )
    assert not labels.duplicated(KEY).any() and labels.target.gt(0).all()
    ids = np.sort(labels.time_id.unique())
    assert len(ids) == 3830
    np.random.default_rng(20270101).shuffle(ids)
    split = pd.DataFrame(
        {
            "time_id": ids,
            "split": np.repeat(["fit", "validation", "test"], [2681, 383, 766]),
        }
    )
    split.to_csv(out / "time_split.csv", index=False)
    labels = labels.merge(split, on="time_id", validate="m:1")
    part, early, late = [], [], []
    for f in mf.itertuples():
        path = Path(input_dir) / f.file
        if digest(path) != f.sha256:
            raise ValueError(f"{f.file}: Part 6 checksum mismatch")
        d = pd.read_parquet(path)
        assert (
            len(d) == f.rows
            and d.stock_id.eq(f.stock_id).all()
            and len(d.columns) == 43
        )
        a = d.loc[d.window_seconds.eq(200)].copy()
        b = d.loc[d.window_seconds.eq(600)].copy()
        assert len(a) == f.window_200 and len(b) == f.window_600
        assert not b.duplicated(KEY + [T]).any()
        pd.testing.assert_frame_equal(
            a[KEY + [T]].reset_index(drop=True),
            b.loc[b[T] < 200, KEY + [T]].reset_index(drop=True),
        )
        part.append(a)
        early.append(aggregate(b, 0, 300))
        late.append(aggregate(b, 300, 600))
        print("checked", f.stock_id, len(a), len(b), flush=True)
    z = pd.concat(part, ignore_index=True).merge(labels, on=KEY, validate="m:1")
    assert len(z) == 1219468
    z = z.sort_values(KEY, kind="stable", ignore_index=True)
    n = len(z) // 2
    key = z.loc[n - 1, KEY].tolist()
    cut = key == z.loc[n, KEY].tolist()
    x = z.iloc[:n].copy()
    future = [c for c in x if "future" in c]
    assert len(future) == 10
    for c in future:
        assert (x[c].isna() == (x[T] + int(c.split("_")[-1]) >= 200)).all()
    x[KEY + [T, "target", "split"] + future].to_parquet(
        out / "posted.parquet", index=False
    )
    # A corrected 200s benchmark drops a single incomplete trailing bucket, if any.
    a = x.loc[~x[KEY].eq(key).all(axis=1)] if cut else x
    clean = aggregate(a, 0, 200).merge(labels, on=KEY, validate="1:1")
    clean.to_parquet(out / "clean200.parquet", index=False)
    h0 = pd.concat(early, ignore_index=True)
    h1 = pd.concat(late, ignore_index=True)
    common = (
        labels.merge(h0[KEY], on=KEY, validate="1:1")
        .merge(h1[KEY], on=KEY, validate="1:1")
        .sort_values(KEY)
    )
    for name, d in [("early", h0), ("late", h1)]:
        frame = (
            common.merge(d, on=KEY, validate="1:1")
            .sort_values(KEY)
            .reset_index(drop=True)
        )
        assert frame.stock_id.nunique() == 14
        frame.to_parquet(out / (name + ".parquet"), index=False)
    summary = dict(
        part6_ids=mf.stock_id.tolist(),
        stock_time_labels=len(labels),
        all200=len(z),
        posted_rows=len(x),
        posted_stock_counts=x.stock_id.value_counts().sort_index().to_dict(),
        posted_keys=len(x.drop_duplicates(KEY)),
        last_key=[int(i) for i in key],
        partial=bool(cut),
        posted_key_split=x.drop_duplicates(KEY).split.value_counts().to_dict(),
        posted_row_split=x.split.value_counts().to_dict(),
        clean200_keys=len(clean),
        raw600=int(mf.window_600.sum()),
        early=len(h0),
        late=len(h1),
        paired=len(common),
        paired_split=common.split.value_counts().to_dict(),
        times=common.time_id.nunique(),
        feature_count=len(h0.columns) - 2,
    )
    print("AUDIT7|" + json.dumps(summary))
    (out / "audit.json").write_text(json.dumps(summary, indent=2))

    return summary
