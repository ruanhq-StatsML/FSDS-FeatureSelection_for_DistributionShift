"""TDSRec (PIIR/TDSRec-dataset) data digestion: whole-session sampling per day, 206 raw fields -> 278 features.

Raw fields: user (7 categorical f_u_c_*, 59 numerical-bucket f_u_n_*, 35 sequential f_u_s_*) and item (11 f_i_c_*,
93 f_i_n_*, 1 f_i_s_*). A session is 12 consecutive rows; user fields are constant within it.
Derived features (278): 18 categorical ids + 152 ordinal buckets (kept as is) + for each of the 36 sequential fields
{length, diversity (number of distinct tokens), most recent token (a categorical id)}.
Outputs under --out: raw_day_XX.parquet (sampled raw rows), day_XX.parquet (processed), feature_manifest.csv,
daily_summary.csv, feature_profile.csv.  get_xy(df, manifest, ...) returns the numeric design matrix: categorical ids are
frequency-encoded with a mapping fitted on the pooled batches (the id values themselves carry no order).
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(HERE, "..", "data", "tdsrec", "raw")
LABELS = ["click", "add_to_cart", "purchase"]
SESSION_LEN = 12


def raw_columns(names):
    return [n for n in names if n.startswith("f_")]


def sample_day(path, n_sessions, seed):
    """Whole sessions: draw session indices at random, keep all 12 rows of each."""
    f = pq.ParquetFile(path)
    n_rows = f.metadata.num_rows
    assert n_rows % SESSION_LEN == 0, "unexpected shard layout"
    n_all = n_rows // SESSION_LEN
    rng = np.random.default_rng(seed)
    sid = np.sort(rng.choice(n_all, size=min(n_sessions, n_all), replace=False))
    rows = (sid[:, None] * SESSION_LEN + np.arange(SESSION_LEN)[None]).ravel()
    parts, start = [], 0
    for g in range(f.metadata.num_row_groups):
        m = f.metadata.row_group(g).num_rows
        lo, hi = np.searchsorted(rows, [start, start + m])
        if hi > lo:
            parts.append(f.read_row_group(g).take(pa.array(rows[lo:hi] - start)))
        start += m
    sub = pa.concat_tables(parts)
    return sub, np.repeat(sid, SESSION_LEN)


def digest(sub, sid, day):
    """Raw arrow table -> processed dataframe with 278 features (+ labels, session id, day)."""
    names = sub.column_names
    out = {"day": np.full(sub.num_rows, day, dtype=np.int16), "session": sid.astype(np.int64)}
    for lab in LABELS:
        out[lab] = np.asarray(sub[lab].to_numpy(zero_copy_only=False)).astype(np.int8)
    manifest = []
    for c in raw_columns(names):
        col = sub[c]
        kind = c.split("_")[2]
        lst = col.to_pylist()
        if kind in ("c", "n"):
            out[c] = np.array([x[0] if x is not None and len(x) else -1 for x in lst], dtype=np.int64)
            manifest.append((c, c, "categorical" if kind == "c" else "bucket", "raw"))
        else:
            out[f"{c}__len"] = np.array([0 if x is None else len(x) for x in lst], dtype=np.int32)
            out[f"{c}__nuniq"] = np.array([0 if x is None else len(set(x)) for x in lst], dtype=np.int32)
            out[f"{c}__last"] = np.array([x[0] if x is not None and len(x) else -1 for x in lst], dtype=np.int64)
            manifest += [
                (c, f"{c}__len", "bucket", "len"),
                (c, f"{c}__nuniq", "bucket", "diversity"),
                (c, f"{c}__last", "categorical", "recent"),
            ]
    return pd.DataFrame(out), pd.DataFrame(manifest, columns=["raw_field", "feature", "type", "derivation"])


def get_xy(df, manifest, label="click", freq_ref=None):
    """Numeric X (n x 278), y, session ids. Categorical ids -> log(1 + pooled frequency) with `freq_ref` (list of dfs)."""
    cat = manifest.feature[manifest.type == "categorical"].tolist()
    num = manifest.feature[manifest.type == "bucket"].tolist()
    ref = pd.concat(freq_ref if freq_ref is not None else [df])
    X = np.empty((len(df), len(cat) + len(num)), dtype=np.float32)
    for j, c in enumerate(cat):
        vc = ref[c].value_counts()
        X[:, j] = np.log1p(df[c].map(vc).fillna(0).to_numpy())
    X[:, len(cat) :] = df[num].to_numpy(dtype=np.float32)
    names = [f"{c}|freq" for c in cat] + num
    return X, df[label].to_numpy(), df["session"].to_numpy(), names


def load_days(out, days):
    return {d: pd.read_parquet(os.path.join(out, f"day_{d:02d}.parquet")) for d in days}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7])
    ap.add_argument("--sessions-per-day", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--raw-dir", default=RAW_DIR)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    summ, prof, manifest = [], [], None
    for d in a.days:
        path = os.path.join(a.raw_dir, f"day_{d:02d}.parquet")
        sub, sid = sample_day(path, a.sessions_per_day, a.seed + d)
        pq.write_table(sub, os.path.join(a.out, f"raw_day_{d:02d}.parquet"))
        df, manifest = digest(sub, sid, d)
        df.to_parquet(os.path.join(a.out, f"day_{d:02d}.parquet"))
        summ.append(
            dict(day=d, sessions=df.session.nunique(), rows=len(df), **{f"rate_{l}": df[l].mean() for l in LABELS})
        )
        feats = manifest.feature.tolist()
        p = pd.DataFrame({"feature": feats, "day": d, "n_unique": [df[f].nunique() for f in feats]})
        p["mean"] = [df[f].mean() if t == "bucket" else np.nan for f, t in zip(feats, manifest.type)]
        p["sd"] = [df[f].std() if t == "bucket" else np.nan for f, t in zip(feats, manifest.type)]
        prof.append(p)
        print(
            f"day {d}: {len(df)} rows, click {df.click.mean():.3f} cart {df.add_to_cart.mean():.4f} buy {df.purchase.mean():.4f}",
            flush=True,
        )
    manifest.to_csv(os.path.join(a.out, "feature_manifest.csv"), index=False)
    pd.DataFrame(summ).to_csv(os.path.join(a.out, "daily_summary.csv"), index=False)
    pd.concat(prof).to_csv(os.path.join(a.out, "feature_profile.csv"), index=False)
    print(f"features: {len(manifest)} from {manifest.raw_field.nunique()} raw fields")


if __name__ == "__main__":
    main()
