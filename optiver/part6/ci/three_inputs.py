"""Three disjoint windows in the verified Part 6 release. Run from repo root."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "part6/src")]
from build_features import SOURCE, download
from optiver_attribution.dataset import aggregate, digest, KEY, T

SEED = 20270101
WINDOWS = {"A": (1, 100), "B": (101, 300), "C": (301, 599),
           "B100": (101, 200), "C100": (301, 400)}


def view(x, lo, hi):
    # aggregate uses strict bounds and a local 60s tail. Drop the tail and extrema.
    v = aggregate(x, lo-1, hi+1).drop(columns=["peak_pressure", "max_move", "end60_rv"])
    span = hi-lo+1
    for col in ("volume", "orders", "abs_path"):
        v[col+"_per_s"] = v.pop(col)/span
    for col in ("trade_rv", "mid_rv", "net_move"):
        v[col+"_100s"] = v.pop(col)*np.sqrt(100/span)
    v["active_share"] = v.active_share.round(2)
    return v


def main():
    out = Path("three")
    out.mkdir(exist_ok=True)
    m = pd.read_csv(ROOT/"part6/src/optiver_attribution/manifest.csv").query("part == 6")
    labels = pd.read_csv(download(SOURCE["train"], Path("train.csv")), usecols=KEY+["target"])
    labels = labels[labels.stock_id.isin(m.stock_id)].copy()
    assert len(m)==14 and not labels.duplicated(KEY).any() and labels.target.gt(0).all()
    ids = np.sort(labels.time_id.unique())
    assert len(ids)==3830
    np.random.default_rng(SEED).shuffle(ids)
    split = pd.DataFrame(dict(time_id=ids, split=np.repeat(["fit","validation","test"],[2681,383,766])))
    labels = labels.merge(split,on="time_id",validate="m:1")
    chunks = {k:[] for k in WINDOWS}
    stats = {k:0 for k in WINDOWS}
    for f in m.itertuples():
        path = Path("input")/f.file
        assert digest(path)==f.sha256
        b = pd.read_parquet(path, filters=[("window_seconds","==",600)])
        assert len(b)==f.window_600 and b.stock_id.eq(f.stock_id).all()
        assert b[T].between(1,599).all() and not b.duplicated(KEY+[T]).any()
        for k,(lo,hi) in WINDOWS.items():
            stats[k] += int(b[T].between(lo,hi).sum())
            chunks[k].append(view(b,lo,hi))
    assert sum(stats[k] for k in "ABC")==m.window_600.sum()
    frames = {k:pd.concat(v,ignore_index=True) for k,v in chunks.items()}
    audit = dict(spans=WINDOWS, trades=stats, labels=len(labels),
                 keys={k:len(v) for k,v in frames.items()},stocks=m.stock_id.tolist())
    for tag, keys in [("main",["A","B","C"]), ("equal",["A","B100","C100"])]:
        common = labels
        for k in keys:
            common = common.merge(frames[k][KEY],on=KEY,validate="1:1")
        common = common.sort_values(KEY).reset_index(drop=True)
        assert common.stock_id.nunique()==14
        audit[tag] = dict(n=len(common), times=common.time_id.nunique(),
                          split=common.split.value_counts().to_dict())
        for letter,k in zip("ABC",keys):
            z = common.merge(frames[k],on=KEY,validate="1:1")
            pd.testing.assert_frame_equal(z[common.columns],common)
            assert np.isfinite(z.drop(columns="split").values).all()
            z.to_parquet(out/f"{tag}_{letter}.parquet",index=False)
    print("AUDIT|"+json.dumps(audit),flush=True)
    (out/"audit.json").write_text(json.dumps(audit,indent=2))


if __name__=="__main__":
    main()
