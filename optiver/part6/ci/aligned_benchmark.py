"""Same 14 stocks and label split as the Part 6 single-stock experiment.

Run from the repository root with PYTHONPATH=python:optiver/part6/src.
input/ contains the Part 6 shards. data/ holds the frozen paired observations.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from optiver_attribution.forest import build_panel, STARTS
from optiver_attribution import dataset
from aligned_attention import pack_panel, train

KEY = ["stock_id", "time_id"]
SEED = 20270101


def load_view(folder, data, view):
    ref = pd.read_parquet(data / f"{view}.parquet", columns=KEY+["target", "split"])
    assignment = pd.read_csv(data / "time_split.csv")
    manifest = pd.read_csv(Path(dataset.__file__).with_name("manifest.csv")).query("part==6")
    stocks = np.sort(manifest.stock_id.unique())
    begin = STARTS[view]
    # Determine usable histories from this half alone, including peers with
    # no paired target. Never use membership in the other half as a key mask.
    observed = []
    for shard in manifest.itertuples():
        rows = pd.read_parquet(folder / shard.file, columns=KEY,
                               filters=[("window_seconds", "=", 600),
                                        ("seconds_in_bucket", ">", begin),
                                        ("seconds_in_bucket", "<", begin+300)])
        observed.append(rows.drop_duplicates())
    keys = pd.concat(observed, ignore_index=True).sort_values(KEY).reset_index(drop=True)
    x, names = build_panel(folder, keys, view)
    keys = keys.merge(assignment, on="time_id", how="left", validate="m:1")
    keys = keys.merge(ref[KEY+["target"]], on=KEY, how="left", validate="1:1")
    assert keys.split.notna().all() and x.shape == (len(keys),10,21) and len(stocks)==14
    assert ref.target.gt(0).all() and ref.groupby("time_id").split.nunique().max()==1
    pd.testing.assert_frame_equal(keys.loc[keys.target.notna(), ref.columns].reset_index(drop=True),
                                  ref.reset_index(drop=True), check_exact=True, check_dtype=False)
    active = x[..., names.index("active_share")] > 0
    parts = {}
    for tag in ("fit","validation","test"):
        sel = keys.split.eq(tag).to_numpy()
        part = keys.loc[sel].reset_index(drop=True)
        panel = pack_panel(x[sel], part, stocks=stocks, active=active[sel])
        y = part.target.to_numpy(float)*1e4
        parts[tag] = panel, y, part
        print("ALIGN", view, tag, panel.x.shape, "supervised", np.isfinite(y).sum(),
              "peer_only", np.isnan(y).sum(), "missing", (~panel.present).sum(),
              "empty_bar", int((panel.present[:,None] & ~panel.active).sum()), flush=True)
    assert np.isfinite(parts["fit"][1]).sum() == 37479
    assert np.isfinite(parts["test"][1]).sum() == 10712
    assert len(parts["test"][0].times) == 766
    return parts


def paired_delta(frame, baseline):
    # Each resampled unit contains the complete cross-section of one time_id.
    y = frame.target_bp
    errors = pd.DataFrame(dict(a=(frame.cross/y-1)**2, b=(frame[baseline]/y-1)**2,
                               n=1)).groupby(frame.time_id).sum().to_numpy()
    rng = np.random.default_rng(SEED+19)
    def delta(v):
        return np.sqrt(v[...,0]/v[...,2]) - np.sqrt(v[...,1]/v[...,2])
    reps = []
    for _ in range(20):
        indices = rng.integers(len(errors), size=(100,len(errors)))
        reps.append(delta(errors[indices].sum(axis=1)))
    lo, hi = np.quantile(np.concatenate(reps), [.025,.975])
    return dict(baseline=baseline, delta=float(delta(errors.sum(0))),
                low=float(lo), high=float(hi))


def benchmark(view, folder, data, out):
    parts = load_view(folder, data, view)
    tr, y, _ = parts["fit"]
    va, yv, _ = parts["validation"]
    te, yt, keys = parts["test"]
    keep = np.isfinite(yt)
    scores = keys.loc[keep, KEY].copy().reset_index(drop=True)
    scores["target_bp"] = yt[keep]
    summary = []
    for name, mode in (("plain",None), ("self_only",False), ("cross",True)):
        state, pred = train(tr, y, te, val=(va,yv), seed=SEED, epochs=5, batch_size=18,
                            width=32, heads=4, layers=1, lr=.002, dropout=.1,
                            loss="rmspe", cross_stock=mode)
        p, truth = pred[keep], yt[keep]
        scores[name] = p
        result = dict(view=view, model=name, n=len(p), best_epoch=state["best_epoch"],
                      params=sum(par.numel() for par in state["model"].parameters()),
                      validation=state["val_score"], rmspe=float(np.sqrt(np.mean((p/truth-1)**2))),
                      mae_bp=float(np.mean(np.abs(p-truth))))
        print("SCORE|"+json.dumps(result), flush=True)
        summary.append(result)
    assert summary[1]["params"] == summary[2]["params"]
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(summary).to_csv(out / f"scores_{view}.csv",index=False)
    contrasts = [dict(view=view, **paired_delta(scores,k)) for k in ("plain","self_only")]
    for contrast in contrasts:
        print("PAIRED|"+json.dumps(contrast), flush=True)
    pd.DataFrame(contrasts).to_csv(out / f"deltas_{view}.csv",index=False)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("input"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("scores"))
    parser.add_argument("--view", choices=("early","late","both"), default="both")
    args = parser.parse_args()
    torch.set_num_threads(3)
    prev = None
    for view in (["early","late"] if args.view == "both" else [args.view]):
        df = benchmark(view,args.input,args.data,args.out)
        if prev is not None:
            pd.testing.assert_frame_equal(df[KEY+["target_bp"]], prev, check_exact=True)
        prev = df[KEY+["target_bp"]]
