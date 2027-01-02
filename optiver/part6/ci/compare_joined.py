"""Pair all predictions by key, then resample whole held-out time IDs.

Use from the parent directory of predictions/. Each Parquet contains target in
original units and predictions in bp. Positive deltas mean lower RMSPE with
the full book. Confidence intervals condition on the fitted models and split.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

SEED = 20270101
KEY = ["stock_id", "time_id", "target"]
ARMS = ("old", "masked", "full")
MODELS = ("registry_rf", "weighted_rf", "transformer_itransformer")
B = 5000


def compare(frame, columns, seed):
    y = frame.target.to_numpy(float) * 1e4
    loss = (frame[columns].to_numpy(float) / y[:, None] - 1) ** 2
    assert np.isfinite(loss).all()
    score = np.sqrt(loss.mean(0))
    _, group = np.unique(frame.time_id.to_numpy(), return_inverse=True)
    n = int(group.max()) + 1
    sums = np.zeros((n, len(columns) + 1))
    np.add.at(sums, group, np.column_stack([loss, np.ones(len(y))]))
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(B // 100):
        total = sums[rng.integers(n, size=(100, n))].sum(1)
        boot.append(np.sqrt(total[:, :-1] / total[:, -1:]))
    return score, np.concatenate(boot)


def main(folder=Path("predictions")):
    scores, stability, subsets, coverage, timing = [], [], [], [], []
    master = None
    for view in ["early", "late"]:
        p = {arm: pd.read_parquet(folder / f"{view}_{arm}.parquet") for arm in ARMS}
        if master is None:
            master = p["old"][KEY].copy()
        for df in p.values():
            pd.testing.assert_frame_equal(master, df[KEY], check_exact=True)
        assert len(master) == 10712 and master.time_id.nunique() == 766
        assert not master.duplicated(KEY[:2]).any()
        silent = p["full"].silent_bars
        assert silent.equals(p["masked"].silent_bars)
        coverage.append(dict(view=view, n=len(master), histories_with_silence=int(silent.gt(0).sum()),
                             book_only_bars=int(silent.sum()),
                             empty_bars=int(p["full"].missing_bars.sum())))
        print("COVER|" + json.dumps(coverage[-1]))
        for model in MODELS:
            z = master.copy()
            for arm in ARMS:
                z[arm] = p[arm][f"{model}_{SEED}"]
            score, boot = compare(z, list(ARMS), SEED + 17)
            row = dict(view=view, model=model, **dict(zip(ARMS, score)))
            for i, name in [(0, "total"), (1, "silent")]:
                delta = score[i] - score[2]
                lo, hi = np.quantile(boot[:, i] - boot[:, 2], [.025, .975])
                row.update({name: delta, name+"_pct": 100*delta/score[i],
                            name+"_lo": lo, name+"_hi": hi})
            scores.append(row)
            print("COMPARISON|" + json.dumps(row))
            for seed in range(SEED, SEED+3):
                y = z.target.to_numpy(float)*1e4
                mask, full = [np.sqrt(np.mean((p[a][f"{model}_{seed}"].to_numpy()/y-1)**2))
                              for a in ["masked", "full"]]
                stability.append(dict(view=view, model=model, seed=seed, masked=mask, full=full,
                                      silent=mask-full))
            print("SEEDS|" + json.dumps([view, model, [r["silent"] for r in stability[-3:]]]))
            for label, pick in [("none", silent.eq(0)), ("any", silent.gt(0)),
                                ("one_two", silent.between(1,2)), ("three_plus", silent.ge(3))]:
                part = z.loc[pick]
                if part.empty:
                    continue
                loss = (part[list(ARMS)].to_numpy() / (part.target.to_numpy()[:, None]*1e4)-1)**2
                old, masked, full = np.sqrt(loss.mean(0))
                subsets.append(dict(view=view, model=model, group=label, n=len(part), old=old,
                                    masked=masked, full=full, silent=masked-full))
                print("SUBSET|" + json.dumps(subsets[-1]))
    for model in MODELS:
        z = master.copy()
        for view in ("early", "late"):
            z[view] = pd.read_parquet(folder / f"{view}_full.parquet")[f"{model}_{SEED}"]
        point, boot = compare(z, ["early", "late"], SEED + 17)
        lo, hi = np.quantile(boot[:, 0]-boot[:, 1], [.025, .975])
        timing.append(dict(model=model, early=point[0], late=point[1], early_minus_late=point[0]-point[1],
                           pct=100*(1-point[1]/point[0]), lo=lo, hi=hi))
        print("TIMING|" + json.dumps(timing[-1]))
    for name, rows in [("comparison", scores), ("seeds", stability), ("subgroups", subsets),
                       ("coverage", coverage), ("timing", timing)]:
        pd.DataFrame(rows).to_csv(folder / (name+".csv"), index=False)


if __name__ == "__main__":
    main()
