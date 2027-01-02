"""Exploratory test subgroups from two intact GitHub Actions ZIP files.

python silent_subgroups.py optiver-part6-joined-bars.zip joined-vs-original.zip

Intervals are conditional on the primary fitted models. Each bootstrap draw
resamples entire time IDs among the time IDs represented in that subgroup.
No subgroup is used in training or checkpoint selection.
"""
import argparse
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd

from compare_joined import KEY, MODELS, SEED


def read(z, name, columns=None):
    return pd.read_parquet(BytesIO(z.read(name + ".parquet")), columns=columns)


def group_summary(frame, view, label, pick, losses):
    chosen = frame.loc[pick]
    _, idx = np.unique(chosen.time_id.to_numpy(), return_inverse=True)
    n = int(idx.max()) + 1
    values = losses[pick].reshape(len(chosen), -1)
    totals = np.zeros((n, 1 + values.shape[1]))
    np.add.at(totals, idx, np.column_stack([np.ones(len(chosen)), values]))
    # Columns of losses are model, arm, seed. Only bootstrap the main seed.
    primary = totals[:, 1:].reshape(n, len(MODELS), 2, 3)[:, :, :, 0]
    sample = np.column_stack([totals[:, 0], primary.reshape(n, -1)])
    rng = np.random.default_rng(SEED + 17)
    draws = []
    for _ in range(50):
        draws.append(sample[rng.integers(n, size=(100, n))].sum(1))
    out = np.concatenate(draws)
    sims = np.sqrt(out[:, 1:] / out[:, :1]).reshape(5000, len(MODELS), 2)
    bounds = np.quantile(sims[:, :, 0] - sims[:, :, 1], [.025, .975], axis=0)
    scores = np.sqrt(losses[pick].mean(0))
    for i, model in enumerate(MODELS):
        masked, full = scores[i]
        delta = masked - full
        yield dict(view=view, model=model, group=label, n=len(chosen), time_ids=n,
                   masked=masked[0], full=full[0], delta=delta[0],
                   lo=bounds[0, i], hi=bounds[1, i],
                   mean_delta=delta.mean(), positive_seeds=int((delta > 0).sum()))


def summarize(bars, predictions, view):
    arms = [read(predictions, f"{view}_{arm}") for arm in ("masked", "full")]
    metadata = KEY + ["silent_bars", "missing_bars"]
    pd.testing.assert_frame_equal(arms[0][metadata], arms[1][metadata], check_exact=True)
    d = arms[1][metadata]
    pair = KEY[:2]
    raw = read(bars, view, pair + ["bar_id", "has_trade", "has_book", "mid_rv"])
    assert not raw.duplicated(pair + ["bar_id"]).any()
    silent = raw.has_book & ~raw.has_trade
    counts = raw.assign(quiet=silent, changed=silent & raw.mid_rv.gt(0)).groupby(pair)[
        ["quiet", "changed"]].sum().reindex(pd.MultiIndex.from_frame(d[pair]))
    np.testing.assert_array_equal(counts.quiet, d.silent_bars)
    q = counts.quiet.to_numpy()
    moving = counts.changed.to_numpy() > 0
    groups = {"none": q == 0, "any": q > 0, "three_plus": q >= 3,
              "quiet_with_mid_move": moving, "quiet_without_mid_move": (q > 0) & ~moving}
    y = d.target.to_numpy() * 1e4
    losses = np.empty((len(d), len(MODELS), 2, 3))
    for i, model in enumerate(MODELS):
        for j, arm in enumerate(arms):
            for k in range(3):
                losses[:, i, j, k] = (arm[f"{model}_{SEED+k}"].to_numpy()/y-1)**2
    for name, pick in groups.items():
        yield from group_summary(d, view, name, pick, losses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bars")
    parser.add_argument("predictions")
    args = parser.parse_args()
    with ZipFile(args.bars) as b, ZipFile(args.predictions) as p:
        result = pd.DataFrame([r for v in ("early", "late") for r in summarize(b, p, v)])
    result.to_csv("silent_subgroups.csv", index=False)
    print(result.round(6).to_string(index=False))
