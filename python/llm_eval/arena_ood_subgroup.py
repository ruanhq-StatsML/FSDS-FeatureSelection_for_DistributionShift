"""OOD-tilted auditing on Arena human-vs-judge pairs: coverage under distribution shift.

Reference = first 25% of the (ordered) pool, history = next 25% (audited, used to fit the calibrated
judge proxy and the residual-variance model), target = last 50%. Ordering by time or by a metadata
axis (prompt_len, ...) which creates a real covariate shift between history and target.
Inclusion probabilities p_i ~ sqrt(v(X_i)) * (1 + lam * ood_rank_i), mixed with uniform;
estimator is the Poisson IPW-PPI, design-unbiased for any proxy.
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ood_eval.realdata import subgroup_rep
from ood_ppi import domain_ood_score
from run_arena import PAIRS, JUDGES, load_pair, calibrate_binary, reorder


def setup(a, pair, judge, seed=0):
    df, X, y = reorder(*load_pair(Path(a.data_dir), pair), a.order)
    N = len(y); ref, hist, tgt = np.split(np.arange(N), [int(.25 * N), int(.5 * N)])
    f = df[judge].to_numpy(float)
    g = calibrate_binary(f[ref], y[ref], f)
    meta = np.c_[X, f]
    h = np.r_[ref, hist]
    v = RandomForestRegressor(200, min_samples_leaf=10, random_state=seed, n_jobs=1).fit(meta[h], (y[h] - g[h]) ** 2)
    vh = np.clip(v.predict(meta[tgt]), 0, None)
    u_v = np.sqrt(vh + .1 * vh.mean() + 1e-12)
    ood, _, auc = domain_ood_score(X[ref], X[tgt], seed=seed)
    return tgt, y, {"All": g[tgt]}, u_v, ood, auc, float(np.corrcoef(ood, (y[tgt] - g[tgt]) ** 2)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/arena"); ap.add_argument("--out", default="results/arena_subgroup")
    ap.add_argument("--order", default="prompt_len"); ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--budgets", type=int, nargs="+", default=[100, 200])
    a = ap.parse_args(); rows, info = [], []
    for pair in PAIRS:
        for judge in JUDGES:
            name = f"{pair}/{judge}"; tgt, y, prox, u_v, ood, auc, rho = setup(a, pair, judge)
            info.append(dict(dataset=name, pool=len(tgt), domain_auc=auc, ood_resid_corr=rho))
            res = Parallel(n_jobs=a.jobs)(delayed(subgroup_rep)(name, s, y, tgt, prox, u_v, ood, a.budgets) for s in range(a.reps))
            rows += [r for rs in res for r in rs]
    df = pd.DataFrame(rows); dec = [f"cov_d{k}" for k in range(10)]
    out = df.groupby(["dataset", "budget", "method"], sort=False).agg(**{c: (c, "mean") for c in ["cov_all", "w_all", "cov_top20", "w_top20", "n_top20", *dec]}).reset_index()
    out["cov_worst_decile"] = out[dec].min(axis=1)
    base = out[out.method == "PPI uniform"].set_index(["dataset", "budget"])["w_top20"]
    out["w_top20_vs_uniform"] = [r.w_top20 / base.loc[(r.dataset, r.budget)] for r in out.itertuples()]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    out.round(3).to_csv(Path(a.out) / f"subgroup_{a.order}.csv", index=False)
    pd.DataFrame(info).round(3).to_csv(Path(a.out) / f"info_{a.order}.csv", index=False)
    print(pd.DataFrame(info).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
