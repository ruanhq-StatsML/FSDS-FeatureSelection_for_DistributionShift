"""10 real UCI datasets, changing evaluation pools, pointwise finite-pool CIs.

python benchmark.py --repeats 50 --budgets 25 50 100 --waves 4
Gold scores simulate human audits and are hidden from acquisition policies.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from ood_ppi import (domain_ood_score, historical_lambda, uniform_ppi,
                     proactive_ppi, neyman_ppi)

# UCI identifier, target column, covariate ordering axis (None = real time/order)
DATASETS = {
    "adult": (2, "income", "age"),
    "bank_marketing": (222, "y", None),
    "spambase": (94, "Class", "capital_run_length_average"),
    "magic_gamma": (159, "class", "fLength"),
    "online_shoppers": (468, "Revenue", "ProductRelated"),
    "wine_quality": (186, "quality", "alcohol"),
    "dry_bean": (602, "Class", "Area"),
    "letter_recognition": (59, "lettr", "width"),
    "htru2": (372, "class", "Profile_mean"),
    "occupancy": (357, "Occupancy", None),
}
METHODS = ("Human-SRS", "PPI", "PPI++-historical", "Active-uncertainty",
           "Active-residual", "OOD-only", "OOD-guided", "OOD-adaptive", "OOD-gated", "Stratified-PPI")
POLICIES = dict(zip(METHODS[3:9], ("uncertainty", "residual", "ood_only", "ood_residual", "ood_adaptive", "ood_gated")))


def load_dataset(name, data_dir):
    uid, target, axis = DATASETS[name]
    path = data_dir / f"uci_{uid}.csv"
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        urlretrieve(f"https://archive.ics.uci.edu/static/public/{uid}/data.csv", path)
    df = pd.read_csv(path).dropna(subset=[target]).reset_index(drop=True)
    if name == "occupancy":
        df = df.sort_values("date", kind="stable").drop(columns=["date", "id"]).reset_index(drop=True)
        # The repository concatenates text files; repeated header rows make
        # numeric columns parse as strings even after dropping missing targets.
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # Wine originally ordinal; use quality >= 6 as the binary classification task.
    y = (df[target] >= 6).astype(int) if name == "wine_quality" else df[target].astype(str)
    # Adult's original test-file labels include a trailing period.
    if name == "adult":
        y = y.str.strip().str.rstrip(".")
    X = df.drop(columns=target).copy()
    for c in X.select_dtypes(exclude="number"):
        X[c] = X[c].fillna("__missing__").astype(str).replace("?", "__missing__")
    return X, np.asarray(y), axis


def ordered_splits(X, axis, waves, seed, cap, scenario="drift"):
    """Disjoint training, reference-audit and evaluation cohorts.
    Covariate-shift stress test sorts by a noisy FEATURE rank, never by Y.
    For the two time-ordered datasets, preserve chronology. IID is an ablation.
    """
    rng = np.random.default_rng(seed); n = len(X)
    if scenario == "iid":
        ix = rng.permutation(n)
    elif axis is None:
        ix = np.arange(n)
    else:
        x = X[axis].fillna(X[axis].median()).to_numpy()
        ix = np.argsort(rankdata(x)/n + rng.normal(0, .25, n))
    train, hist, *later = np.split(ix, [int(.4*n), int(.6*n)] +
                                    [int((.6+.4*i/waves)*n) for i in range(1, waves)])
    # Cap compute cost by random sampling WITHIN each disjoint time/shift segment.
    cut = lambda z, k: rng.choice(z, min(len(z), k), replace=False)
    return cut(train, 5500), cut(hist, 2200), [cut(x, cap) for x in later]


def prepare_pools(name, data_dir, waves, cap, seed, scenario, metric, judge_drift=0., include_fsds=False):
    X, y, axis = load_dataset(name, data_dir)
    tr, hist, pools = ordered_splits(X, axis, waves, seed, cap, scenario)
    num = list(X.select_dtypes(include="number").columns); cat = [c for c in X if c not in num]
    pre = ColumnTransformer([("num", SimpleImputer(strategy="median"), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5,
                                                   sparse_output=False), cat)])
    z_train = pre.fit_transform(X.iloc[tr]); z_hist = pre.transform(X.iloc[hist])
    model = RandomForestClassifier(n_estimators=100, min_samples_leaf=4, n_jobs=2, random_state=seed)
    model.fit(z_train, y[tr])

    def meta(z, labels):
        p = model.predict_proba(z); prediction = model.classes_[p.argmax(axis=1)]
        top = np.sort(p, axis=1)
        features = np.c_[z, top[:, -1], top[:, -1]-top[:, -2], (p*p).sum(axis=1)]
        if metric == "accuracy":
            gold = (prediction == labels).astype(float)
        else:  # Brier reward in [0,1], including multiclass or unseen categories
            onehot = (labels[:, None] == model.classes_[None, :]).astype(float)
            gold = 1 - .5*((p-onehot)**2).sum(axis=1) - .5*(onehot.sum(axis=1)==0)
        return features, gold

    mh, yh = meta(z_hist, y[hist]); rng = np.random.default_rng(seed+1)
    a, b = np.array_split(rng.permutation(len(hist)), 2)
    # Independent historical labels for judge fit vs power tuning & residual scale.
    judge = RandomForestRegressor(n_estimators=80, min_samples_leaf=18,
                                  n_jobs=2, random_state=seed+1).fit(mh[a], yh[a])
    f_hist = np.clip(judge.predict(mh[b]), 0, 1)
    lam = historical_lambda(yh[b], f_hist)
    risk = RandomForestRegressor(n_estimators=80, min_samples_leaf=18,
                                 n_jobs=2, random_state=seed+2).fit(mh[b], (yh[b]-f_hist)**2)
    info = dict(dataset=name, n_dataset=len(y), p_raw=X.shape[1], classes=len(np.unique(y)),
                source=f"https://archive.ics.uci.edu/dataset/{DATASETS[name][0]}",
                ordering="iid" if scenario=="iid" else "time" if axis is None else f"noisy-rank:{axis}")
    for w, idx in enumerate(pools, 1):
        z = pre.transform(X.iloc[idx]); m, gold = meta(z, y[idx])
        proxy = np.clip(judge.predict(m), 0, 1)
        sigma = np.sqrt(np.maximum(risk.predict(m), .025**2))
        if judge_drift > 0:
            # Sensitivity experiment only: a synthetic judge calibration fault
            # concentrated in the high tail of a raw feature, not the RF OOD score.
            col = axis if axis is not None else num[0]
            old = X.iloc[hist][col].to_numpy(float); new = X.iloc[idx][col].to_numpy(float)
            low, high = np.nanquantile(old, [.5, .95])
            exposure = np.nan_to_num(np.clip((new-low)/max(high-low, 1e-8), 0, 1))
            proxy = np.clip(proxy - judge_drift*(w/waves)*exposure, 0, 1)
        ood, vimp, auc = domain_ood_score(z_hist, z, seed=seed+w)
        # These gold diagnostics are evaluation-only; not part of sampling.
        rho = spearmanr(ood, np.abs(gold-proxy)).statistic
        # Benchmark gold is retained by a label oracle; acquisition receives only query(i).
        diagnostics = dict(**info, wave=w, n_pool=len(idx), domain_auc=auc,
                           ood_residual_spearman=rho, gold_mean=float(gold.mean()),
                           proxy_mean=float(proxy.mean()), proxy_bias=float((proxy-gold).mean()),
                           historical_lambda=lam)
        common=(diagnostics, proxy, sigma, ood, gold, lam, idx)
        if include_fsds:
            # Outcome-free reference for domain scores; an independently held-out
            # historical gold subset for the previous-wave pseudo-outcome model.
            yield (*common, dict(X_ref=z_hist,X_new=z,po_X_ref=z_hist[b],po_L_ref=(yh[b]-f_hist)**2,
                                 feature_names=pre.get_feature_names_out()))
        else:
            yield common


def run(args):
    rows, diagnostics, traces = [], [], []
    budgets = sorted(set(args.budgets))
    for name in args.datasets:
        print(f"{name}: preparing pools", flush=True)
        for info, proxy, sigma, ood, gold, lam, original_ids in prepare_pools(
                name, Path(args.data_dir), args.waves, args.pool_size, args.seed, args.scenario, args.metric, args.judge_drift):
            valid = [b for b in budgets if 8<=b<=len(gold)]
            if not valid: raise ValueError(f"No feasible budgets for {name}, wave {info['wave']}")
            truth = float(gold.mean()); query = lambda i: gold[i]
            diagnostics.append(info)
            for rep in range(args.repeats):
                seed = args.seed + 100003*rep + 1009*info['wave']
                for method in args.methods:
                    rng = np.random.default_rng(seed)
                    if method in METHODS[:3]:
                        power = {"Human-SRS": 0., "PPI": 1., "PPI++-historical": lam}[method]
                        result = uniform_ppi(proxy, query, valid, power, rng)
                    elif method == "Stratified-PPI":
                        result = {b: neyman_ppi(proxy, sigma, ood, query, b, np.random.default_rng(seed+b)) for b in valid}
                    else:
                        want_trace = rep==0 and method in {"OOD-adaptive", "OOD-gated"}
                        result = proactive_ppi(proxy, sigma, ood, query, valid, rng,
                                               policy=POLICIES[method], gamma=args.gamma,
                                               exploration=args.exploration, return_trace=want_trace)
                        if want_trace:
                            result, trace = result
                            traces += [dict(dataset=name, wave=info['wave'], method=method, **t,
                                            original_row=int(original_ids[t['index']])) for t in trace]
                    for b, r in result.items():
                        rows.append(dict(dataset=name, wave=info['wave'], rep=rep, budget=b,
                                         method=method, truth=truth, **r,
                                         error=r['estimate']-truth, squared_error=(r['estimate']-truth)**2,
                                         covered=int(r['lower']<=truth<=r['upper']), width=r['upper']-r['lower']))
            print(f"  wave={info['wave']} pool={len(gold)} AUC={info['domain_auc']:.3f} truth={truth:.3f}", flush=True)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows); result.to_csv(out/"runs.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(out/"pool_diagnostics.csv", index=False)
    pd.DataFrame(traces).to_csv(out/"sample_trace.csv", index=False)
    keys = ["dataset", "wave", "budget", "method"]
    summary = result.groupby(keys).agg(bias=("error", "mean"), mse=("squared_error", "mean"),
                                       coverage=("covered", "mean"), ci_width=("width", "mean"),
                                       n_repeats=("rep", "size")).reset_index()
    summary['rmse'] = np.sqrt(summary.mse)
    summary.to_csv(out/"by_pool.csv", index=False)
    summary.groupby(["dataset", "budget", "method"])[["bias", "rmse", "coverage", "ci_width"]].mean().reset_index().to_csv(out/"by_dataset.csv", index=False)
    macro = summary.groupby(["budget", "method"])[["bias", "rmse", "coverage", "ci_width"]].mean().reset_index()
    macro.to_csv(out/"summary.csv", index=False)
    print(macro.to_string(index=False))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data"); ap.add_argument("--out", default="results")
    ap.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument("--waves", type=int, default=4); ap.add_argument("--pool-size", type=int, default=600)
    ap.add_argument("--repeats", type=int, default=50); ap.add_argument("--budgets", nargs="+", type=int, default=[25, 50, 100])
    ap.add_argument("--seed", type=int, default=2026); ap.add_argument("--gamma", type=float, default=1.)
    ap.add_argument("--exploration", type=float, default=.25)
    ap.add_argument("--scenario", choices=["drift", "iid"], default="drift")
    ap.add_argument("--metric", choices=["accuracy", "brier_reward"], default="accuracy")
    ap.add_argument("--judge-drift", type=float, default=0., help="Optional synthetic calibration fault strength; 0 = no injected fault")
    run(ap.parse_args())
