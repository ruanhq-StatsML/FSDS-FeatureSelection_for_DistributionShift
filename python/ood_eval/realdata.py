"""Real-dataset benchmark: label-efficient estimation of a model's pool loss under distribution shift.

Task: a model is trained on a source slice; the pool is a shifted slice.  Auditing item i reveals its
loss.  Estimate the pool-mean loss with `budget` audits.  Performance curves (width / RMSE vs budget)
and UQ (coverage at several levels, interval score) against existing methodology.

Meta-feature ablation (proxy = const/ridge/RF fitted on the pilot, simple-random-sample correction):
  Judge (the model's own confidence/prediction) | Ctx (raw features) | Ctx+OOD (kNN distance to train)
  | Ctx+OOD+DC (+ domain-classifier score) | All (Judge + Ctx + OOD + DC)
Allocation on All: SRS | ActiveInf (uncertainty-proportional Poisson sampling + IPW-PPI, after Zrnic & Candes;
parametric variance) | ActiveInf-v (learned variance model v(X)) | Strat-prop | Neyman | OOD l=0.1 (OOD strata)

    python3 -m ood_eval.realdata --reps 300 --jobs 2 --out results_ood_real
"""
from __future__ import annotations

import argparse
import os
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from scipy.stats import t as student_t
from sklearn.datasets import fetch_california_housing, fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from .active_eval import allocate, finish, pilot_stage

warnings.filterwarnings("ignore")
LEVELS = [0.5, 0.2, 0.1, 0.05, 0.01]
BUDGETS = [100, 200, 400, 800]


def _numeric(df):
    df = df.copy()
    cat = [c for c in df.columns if df[c].dtype.name in ("category", "object")]
    if cat:
        df[cat] = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit_transform(
            df[cat].astype(str))
    return df.astype(float).fillna(0.0).to_numpy()


def load(name, seed=0, pool_n=5000, train_n=8000):
    r = np.random.default_rng(seed)
    if name == "california":
        d = fetch_california_housing(as_frame=True)
        X, y = d.data.to_numpy(float), d.target.to_numpy(float)
        south = d.data["Latitude"].to_numpy() < np.median(d.data["Latitude"])
        tr, po, kind = np.where(south)[0], np.where(~south)[0], "reg"
    else:
        oid = {"adult": 1590, "bank": 1558, "electricity": 151, "magic": 1120}[name]
        d = fetch_openml(data_id=oid, as_frame=True, parser="liac-arff")
        X = _numeric(d.data)
        y = (d.target.astype(str) == d.target.astype(str).unique()[0]).to_numpy(float)
        kind = "cls"
        n = len(X)
        if name == "adult":
            age = d.data["age"].to_numpy(float)
            tr, po = np.where(age <= 35)[0], np.where(age > 35)[0]
        elif name == "bank":
            age = d.data["V1"].to_numpy(float)
            tr = r.permutation(np.where(age <= 40)[0])[:1500]
            po = np.setdiff1d(np.arange(n), tr)
        elif name == "magic":
            c0 = X[:, 0]
            tr, po = np.where(c0 <= np.median(c0))[0], np.where(c0 > np.median(c0))[0]
        else:
            tr, po = np.arange(8000), np.arange(30000, n)
    tr = r.permutation(tr)[:train_n]
    po = r.permutation(po)[:pool_n]
    model = (HistGradientBoostingClassifier if kind == "cls" else HistGradientBoostingRegressor)(random_state=seed)
    model.fit(X[tr], y[tr])
    Xp, yp = X[po], y[po]
    if kind == "cls":
        prob = model.predict_proba(Xp)[:, 1]
        loss = (np.round(prob) != yp).astype(float)
        conf = np.abs(prob - 0.5)
        feats = np.column_stack([Xp, prob, conf])
    else:
        pred = model.predict(Xp)
        loss = (pred - yp) ** 2
        feats = np.column_stack([Xp, pred])
    sc = StandardScaler().fit(X[tr])
    nn = NearestNeighbors(n_neighbors=10).fit(sc.transform(X[tr][:5000]))
    ood = nn.kneighbors(sc.transform(Xp))[0].mean(1)
    Xtr = X[tr][:3000]
    dcX, dcT = np.vstack([Xtr, Xp]), np.r_[np.zeros(len(Xtr)), np.ones(len(Xp))]
    dc = cross_val_predict(HistGradientBoostingClassifier(max_iter=100, random_state=seed), dcX, dcT,
                           cv=KFold(5, shuffle=True, random_state=seed), method="predict_proba")[len(Xtr):, 1]
    dc = np.log(np.clip(dc, 1e-3, 1 - 1e-3) / (1 - np.clip(dc, 1e-3, 1 - 1e-3)))
    judge = feats[:, Xp.shape[1]:]
    fs = {"Judge": judge, "Ctx": Xp, "Ctx+OOD": np.column_stack([Xp, ood]),
          "Ctx+OOD+DC": np.column_stack([Xp, ood, dc]), "All": np.column_stack([judge, Xp, ood, dc])}
    return fs, ood, loss, kind


def active_inf(plan, y, budget, rng, u):
    f, pool = plan.proxy, plan.pools[0]
    n_rem = budget - len(plan.idx_p)
    u = u[pool]
    pi = n_rem * u / u.sum()
    pmin = 0.3 * n_rem / len(pool)
    for _ in range(30):
        pi = np.clip(pi * n_rem / pi.sum(), pmin, 1.0)
    xi = rng.random(len(pool)) < pi
    idx, p = pool[xi], pi[xi]
    r = y[idx] - f[idx]
    N = plan.N
    est = f.mean() + np.sum(plan.y_p - f[plan.idx_p]) / N + np.sum(r / p) / N
    se = np.sqrt(np.sum((1 - p) / p ** 2 * r ** 2)) / N
    return est, se, np.inf, np.r_[plan.idx_p, idx]


def var_model(plan, seed):
    v = RandomForestRegressor(100, min_samples_leaf=5, random_state=seed, n_jobs=1)
    v.fit(plan.Xf[plan.idx_p], plan.cv_resid ** 2)
    vh = np.clip(v.predict(plan.Xf), 0, None)
    return np.sqrt(vh + 0.1 * vh.mean() + 1e-12)


def srs(y, budget, rng):
    N = len(y)
    idx = rng.choice(N, budget, replace=False)
    return y[idx].mean(), np.sqrt((1 - budget / N) * y[idx].var(ddof=1) / budget), budget - 1, idx


def one_rep(name, seed, data):
    fs, s, y, kind = data
    N, truth = len(y), y.mean()
    rank = np.argsort(np.argsort(s)) / N
    audit = lambda i: y[i]
    plans = {k: pilot_stage(v, s, audit, K=1, pilot=50, seed=seed, append_ood=False) for k, v in fs.items()}
    planK = pilot_stage(fs["All"], s, audit, K=10, pilot=5, seed=seed, append_ood=False)
    pa = plans["All"]
    f = pa.proxy
    u_par = np.sqrt(np.clip(f * (1 - f), 1e-3, None)) if kind == "cls" else np.clip(f, 1e-3 * abs(f).mean() + 1e-9, None)
    u_v = var_model(pa, seed)
    rng = np.random.default_rng(seed + 1)
    rows = []

    def rec(method, B, est, se, df, idx, proxy=""):
        row = dict(dataset=name, seed=seed, budget=B, method=method, err=est - truth, n_audit=len(idx),
                   top20=float((rank[idx] >= 0.8).mean()), proxy=proxy)
        for a in LEVELS:
            q = student_t.ppf(1 - a / 2, max(df, 1.0)) if np.isfinite(df) else norm.ppf(1 - a / 2)
            row[f"cov{a}"] = float(est - q * se <= truth <= est + q * se)
            if a == 0.05:
                lo, hi = est - q * se, est + q * se
                row["width"] = hi - lo
                row["iscore"] = (hi - lo) + 2 / a * max(lo - truth, 0) + 2 / a * max(truth - hi, 0)
        rows.append(row)

    e = lambda r: (r["estimate"], r["se"], r["df"], r["audited_indices"], r["proxy_model"])
    for B in BUDGETS:
        m, se, df, idx = srs(y, B, rng)
        rec("SRS", B, m, se, df, idx)
        for k, pl in plans.items():
            rec(f"PPI[{k}]", B, *e(finish(pl, audit, allocate(pl, B, 0.0, "prop"))))
        rec("ActiveInf[All]", B, *active_inf(pa, y, B, rng, u_par), pa.proxy_name)
        rec("ActiveInf-v[All]", B, *active_inf(pa, y, B, rng, u_v), pa.proxy_name)
        for m, lam, mode in [("Strat-prop", 0.0, "prop"), ("Neyman", 0.0, "acq"), ("OOD l=0.1", 0.1, "acq")]:
            rec(f"{m}[All]", B, *e(finish(planK, audit, allocate(planK, B, lam, mode))))
    return rows


def oof_ablation(name, data, seed=0):
    """Oracle (full-pool labels) 5-fold OOF residual variance per feature set."""
    fs, _, y, _ = data
    rows = []
    for k, X in fs.items():
        pred = cross_val_predict(HistGradientBoostingRegressor(random_state=seed), X, y,
                                 cv=KFold(5, shuffle=True, random_state=seed))
        rows.append(dict(dataset=name, features=k, resid_var=float(np.var(y - pred)), var_y=float(np.var(y))))
    d = pd.DataFrame(rows)
    d["R2"] = 1 - d.resid_var / d.var_y
    d["var_saving_vs_Judge"] = 1 - d.resid_var / d.resid_var[d.features == "Judge"].iloc[0]
    return d


def savings(summ, ref_budget=400):
    """Audits needed to match SRS's CI width at `ref_budget` (log-log interpolation), as % saved."""
    rows = []
    for d, g in summ.groupby("dataset"):
        target = g[(g.method == "SRS") & (g.budget == ref_budget)].width.iloc[0]
        for m, s in g.groupby("method"):
            s = s.sort_values("budget")
            lw, lb = np.log(s.width.to_numpy()), np.log(s.budget.to_numpy())
            need = float(np.exp(np.interp(np.log(target), lw[::-1], lb[::-1]))) if lw.min() <= np.log(target) <= lw.max() else np.nan
            rows.append(dict(dataset=d, method=m, budget_needed=need, saving=1 - need / ref_budget))
    return pd.DataFrame(rows).round(3)


def summarize(df):
    if "top20" not in df:
        df = df.assign(top20=np.nan)
    g = df.groupby(["dataset", "budget", "method"], sort=False)
    out = g.agg(width=("width", "mean"), rmse=("err", lambda e: np.sqrt((e ** 2).mean())),
                iscore=("iscore", "mean"), top20=("top20", "mean"), n_audit=("n_audit", "mean"),
                **{f"cov{a}": (f"cov{a}", "mean") for a in LEVELS}).reset_index()
    base = out[out.method == "SRS"].set_index(["dataset", "budget"])
    out["width_vs_SRS"] = [r.width / base.loc[(r.dataset, r.budget), "width"] for r in out.itertuples()]
    out["rmse_vs_SRS"] = [r.rmse / base.loc[(r.dataset, r.budget), "rmse"] for r in out.itertuples()]
    out["cal_gap"] = np.mean([abs(out[f"cov{a}"] - (1 - a)) for a in LEVELS], axis=0)
    return out.round(3)


def plots(df, summ, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ds = list(summ.dataset.unique())
    methods = list(summ.method.unique())
    fig, ax = plt.subplots(2, len(ds), figsize=(4 * len(ds), 6), squeeze=False)
    for j, d in enumerate(ds):
        for m in methods:
            s = summ[(summ.dataset == d) & (summ.method == m)]
            ax[0, j].plot(s.budget, s.rmse, marker="o", label=m)
            ax[1, j].plot(s.budget, s.width, marker="o", label=m)
        ax[0, j].set_title(d)
        ax[0, j].set_ylabel("RMSE")
        ax[1, j].set_ylabel("95% CI width")
        for a in ax[:, j]:
            a.set_xscale("log")
            a.set_yscale("log")
            a.set_xlabel("audit budget")
    ax[0, 0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "performance_curve.png"), dpi=130)
    fig, ax = plt.subplots(1, len(ds), figsize=(4 * len(ds), 3.6), squeeze=False)
    sub = summ[summ.budget == 200]
    for j, d in enumerate(ds):
        ax[0, j].plot([0, 1], [0, 1], "k--", lw=1)
        for m in methods:
            s = sub[(sub.dataset == d) & (sub.method == m)].iloc[0]
            ax[0, j].plot([1 - a for a in LEVELS], [s[f"cov{a}"] for a in LEVELS], marker="o", label=m)
        ax[0, j].set_title(f"{d} (budget 200)")
        ax[0, j].set_xlabel("nominal")
        ax[0, j].set_ylabel("empirical coverage")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "uq_calibration.png"), dpi=130)


def hist_setup(data, n_hist=1000, seed=0, region="random"):
    """Proxy trained on `n_hist` previously audited items (free), applied to the held-out eval pool."""
    fs, s, y, kind = data
    r = np.random.default_rng(seed)
    perm = r.permutation(len(y))
    if region == "low_ood":
        rk = np.argsort(np.argsort(s)) / len(s)
        h = perm[rk[perm] < 0.5][:n_hist]
        ev = np.setdiff1d(np.arange(len(y)), h)
    else:
        h, ev = perm[:n_hist], perm[n_hist:]
    out = {}
    for k, X in fs.items():
        m = HistGradientBoostingRegressor(random_state=seed, max_iter=150, learning_rate=0.05).fit(X[h], y[h])
        out[k] = m.predict(X[ev])
    Xa = fs["All"]
    oof = cross_val_predict(HistGradientBoostingRegressor(random_state=seed, max_iter=150, learning_rate=0.05),
                            Xa[h], y[h], cv=KFold(5, shuffle=True, random_state=seed))
    v = RandomForestRegressor(200, min_samples_leaf=10, random_state=seed, n_jobs=1).fit(Xa[h], (y[h] - oof) ** 2)
    vh = np.clip(v.predict(Xa[ev]), 0, None)
    return ev, out, np.sqrt(vh + 0.1 * vh.mean() + 1e-12), s[ev]


def hist_rep(name, seed, y, ev, proxies, u_v, ood, budgets, K=10):
    from types import SimpleNamespace
    from .active_eval import Plan
    ye, N = y[ev], len(ev)
    truth = ye.mean()
    rng = np.random.default_rng(seed)
    rows = []

    def rec(method, B, est, se, df, n):
        row = dict(dataset=name, seed=seed, budget=B, method=method, err=est - truth, n_audit=n)
        for a in LEVELS:
            q = student_t.ppf(1 - a / 2, max(df, 1.0)) if np.isfinite(df) else norm.ppf(1 - a / 2)
            row[f"cov{a}"] = float(est - q * se <= truth <= est + q * se)
            if a == 0.05:
                lo, hi = est - q * se, est + q * se
                row["width"] = hi - lo
                row["iscore"] = (hi - lo) + 2 / a * max(lo - truth, 0) + 2 / a * max(truth - hi, 0)
        rows.append(row)

    order = np.argsort(ood, kind="stable")
    groups = [rng.permutation(g) for g in np.array_split(order, K)]
    o = np.array([ood[g].mean() for g in groups])
    o = (o - o.min()) / max(np.ptp(o), 1e-12)
    planK = Plan(N, groups, groups, np.array([], int), np.array([]), proxies["All"], "hist", {}, 
                 np.array([np.mean(u_v[g] ** 2) for g in groups]), float(np.mean(u_v ** 2)), o,
                 np.array([len(g) for g in groups]))
    gv = [rng.permutation(g) for g in np.array_split(np.argsort(u_v, kind="stable"), K)]
    planV = Plan(N, gv, gv, np.array([], int), np.array([]), proxies["All"], "hist", {},
                 np.array([np.mean(u_v[g] ** 2) for g in gv]), float(np.mean(u_v ** 2)), np.zeros(K),
                 np.array([len(g) for g in gv]))
    for B in budgets:
        idx = rng.choice(N, B, replace=False)
        fpc = 1 - B / N
        rec("SRS", B, ye[idx].mean(), np.sqrt(fpc * ye[idx].var(ddof=1) / B), B - 1, B)
        for k, f in proxies.items():
            r = ye[idx] - f[idx]
            rec(f"PPI[{k}]", B, f.mean() + r.mean(), np.sqrt(fpc * r.var(ddof=1) / B), B - 1, B)
        pl = SimpleNamespace(proxy=proxies["All"], pools=[np.arange(N)], idx_p=np.array([], int), y_p=np.array([]), N=N)
        rec("ActiveInf-v[All]", B, *active_inf(pl, ye, B, rng, u_v)[:3], B)
        rk = np.argsort(np.argsort(ood)) / N
        for lam in (0.5, 1, 2, 4):
            e_, se_, df_, ix = active_inf(pl, ye, B, rng, u_v * (1 + lam * rk))
            rec(f"IPW sqrt(v)*(1+{lam}*ood)", B, e_, se_, df_, len(ix))
        for lam in (1, 4):
            e_, se_, df_, ix = active_inf(pl, ye, B, rng, 1 + lam * rk)
            rec(f"IPW (1+{lam}*ood) only", B, e_, se_, df_, len(ix))
        for m, lam, mode in [("Strat-prop", 0.0, "prop"), ("Neyman", 0.0, "acq"), ("OOD l=0.1", 0.1, "acq"),
                             ("OOD l=0.5", 0.5, "acq"), ("OOD l=1.0", 1.0, "acq")]:
            cnt = allocate(planK, B, lam, mode)
            r = finish(planK, lambda i: ye[i], cnt)
            rec(f"{m}[OOD strata]", B, r["estimate"], r["se"], r["df"], B)
            rows[-1]["top20"] = float(cnt[-2:].sum() / B)
        r = finish(planV, lambda i: ye[i], allocate(planV, B, 0.0, "acq"))
        rec("Neyman[v strata]", B, r["estimate"], r["se"], r["df"], B)
    return rows


def main_hist(a):
    rows, abl = [], []
    for name in a.datasets:
        data = load(name)
        ev, proxies, u_v, ood = hist_setup(data, a.n_hist)
        ye = data[2][ev]
        for k, f in proxies.items():
            abl.append(dict(dataset=name, features=k, resid_var=float(np.var(ye - f)), var_y=float(ye.var())))
        res = Parallel(n_jobs=a.jobs)(delayed(hist_rep)(name, s, data[2], ev, proxies, u_v, ood, [100, 200, 400, 800])
                                      for s in range(a.reps))
        rows += [r for rs in res for r in rs]
        print(name, "done", flush=True)
    ab = pd.DataFrame(abl)
    ab["R2"] = 1 - ab.resid_var / ab.var_y
    ab["var_saving_vs_Judge"] = 1 - ab.resid_var / ab.dataset.map(ab[ab.features == "Judge"].set_index("dataset").resid_var)
    ab.round(4).to_csv(os.path.join(a.out, "hist_ablation.csv"), index=False)
    df = pd.DataFrame(rows)
    summ = summarize(df)
    summ.to_csv(os.path.join(a.out, "hist_summary.csv"), index=False)
    savings(summ, 200).to_csv(os.path.join(a.out, "hist_savings.csv"), index=False)
    return summ


def _probs(u, B, N, alpha=0.0):
    pi = B * (alpha / N + (1 - alpha) * u / u.sum())
    pmin = 0.3 * B / N
    for _ in range(30):
        pi = np.clip(pi * B / pi.sum(), pmin, 1.0)
    return pi


def subgroup_rep(name, seed, y, ev, proxies, u_v, ood, budgets):
    """Coverage of subgroup CIs (OOD deciles, top-20% OOD, overall) under IPW-PPI Poisson designs."""
    ye, N = y[ev], len(ev)
    f = proxies["All"]
    rk = np.argsort(np.argsort(ood)) / N
    groups = {"all": np.arange(N), "top20": np.where(rk >= 0.8)[0]}
    groups.update({f"d{k}": np.where((rk >= k / 10) & (rk < (k + 1) / 10))[0] for k in range(10)})
    truth = {g: ye[ix].mean() for g, ix in groups.items()}
    designs = {"SRS (no proxy)": (np.ones(N), np.zeros(N), 0.0), "PPI uniform": (np.ones(N), f, 0.0),
               "PPI sqrt(v)": (u_v, f, 0.0)}
    for lam in (1, 4):
        designs[f"PPI sqrt(v)*(1+{lam}*ood)"] = (u_v * (1 + lam * rk), f, 0.0)
        for al in (0.3, 0.5):
            designs[f"PPI sqrt(v)*(1+{lam}*ood) mix{al}"] = (u_v * (1 + lam * rk), f, al)
    designs["PPI (1+4*ood) mix0.3"] = (1 + 4 * rk, f, 0.3)
    rng = np.random.default_rng(seed)
    rows = []
    for B in budgets:
        for m, (u, fm, al) in designs.items():
            pi = _probs(u, B, N, al)
            xi = rng.random(N) < pi
            r = np.where(xi, ye - fm, 0.0)
            row = dict(dataset=name, seed=seed, budget=B, method=m)
            for g, ix in groups.items():
                Ng = len(ix)
                est = fm[ix].mean() + np.sum(r[ix] / pi[ix]) / Ng
                se = np.sqrt(np.sum(xi[ix] * (1 - pi[ix]) / pi[ix] ** 2 * r[ix] ** 2)) / Ng
                lo, hi = est - 1.96 * se, est + 1.96 * se
                row[f"cov_{g}"], row[f"w_{g}"], row[f"err_{g}"] = float(lo <= truth[g] <= hi), hi - lo, est - truth[g]
                row[f"n_{g}"] = int(xi[ix].sum())
            rows.append(row)
    return rows


def main_subgroup(a):
    rows = []
    for name in a.datasets:
        data = load(name)
        ev, proxies, u_v, ood = hist_setup(data, a.n_hist, region=a.region)
        res = Parallel(n_jobs=a.jobs)(delayed(subgroup_rep)(name, s, data[2], ev, proxies, u_v, ood, [100, 200, 400])
                                      for s in range(a.reps))
        rows += [r for rs in res for r in rs]
    df = pd.DataFrame(rows)
    dec = [f"cov_d{k}" for k in range(10)]
    df["cov_min_decile"] = df[dec].min(axis=1)
    g = df.groupby(["dataset", "budget", "method"], sort=False)
    out = g.agg(cov_all=("cov_all", "mean"), w_all=("w_all", "mean"), cov_top20=("cov_top20", "mean"),
                w_top20=("w_top20", "mean"), rmse_top20=("err_top20", lambda e: np.sqrt((e ** 2).mean())),
                n_top20=("n_top20", "mean"), **{f"cov_d{k}": (f"cov_d{k}", "mean") for k in range(10)}).reset_index()
    out["cov_worst_decile"] = out[dec].min(axis=1)
    base = out[out.method == "PPI uniform"].set_index(["dataset", "budget"])["w_top20"]
    out["w_top20_vs_uniform"] = [r.w_top20 / base.loc[(r.dataset, r.budget)] for r in out.itertuples()]
    out.round(3).to_csv(os.path.join(a.out, f"subgroup_{a.region}.csv"), index=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--datasets", nargs="+", default=["adult", "bank", "electricity", "magic", "california"])
    ap.add_argument("--out", default="results_ood_real")
    ap.add_argument("--mode", choices=["pilot", "hist", "subgroup"], default="pilot")
    ap.add_argument("--region", choices=["random", "low_ood"], default="random")
    ap.add_argument("--n-hist", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.mode == "hist":
        main_hist(a)
        return
    if a.mode == "subgroup":
        main_subgroup(a)
        return
    rows = []
    for name in a.datasets:
        data = load(name)
        print(name, "pool", len(data[2]), "pool mean loss", round(float(data[2].mean()), 4), flush=True)
        res = Parallel(n_jobs=a.jobs, verbose=2)(delayed(one_rep)(name, s, data) for s in range(a.reps))
        rows += [r for rs in res for r in rs]
    pd.concat([oof_ablation(n, load(n)) for n in a.datasets]).round(4).to_csv(os.path.join(a.out, "ablation.csv"), index=False)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "runs.csv"), index=False)
    summ = summarize(df)
    summ.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    sv = savings(summ)
    sv.to_csv(os.path.join(a.out, "savings.csv"), index=False)
    plots(df, summ, a.out)
    pd.set_option("display.width", 250)
    print(summ[["dataset", "budget", "method", "width", "rmse", "width_vs_SRS", "rmse_vs_SRS", "cov0.05", "cal_gap",
                "iscore", "top20", "n_audit"]].to_string(index=False))


if __name__ == "__main__":
    main()
