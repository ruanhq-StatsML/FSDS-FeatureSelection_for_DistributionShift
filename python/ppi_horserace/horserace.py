"""PPI horse race (PPI_Variants_and_OOD_Evaluation.md, section 7) on the datasets already in this repo.

Estimand: mean human label Y over a fixed evaluation pool (the target population, shifted w.r.t. a labelled history).
Per replicate a human-audit budget B is drawn, every strategy returns a 95% CI; truth is the full pool mean, so
coverage / width / RMSE / interval score are exact. Same budget (expected size for Poisson designs) for every row.

Strategy               surrogate m(.)                                  sampling
Human-only             -                                               SRS
PPI                    raw judge J                                     SRS
PPI++                  lambda * J                                      SRS
MultiPPI*              lambda' (J1, J2) (all judges on the full pool)  SRS            (arena only)
RePPI[cv]              ridge(J, ctx)           fit on current audits   SRS            (cross-fitted, lambda tuned)
Meta-RePPI[cv]         ridge(J, emb, meta)     fit on current audits   SRS
OOD-RePPI[cv]          ridge(J, emb, meta, S)  fit on current audits   SRS
*-RePPI[hist]          HistGB, same feature sets, fit on history only  SRS            (valid for any drift: SRS correction)
StratPPI-prop / -ney   lambda_k * J per OOD stratum (K=4)              proportional / Neyman (history residual model)
Robust-Active PPI      HistGB(J, emb, meta)  + residual-sd model       Poisson, pi ~ sd, mixed with uniform (alpha=.5, floor .3), IPW
Active OOD-RePPI       HistGB(J, emb, meta, S) + residual-sd model(S)  Poisson, pi ~ sd * (1 + .5 * OOD rank), IPW

S = out-of-fold domain-classifier probability P(pool | emb, meta); history and pool scores come from the same cross-fit.
Judges on the text tasks are stand-ins (embedding probes trained on history); arena uses the real gpt-4o-mini / gpt-5.2 verdicts.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata, t as student_t
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

here = Path(__file__).resolve().parent
PY = here.parent
sys.path[:0] = [str(PY / "llm_eval"), str(PY / "meta_embed"), str(PY / "ood_eval")]
import meta_embed as me  # noqa: E402
import ood_audit as oa  # noqa: E402

warnings.filterwarnings("ignore")
ALPHA = 0.05


class Task:
    pass


def domain_scores(Fh, Fp, seed=0):
    """Out-of-fold P(pool | x) for history and pool rows from one balanced domain classifier; returns (S_h, S_p, auc)."""
    X, d = np.vstack([Fh, Fp]), np.r_[np.zeros(len(Fh), int), np.ones(len(Fp), int)]
    p = np.empty(len(X))
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=seed).split(X, d):
        p[te] = RandomForestClassifier(100, max_depth=6, min_samples_leaf=10, class_weight="balanced", n_jobs=1,
                                       random_state=seed).fit(X[tr], d[tr]).predict_proba(X[te])[:, 1]
    return p[:len(Fh)], p[len(Fh):], roc_auc_score(d, p)


def finish(name, yh, yp, Jh, Jp, ctx, meta, Zh, Zp, reg, order=None):
    """ctx/meta: (hist, pool) feature blocks; Zh/Zp: raw embeddings."""
    t = Task()
    t.name, t.reg, t.yh, t.yp, t.Jh, t.Jp, t.N = name, reg, yh, yp, Jh, Jp, len(yp)
    pca = PCA(10, random_state=0).fit(Zh)
    emb = (pca.transform(Zh), pca.transform(Zp))
    t.blocks = {"ctx": ctx, "meta": meta, "emb": emb}
    S_h, S_p, t.auc = domain_scores(np.vstack([np.c_[emb[0], meta[0]]]), np.c_[emb[1], meta[1]])
    t.blocks["S"] = (S_h[:, None], S_p[:, None])
    t.S_rank = (rankdata(S_p) - 1) / len(S_p)
    t.top = t.S_rank >= 0.8
    t.lo, t.hi = float(yh.min()), float(yh.max())
    return t


def text_task(name, reg, t0=None):
    d = PY / "meta_embed" / "data"
    df, meta, Z = pd.read_parquet(d / f"{name}.parquet"), pd.read_parquet(d / f"{name}_meta.parquet"), np.load(d / f"{name}_minilm.npy")
    if t0 is not None:
        hm = (df.time < t0).to_numpy()
    else:
        L = df.text.str.split().str.len(); hm = (L <= L.quantile(.6)).to_numpy()
    cols = [c for c in me.SURFACE + me.SYNTAX + me.VADER if meta[c].std() > 1e-9]
    sur = [c for c in me.SURFACE if meta[c].std() > 1e-9]
    Mq = pd.DataFrame(me.qnorm(meta[cols].to_numpy(float)), columns=cols)
    sp = lambda A: (A[hm], A[~hm])
    y = df.y.to_numpy(float)
    yh, yp = y[hm], y[~hm]
    Zh, Zp = Z[hm], Z[~hm]
    m = make_pipeline(StandardScaler(), Ridge(1e3) if reg else LogisticRegression(C=.01, max_iter=300))
    if reg:
        Jh = cross_val_predict(m, Zh, yh, cv=KFold(5, shuffle=True, random_state=0)); Jp = m.fit(Zh, yh).predict(Zp)
    else:
        Jh = cross_val_predict(m, Zh, yh.astype(int), cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
        Jp = m.fit(Zh, yh.astype(int)).predict_proba(Zp)[:, 1]
    return finish(name + ("_time" if t0 is not None else "_length"), yh, yp, Jh[:, None], Jp[:, None],
                  sp(Mq[sur].to_numpy()), sp(Mq.to_numpy()), Zh, Zp, reg)


def arena_task(order):
    from run_arena import load_pair, PAIRS
    cache = PY / "llm_eval" / "data" / "arena"
    X, Y, J, T, ts = [], [], [], [], []
    for i, pair in enumerate(PAIRS):
        df, x, y = load_pair(cache, pair)
        X.append(np.c_[x, np.eye(len(PAIRS))[i][None].repeat(len(df), 0)[:, 1:]]); Y.append(y)
        J.append(df[["gpt-4o-mini", "gpt-5.2"]].to_numpy(float)); ts.append(df.timestamp)
        T += [next((m["content"] for m in c if m.get("role") == "user"), "") for c in df.conversation_a]
    X, y, J = np.vstack(X), np.concatenate(Y), np.vstack(J)
    key = X[:, 0] if order == "prompt_len" else pd.concat(ts).reset_index(drop=True).rank(method="first").to_numpy()
    o = np.argsort(key, kind="stable"); X, y, J = X[o], y[o], J[o]; T = [str(T[i])[:1000] for i in o]
    f = here / "results" / f"arena_{order}_minilm.npy"
    Z = np.load(f) if f.exists() else me.embed(T, "minilm")
    np.save(f, Z)
    n = len(y) // 2
    return finish(f"arena_{order}", y[:n], y[n:], J[:n], J[n:], (X[:n], X[n:]), (X[:n], X[n:]), Z[:n], Z[n:], False)


def feats(t, keys):
    Xh = np.column_stack([t.Jh[:, :1]] + [t.blocks[k][0] for k in keys]); Xp = np.column_stack([t.Jp[:, :1]] + [t.blocks[k][1] for k in keys])
    return Xh, Xp


def gbm(seed=0):
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=.05, random_state=seed)


def risk_sd(Xh, yh, Xp, seed=0):
    g_h = cross_val_predict(gbm(seed), Xh, yh, cv=KFold(5, shuffle=True, random_state=seed))
    rf = RandomForestRegressor(200, min_samples_leaf=10, random_state=seed, n_jobs=1).fit(Xh, (yh - g_h) ** 2)
    vh = np.clip(rf.predict(Xp), 0, None)
    return np.sqrt(vh + .1 * vh.mean() + 1e-12)


SETS = {"RePPI": ("ctx",), "Meta-RePPI": ("emb", "meta"), "OOD-RePPI": ("emb", "meta", "S")}


def prep(t):
    """History-only fits (done once per task)."""
    t.ghist, t.sd = {}, {}
    for nm, keys in SETS.items():
        Xh, Xp = feats(t, keys)
        t.ghist[nm] = np.clip(gbm().fit(Xh, t.yh).predict(Xp), t.lo, t.hi)
    for nm, keys in {"base": ("emb", "meta"), "ood": ("emb", "meta", "S")}.items():
        Xh, Xp = feats(t, keys); t.sd[nm] = risk_sd(Xh, t.yh, Xp)
    return t


def tuned_lambda(y, g):
    v = np.var(g)
    return float(np.clip(np.cov(y, g)[0, 1] / v, 0, 2)) if v > 1e-12 else 0.0


def out(est, se, df, ghat, L, gL, pi, rec=None):
    return dict(est=est, se=se, df=df, ghat=ghat, L=L, gL=gL, pi=pi, rec=rec)


def srs_est(y, L, ghat_pool, ghat_L, N):
    n = len(L); r = y[L] - ghat_L
    return out(ghat_pool.mean() + r.mean(), np.sqrt((1 - n / N) * r.var(ddof=1) / n), n - 1, ghat_pool, L, ghat_L, np.full(N, n / N))


def crossfit(t, keys, L, rng, K=5):
    Xh, Xp = feats(t, keys); XL, yL = Xp[L], t.yp[L]
    oof, gp = np.empty(len(L)), np.zeros(t.N)
    kf = KFold(K, shuffle=True, random_state=int(rng.integers(1 << 30)))
    for tr, te in kf.split(XL):
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12))).fit(XL[tr], yL[tr])
        oof[te] = np.clip(m.predict(XL[te]), t.lo, t.hi); gp += np.clip(m.predict(Xp), t.lo, t.hi) / K
    return gp, oof


def alloc(Nk, sd, n):
    w = Nk * sd; k = np.maximum(3, np.round(n * w / w.sum())).astype(int)
    while k.sum() > n:
        k[np.argmax(k)] -= 1
    while k.sum() < n:
        k[np.argmax(w / np.maximum(k, 1))] += 1
    return np.minimum(k, Nk)


def poisson(t, pi, g, rng):
    xi = rng.random(t.N) < pi; L = np.where(xi)[0]
    if len(L) < 3:
        return None
    r = t.yp[L] - g[L]
    se = np.sqrt(np.sum((1 - pi[L]) / pi[L] ** 2 * r ** 2)) / t.N
    return out(g.mean() + np.sum(r / pi[L]) / t.N, se, len(L) - 1, g, L, g[L], pi)


def one_rep(t, B, seed):
    rng = np.random.default_rng(seed); y, N = t.yp, t.N
    res = {}
    L = rng.choice(N, B, replace=False); J = t.Jp[:, 0]
    res["Human-only"] = srs_est(y, L, np.zeros(N), np.zeros(B), N)
    res["PPI"] = srs_est(y, L, J, J[L], N)
    lam = tuned_lambda(y[L], J[L]); res["PPI++"] = srs_est(y, L, lam * J, lam * J[L], N)
    if t.Jp.shape[1] > 1:
        Jc = t.Jp - t.Jp[L].mean(0); C = np.cov(t.Jp[L].T) + 1e-3 * np.eye(t.Jp.shape[1])
        lv = np.linalg.solve(C, [np.cov(y[L], t.Jp[L, k])[0, 1] for k in range(t.Jp.shape[1])]); g = t.Jp @ lv
        res["MultiPPI"] = srs_est(y, L, g, g[L], N)
    for nm, keys in SETS.items():
        gp, oof = crossfit(t, keys, L, rng); lam = tuned_lambda(y[L], oof)
        res[f"{nm}[cv]"] = srs_est(y, L, lam * gp, lam * oof, N)
        g = t.ghist[nm]; lam = tuned_lambda(y[L], g[L]); res[f"{nm}[hist]"] = srs_est(y, L, lam * g, lam * g[L], N)
    st = np.minimum((t.S_rank * 4).astype(int), 3); Nk = np.bincount(st, minlength=4)
    for nm, nk in {"StratPPI-prop": alloc(Nk, np.ones(4), B), "StratPPI-ney": alloc(Nk, np.array([t.sd["ood"][st == k].mean() for k in range(4)]), B)}.items():
        est, var, ghat, Ls, gL, pi = 0.0, 0.0, np.zeros(N), [], [], np.zeros(N)
        for k in range(4):
            ix = np.where(st == k)[0]; Lk = rng.choice(ix, nk[k], replace=False)
            lam = tuned_lambda(y[Lk], J[Lk]) if nk[k] >= 6 else 1.0
            r = y[Lk] - lam * J[Lk]; W = len(ix) / N
            est += W * (lam * J[ix].mean() + r.mean()); var += W ** 2 * (1 - nk[k] / len(ix)) * r.var(ddof=1) / nk[k]
            ghat[ix] = lam * J[ix]; pi[ix] = nk[k] / len(ix); Ls.append(Lk); gL.append(lam * J[Lk])
        res[nm] = out(est, np.sqrt(var), B - 4, ghat, np.concatenate(Ls), np.concatenate(gL), pi)
    for nm, (gk, sk, lam_o) in {"Robust-Active PPI": ("Meta-RePPI", "base", 0.0), "Active OOD-RePPI": ("OOD-RePPI", "ood", 0.5)}.items():
        pi = oa.inclusion_probs(t.sd[sk], t.S_rank, B, lam_o, 0.5); g = t.ghist[gk]
        r = poisson(t, pi, g, rng)
        if r is not None:
            res[nm] = r
    return res


def ht_sub(t, r, mask):
    """Horvitz-Thompson estimate on a pool subgroup using each strategy's effective proxy and inclusion probabilities."""
    ix = np.where(mask)[0]; ing = mask[r["L"]]; L = r["L"][ing]; gL = r["gL"][ing]
    pi = r["pi"]; res = t.yp[L] - gL
    est = r["ghat"][ix].mean() + np.sum(res / pi[L]) / len(ix)
    se = np.sqrt(np.sum((1 - pi[L]) / pi[L] ** 2 * res ** 2)) / len(ix)
    return est, se, max(len(L) - 1, 1)


def summarize(t, B, reps_out):
    th, thg = t.yp.mean(), t.yp[t.top].mean(); rows = []
    names = list(reps_out[0])
    for nm in names:
        rs = [r[nm] for r in reps_out if nm in r]
        rec = {k: [] for k in ("hit", "w", "err", "score", "hit_g", "w_g", "err_g", "mse")}
        for r in rs:
            q = student_t.ppf(1 - ALPHA / 2, r["df"]); lo, hi = r["est"] - q * r["se"], r["est"] + q * r["se"]
            rec["hit"].append(lo <= th <= hi); rec["w"].append(hi - lo); rec["err"].append(r["est"] - th)
            rec["score"].append(hi - lo + 2 / ALPHA * max(lo - th, 0) + 2 / ALPHA * max(th - hi, 0))
            e, s, df = ht_sub(t, r, t.top); q = student_t.ppf(1 - ALPHA / 2, df)
            rec["hit_g"].append(e - q * s <= thg <= e + q * s); rec["w_g"].append(2 * q * s); rec["err_g"].append(e - thg)
            rec["mse"].append(np.mean((t.yp - r["ghat"]) ** 2))
        rows.append(dict(task=t.name, budget=B, strategy=nm, n_reps=len(rs), coverage=np.mean(rec["hit"]), width=np.mean(rec["w"]),
                         rmse=np.sqrt(np.mean(np.square(rec["err"]))), p95_abs_err=np.quantile(np.abs(rec["err"]), .95),
                         interval_score=np.mean(rec["score"]), top20_coverage=np.mean(rec["hit_g"]), top20_width=np.mean(rec["w_g"]),
                         top20_rmse=np.sqrt(np.mean(np.square(rec["err_g"]))), proxy_mse=np.nan if nm == "Human-only" else np.mean(rec["mse"])))
    d = pd.DataFrame(rows)
    d["rel_width"] = d.width / d.width[d.strategy == "Human-only"].iloc[0]
    d["rel_top20_width"] = d.top20_width / d.top20_width[d.strategy == "Human-only"].iloc[0]
    return d


def build(task):
    if task == "chrono_time":
        return text_task("chrono", True, 8)
    if task == "emotion_length":
        return text_task("emotion", False)
    return arena_task(task.split("_", 1)[1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", default=["chrono_time", "emotion_length", "arena_time", "arena_prompt_len"])
    ap.add_argument("--budgets", type=int, nargs="+", default=None); ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--out", default=str(here / "results"))
    a = ap.parse_args(); Path(a.out).mkdir(exist_ok=True)
    pd.set_option("display.width", 250)
    for task in a.tasks:
        t = prep(build(task))
        bud = a.budgets or ([40, 100] if task.startswith("arena") else [100, 300])
        print(f"\n== {t.name}: history {len(t.yh)}, pool {t.N}, domain AUC {t.auc:.3f}, judge acc/corr on pool "
              f"{np.corrcoef(t.Jp[:, 0], t.yp)[0, 1]:.3f} (corr), Y mean {t.yp.mean():.3f}", flush=True)
        allr = []
        for B in bud:
            R = Parallel(a.jobs)(delayed(one_rep)(t, B, 1000 * B + s) for s in range(a.reps))
            d = summarize(t, B, R); allr.append(d)
            print(f"-- budget {B}"); print(d.drop(columns=["task", "budget", "n_reps"]).round(4).to_string(index=False), flush=True)
        pd.concat(allr).to_csv(Path(a.out) / f"{t.name}.csv", index=False)
