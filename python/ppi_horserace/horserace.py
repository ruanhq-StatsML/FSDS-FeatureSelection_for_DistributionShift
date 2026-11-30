"""PPI horse race (PPI_Variants_and_OOD_Evaluation.md, sec. 7) on the repo's data. See README.md.

Every strategy = surrogate x sampling design, reduced to (g over pool, audited set L, g_L, inclusion prob pi):
  est = mean(g) + sum_L r/pi / sum_L 1/pi,  r = y - g   (Hajek-corrected PPI; var centred, finite-population via 1 - pi)
Surrogates: 0 | judge J | lambda*J | MultiPPI | ridge(J, feats) cross-fit on current audits [cv] | HistGB on history [hist]
Sampling:   SRS | OOD strata (proportional / Neyman) | Poisson pi ~ residual-sd model (alpha=.5 uniform mix), optional OOD-rank tilt
Features:   ctx = length-type meta, meta = 31 spaCy/VADER (arena: 10 metadata cols), emb = PCA10(MiniLM), S = OOD score (OOF P(pool | emb, meta)).
"""
import argparse, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata, t as tdist
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor as HGB, RandomForestClassifier as RFC, RandomForestRegressor as RFR
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

here = Path(__file__).resolve().parent; PY = here.parent
sys.path[:0] = [str(PY / "llm_eval"), str(PY / "meta_embed"), str(PY / "ood_eval")]
import meta_embed as me, ood_audit as oa  # noqa: E401,E402
warnings.filterwarnings("ignore")
SETS = {"RePPI": ("ctx",), "Meta-RePPI": ("emb", "meta"), "OOD-RePPI": ("emb", "meta", "S")}


class T:  # task container
    def __init__(s, name, yh, yp, Jh, Jp, ctx, meta, Zh, Zp):
        s.name, s.yh, s.yp, s.Jh, s.Jp, s.N = name, yh, yp, Jh, Jp, len(yp)
        emb = PCA(10, random_state=0).fit(Zh); s.blk = {"ctx": ctx, "meta": meta, "emb": (emb.transform(Zh), emb.transform(Zp))}
        F = [np.c_[s.blk["emb"][i], meta[i]] for i in (0, 1)]
        X, d = np.vstack(F), np.r_[np.zeros(len(yh)), np.ones(s.N)]; p = np.empty(len(X))   # OOF domain classifier
        for tr, te in StratifiedKFold(3, shuffle=True, random_state=0).split(X, d):
            p[te] = RFC(100, max_depth=6, min_samples_leaf=10, class_weight="balanced", random_state=0).fit(X[tr], d[tr]).predict_proba(X[te])[:, 1]
        s.auc, s.blk["S"] = roc_auc_score(d, p), (p[:len(yh), None], p[len(yh):, None])
        s.rank = (rankdata(p[len(yh):]) - 1) / s.N; s.top = s.rank >= .8; s.lo, s.hi = yh.min(), yh.max()
        s.ghist, s.sd = {}, {}
        for k, v in SETS.items():
            Xh, Xp = s.X(v); s.ghist[k] = np.clip(HGB(max_iter=150, learning_rate=.05, random_state=0).fit(Xh, yh).predict(Xp), s.lo, s.hi)
        for k, v in {"base": SETS["Meta-RePPI"], "ood": SETS["OOD-RePPI"]}.items():   # residual-sd model on history
            Xh, Xp = s.X(v); g = cross_val_predict(HGB(max_iter=150, learning_rate=.05, random_state=0), Xh, yh, cv=KFold(5, shuffle=True, random_state=0))
            vh = np.clip(RFR(200, min_samples_leaf=10, random_state=0).fit(Xh, (yh - g) ** 2).predict(Xp), 0, None); s.sd[k] = np.sqrt(vh + .1 * vh.mean() + 1e-12)

    def X(s, keys):
        return [np.column_stack([J[:, :1]] + [s.blk[k][i] for k in keys]) for i, J in enumerate((s.Jh, s.Jp))]


def text_task(name, reg, t0=None):
    d = PY / "meta_embed" / "data"; df, M, Z = pd.read_parquet(d / f"{name}.parquet"), pd.read_parquet(d / f"{name}_meta.parquet"), np.load(d / f"{name}_minilm.npy")
    L = df.text.str.split().str.len(); hm = (df.time < t0 if t0 else L <= L.quantile(.6)).to_numpy()
    cols = [c for c in me.SURFACE + me.SYNTAX + me.VADER if M[c].std() > 1e-9]; sur = [c for c in cols if c in me.SURFACE]
    Q = pd.DataFrame(me.qnorm(M[cols].to_numpy(float)), columns=cols); y = df.y.to_numpy(float)
    sp = lambda A: (A[hm], A[~hm])
    m = make_pipeline(StandardScaler(), Ridge(1e3) if reg else LogisticRegression(C=.01, max_iter=300))   # stand-in judge, cross-fit on history
    yi = y[hm] if reg else y[hm].astype(int); kw = {} if reg else dict(method="predict_proba")
    cv = (KFold if reg else StratifiedKFold)(5, shuffle=True, random_state=0)
    Jh = cross_val_predict(m, Z[hm], yi, cv=cv, **kw); Jp = m.fit(Z[hm], yi).predict(Z[~hm]) if reg else m.fit(Z[hm], yi).predict_proba(Z[~hm])[:, 1]
    Jh = Jh if reg else Jh[:, 1]
    return T(name + ("_time" if t0 else "_length"), y[hm], y[~hm], Jh[:, None], Jp[:, None], sp(Q[sur].to_numpy()), sp(Q.to_numpy()), Z[hm], Z[~hm])


def arena_task(order):
    from run_arena import load_pair, PAIRS
    X, Y, J, ts, txt = [], [], [], [], []
    for i, p in enumerate(PAIRS):
        df, x, y = load_pair(PY / "llm_eval" / "data" / "arena", p)
        X.append(np.c_[x, np.eye(3)[i][None].repeat(len(df), 0)[:, 1:]]); Y.append(y); ts.append(df.timestamp)
        J.append(df[["gpt-4o-mini", "gpt-5.2"]].to_numpy(float)); txt += [next((m["content"] for m in c if m.get("role") == "user"), "") for c in df.conversation_a]
    X, y, J = np.vstack(X), np.concatenate(Y), np.vstack(J)
    o = np.argsort(X[:, 0] if order == "prompt_len" else pd.concat(ts).reset_index(drop=True).rank(method="first").to_numpy(), kind="stable")
    X, y, J = X[o], y[o], J[o]; f = here / "results" / f"arena_{order}_minilm.npy"
    Z = np.load(f) if f.exists() else me.embed([str(txt[i])[:1000] for i in o], "minilm"); np.save(f, Z)
    n = len(y) // 2
    return T(f"arena_{order}", y[:n], y[n:], J[:n], J[n:], (X[:n], X[n:]), (X[:n], X[n:]), Z[:n], Z[n:])


def tune(y, gp, gL, L, grp):
    """Per-group power tuning lambda_g = cov(y, g)/var(g) on the audited items (1 if the group has < 6)."""
    gp, out = gp.copy(), gL.copy()
    for k in np.unique(grp):
        m = grp[L] == k; v = gL[m].var() if m.sum() > 1 else 0
        lam = 1.0 if m.sum() < 6 else (np.clip(np.cov(y[L][m], gL[m])[0, 1] / v, 0, 2) if v > 1e-12 else 0.0)
        gp[grp == k] *= lam; out[m] *= lam
    return gp, out


def estimate(y, L, g, gL, pi, mask=None):
    """Hajek-corrected PPI estimate on the pool (or a pool subgroup): (est, se, df)."""
    ix = np.arange(len(g)) if mask is None else np.where(mask)[0]
    keep = np.ones(len(L), bool) if mask is None else mask[L]; l = L[keep]
    w, r = 1 / pi[l], y[l] - gL[keep]; rb = np.sum(w * r) / np.sum(w)
    se = np.sqrt(np.sum((1 - pi[l]) * w ** 2 * (r - rb) ** 2)) / len(ix)
    return g[ix].mean() + rb * np.sum(w) / len(ix), se, max(len(l) - 1, 1)


def alloc(Nk, sd, n):
    w = Nk * sd; k = np.maximum(3, np.round(n * w / w.sum())).astype(int)
    while k.sum() > n: k[np.argmax(k)] -= 1
    while k.sum() < n: k[np.argmax(w / k)] += 1
    return np.minimum(k, Nk)


def one_rep(t, B, seed):
    rng, y, N, J = np.random.default_rng(seed), t.yp, t.N, t.Jp[:, 0]; zeros = np.zeros(N)
    st = np.minimum((t.rank * 4).astype(int), 3); Nk = np.bincount(st, minlength=4); one = np.zeros(N, int)
    srs = rng.choice(N, B, replace=False); pi_srs = np.full(N, B / N)
    def strat(nk):
        L = np.concatenate([rng.choice(np.where(st == k)[0], nk[k], replace=False) for k in range(4)]); return L, (nk / Nk)[st]
    def pois(sk, lam):
        pi = oa.inclusion_probs(t.sd[sk], t.rank, B, lam, .5); return np.where(rng.random(N) < pi)[0], pi
    D = {}   # name -> (g_pool, g_L, L, pi, groups)
    def add(name, gp, gL, L, pi, grp=one, tuned=True):
        D[name] = (*tune(y, gp, gL, L, grp), L, pi, grp) if tuned else (gp, gL, L, pi, grp)
    add("Human-only", zeros, zeros[srs], srs, pi_srs, tuned=False); add("PPI", J, J[srs], srs, pi_srs, tuned=False); add("PPI++", J, J[srs], srs, pi_srs)
    if t.Jp.shape[1] > 1:
        lv = np.linalg.solve(np.cov(t.Jp[srs].T) + 1e-3 * np.eye(2), [np.cov(y[srs], t.Jp[srs, k])[0, 1] for k in range(2)])
        add("MultiPPI", t.Jp @ lv, (t.Jp @ lv)[srs], srs, pi_srs, tuned=False)
    for k, keys in SETS.items():
        Xp = t.X(keys)[1]; oof, gp = np.empty(B), 0
        for a, b in KFold(5, shuffle=True, random_state=int(rng.integers(1 << 30))).split(srs):
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12))).fit(Xp[srs[a]], y[srs[a]])
            oof[b] = np.clip(m.predict(Xp[srs[b]]), t.lo, t.hi); gp = gp + np.clip(m.predict(Xp), t.lo, t.hi) / 5
        add(f"{k}[cv]", gp, oof, srs, pi_srs); add(f"{k}[hist]", t.ghist[k], t.ghist[k][srs], srs, pi_srs)
    for name, nk in {"StratPPI-prop": alloc(Nk, np.ones(4), B), "StratPPI-ney": alloc(Nk, np.array([t.sd["ood"][st == k].mean() for k in range(4)]), B)}.items():
        L, pi = strat(nk); add(name, J, J[L], L, pi, st)
    for name, gk, sk, lam in [("Robust-Active PPI", "Meta-RePPI", "base", 0.), ("Active OOD-RePPI", "OOD-RePPI", "ood", .5)]:
        L, pi = pois(sk, lam)
        if len(L) > 2:
            add(name, t.ghist[gk], t.ghist[gk][L], L, pi, tuned=False)
    return D


def summarize(t, B, reps):
    th, thg, rows = t.yp.mean(), t.yp[t.top].mean(), []
    for name in reps[0]:
        c = {k: [] for k in "hit w err sc hg wg mse".split()}
        for D in reps:
            if name not in D:
                continue
            gp, gL, L, pi, _ = D[name]
            for mask, truth, h, w in ((None, th, "hit", "w"), (t.top, thg, "hg", "wg")):
                e, s, df = estimate(t.yp, L, gp, gL, pi, mask); q = tdist.ppf(.975, df); lo, hi = e - q * s, e + q * s
                c[h].append(lo <= truth <= hi); c[w].append(hi - lo)
                if mask is None:
                    c["err"].append(e - th); c["sc"].append(hi - lo + 40 * (max(lo - th, 0) + max(th - hi, 0))); c["mse"].append(np.mean((t.yp - gp) ** 2))
        rows.append(dict(task=t.name, budget=B, strategy=name, coverage=np.mean(c["hit"]), width=np.mean(c["w"]), rmse=np.sqrt(np.mean(np.square(c["err"]))),
                         interval_score=np.mean(c["sc"]), top20_coverage=np.mean(c["hg"]), top20_width=np.mean(c["wg"]), proxy_mse=np.mean(c["mse"]) if name != "Human-only" else np.nan))
    d = pd.DataFrame(rows); h = d.iloc[0]
    d["rel_width"], d["rel_top20_width"] = d.width / h.width, d.top20_width / h.top20_width
    return d


BUILD = {"chrono_time": lambda: text_task("chrono", True, 8), "emotion_length": lambda: text_task("emotion", False),
         "arena_time": lambda: arena_task("time"), "arena_prompt_len": lambda: arena_task("prompt_len")}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", default=list(BUILD)); ap.add_argument("--budgets", type=int, nargs="+")
    ap.add_argument("--reps", type=int, default=200); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--out", default=str(here / "results"))
    a = ap.parse_args(); Path(a.out).mkdir(exist_ok=True); pd.set_option("display.width", 250)
    for task in a.tasks:
        t = BUILD[task]()
        print(f"\n== {t.name}: history {len(t.yh)}, pool {t.N}, domain AUC {t.auc:.3f}, corr(J, y) {np.corrcoef(t.Jp[:, 0], t.yp)[0, 1]:.3f}", flush=True)
        res = []
        for B in a.budgets or ([40, 100] if task.startswith("arena") else [100, 300]):
            d = summarize(t, B, Parallel(a.jobs)(delayed(one_rep)(t, B, 1000 * B + s) for s in range(a.reps))); res.append(d)
            print(f"-- budget {B}\n{d.drop(columns=['task', 'budget']).round(4).to_string(index=False)}", flush=True)
        pd.concat(res).to_csv(Path(a.out) / f"{t.name}.csv", index=False)
