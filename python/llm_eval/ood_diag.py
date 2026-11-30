"""Diagnostics for OOD-tilted auditing: (1) residual-sd model, (2) exact CI width vs uniform, (3) subgroup coverage.

Tasks: tabular (ood_eval.realdata), Arena pooled over the 3 model pairs, MT-Bench human vs GPT-4 pair judge.
Everything is computed on a fixed target pool with known residuals r = y - f, so design variances are EXACT:
    Var_G = (1/|G|^2) sum_{i in G} (1 - pi_i) / pi_i * r_i^2          (Poisson IPW-PPI)
and the expected Wald half-width is z * sqrt(Var_G). Monte Carlo is only used for coverage.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm, spearmanr, t as student_t
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ood_eval.realdata import _probs, hist_setup, load  # noqa: E402
from run_arena import JUDGES, PAIRS, load_pair, calibrate_binary  # noqa: E402


def domain_prob(A, B, seed=0):
    """Cross-fitted P(B | x) for rows of A and of B (balanced classes)."""
    X = np.vstack([A, B]); d = np.r_[np.zeros(len(A), int), np.ones(len(B), int)]; p = np.empty(len(X))
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=seed).split(X, d):
        m = RandomForestClassifier(100, max_depth=6, min_samples_leaf=10, class_weight="balanced", n_jobs=1, random_state=seed)
        p[te] = m.fit(X[tr], d[tr]).predict_proba(X[te])[:, 1]
    return p[:len(A)], p[len(A):]


def rank(s):
    return np.argsort(np.argsort(s)) / len(s)


def build(name, Zh, yh, Z, y, ood=None, seed=0):
    """Proxy g and residual-sd models fitted on history only; the pool labels y are used only for diagnostics.

    Returns dict with proxy, u (standard sd model) and u_iw (history reweighted towards the pool by the domain density ratio).
    """
    gbm = lambda: HistGradientBoostingRegressor(max_iter=150, learning_rate=.05, random_state=seed)
    oof = cross_val_predict(gbm(), Zh, yh, cv=KFold(5, shuffle=True, random_state=seed))
    g = np.clip(gbm().fit(Zh, yh).predict(Z), yh.min(), yh.max())
    ph, pp = domain_prob(Zh, Z, seed)
    w = np.clip(ph / np.clip(1 - ph, 1e-3, None), .05, 20); w = w / w.mean()
    res2 = (yh - oof) ** 2
    def sd(sample_weight):
        rf = RandomForestRegressor(200, min_samples_leaf=10, random_state=seed, n_jobs=1).fit(Zh, res2, sample_weight=sample_weight)
        vh = np.clip(rf.predict(Z), 0, None)
        return np.sqrt(vh + .1 * vh.mean() + 1e-12)
    return dict(name=name, y=y, f=g, u=sd(None), u_iw=sd(w), ood=pp if ood is None else ood, domain_auc_proxy=np.nan)


def task_tabular(name, region="random", n_hist=1000, seed=0):
    data = load(name); fs, s, y, kind = data
    ev, proxies, u, ood = hist_setup(data, n_hist, seed, region)
    Z = fs["All"]; rng = np.random.default_rng(seed); perm = rng.permutation(len(y))
    if region == "low_ood":
        rk = rank(s); h = perm[rk[perm] < .5][:n_hist]
    else:
        h = perm[:n_hist]
    T = build(name, Z[h], y[h], Z[ev], y[ev], ood=ood, seed=seed)
    T["u"] = u
    return T


def task_arena(judge, order="prompt_len", seed=0):
    from run_arena import reorder
    Zs, ys, fs_, ref_n = [], [], [], []
    for pair in PAIRS:
        df, X, y = reorder(*load_pair(Path("data/arena"), pair), order)
        N = len(y); ref, hist, tgt = np.split(np.arange(N), [int(.25 * N), int(.5 * N)])
        f = df[judge].to_numpy(float)
        pid = np.full(N, list(PAIRS).index(pair), float)
        Zs.append(np.c_[X, f, pid]); ys.append(y); fs_.append((ref, hist, tgt))
    Zh = np.vstack([Z[np.r_[r, h]] for Z, (r, h, _) in zip(Zs, fs_)]); yh = np.concatenate([y[np.r_[r, h]] for y, (r, h, _) in zip(ys, fs_)])
    Zt = np.vstack([Z[t] for Z, (_, _, t) in zip(Zs, fs_)]); yt = np.concatenate([y[t] for y, (_, _, t) in zip(ys, fs_)])
    return build(f"arena/{judge}", Zh, yh, Zt, yt, seed=seed)


def load_mtbench(root="data/mtbench/data"):
    if not list(Path(root).glob("human-*.parquet")):
        from huggingface_hub import hf_hub_download, list_repo_files
        for f in list_repo_files("lmsys/mt_bench_human_judgments", repo_type="dataset"):
            if f.endswith(".parquet"):
                hf_hub_download("lmsys/mt_bench_human_judgments", f, repo_type="dataset", local_dir=Path(root).parent)
    h = pd.read_parquet(next(Path(root).glob("human-*.parquet"))); g = pd.read_parquet(next(Path(root).glob("gpt4_pair-*.parquet")))
    key = ["question_id", "model_a", "model_b", "turn"]
    m = h.merge(g[key + ["winner"]], on=key, suffixes=("_h", "_g"))
    score = lambda w: np.where(w == "model_a", 1., np.where(w == "model_b", 0., .5))
    y, f = score(m.winner_h.to_numpy()), score(m.winner_g.to_numpy())
    models = {k: i for i, k in enumerate(sorted(set(m.model_a) | set(m.model_b)))}
    ln = lambda c: np.log1p(m[c].map(lambda x: sum(len(str(t.get("content", ""))) for t in x if t.get("role") == "assistant")).to_numpy(float))
    cat = (m.question_id.to_numpy() - 81) // 10
    X = np.c_[m.turn, ln("conversation_a"), ln("conversation_b"), m.model_a.map(models), m.model_b.map(models), cat]
    return X, y, f, cat


def task_mtbench(seed=0):
    """Shift by question category: history = open-ended (writing, roleplay, stem, humanities), pool = reasoning/math/coding/extraction."""
    X, y, f, cat = load_mtbench(); hard = np.isin(cat, [2, 3, 4, 5])
    Z = np.c_[X[:, :5], f]  # category itself is not a feature: the shift must be detected from content/length/models
    return build("mtbench/gpt4_pair", Z[~hard], y[~hard], Z[hard], y[hard], seed=seed)


def designs(T, B):
    N = len(T["y"]); rk = rank(T["ood"]); r = T["y"] - T["f"]; u, ui = T["u"], T["u_iw"]
    D = {"uniform": (np.ones(N), 0.), "sd": (u, 0.), "sd*tilt1 (a=.5)": (u * (1 + rk), .5), "sd*tilt4 (a=.5)": (u * (1 + 4 * rk), .5),
         "sd_iw": (ui, 0.), "sd_iw*tilt1 (a=.5)": (ui * (1 + rk), .5), "oracle|r| (a=.1)": (np.abs(r) + 1e-9, .1)}
    return {k: _probs(w, B, N, a) for k, (w, a) in D.items()}


def groups(ood):
    rk = rank(ood); N = len(ood)
    G = {"all": np.arange(N), "top20": np.where(rk >= .8)[0], "bottom80": np.where(rk < .8)[0]}
    G.update({f"d{k}": np.where((rk >= k / 10) & (rk < (k + 1) / 10))[0] for k in range(10)})
    return G


def calibration(T):
    r2 = (T["y"] - T["f"]) ** 2; rk = rank(T["ood"]); out = dict(task=T["name"], N=len(r2), mean_r2=r2.mean())
    out["spearman_u_absr"] = spearmanr(T["u"], np.sqrt(r2)).statistic; out["spearman_uiw_absr"] = spearmanr(T["u_iw"], np.sqrt(r2)).statistic
    out["spearman_ood_r2"] = spearmanr(rk, r2).statistic
    for tag, u in (("u", T["u"]), ("uiw", T["u_iw"])):
        base = r2.mean() / (u ** 2).mean()
        for k in range(10):
            ix = (rk >= k / 10) & (rk < (k + 1) / 10)
            out[f"ratio_{tag}_d{k}"] = (r2[ix].mean() / (u[ix] ** 2).mean()) / base
    return out


def exact_widths(T, frac, z=1.959964):
    N = len(T["y"]); B = max(30, int(round(frac * N))); r = T["y"] - T["f"]; G = groups(T["ood"]); rows = []
    P = designs(T, B)
    for m, pi in P.items():
        row = dict(task=T["name"], N=N, budget=B, design=m)
        for g, ix in G.items():
            row[f"hw_{g}"] = z * np.sqrt(np.sum((1 - pi[ix]) / pi[ix] * r[ix] ** 2)) / len(ix)
            row[f"n_{g}"] = pi[ix].sum()
        rows.append(row)
    df = pd.DataFrame(rows); base = df[df.design == "uniform"].iloc[0]
    for c in [c for c in df if c.startswith("hw_")]:
        df["ratio_" + c[3:]] = df[c] / base[c]
    return df


def coverage_rep(seed, y, f, P, G):
    N = len(y); r = y - f; rng = np.random.default_rng(seed); rows = []
    for m, pi in P.items():
        xi = rng.random(N) < pi; rr = np.where(xi, r, 0.)
        for g, ix in G.items():
            est = f[ix].mean() + np.sum(rr[ix] / pi[ix]) / len(ix); truth = y[ix].mean()
            se = np.sqrt(np.sum(xi[ix] * (1 - pi[ix]) / pi[ix] ** 2 * rr[ix] ** 2)) / len(ix); na = int(xi[ix].sum())
            tz = student_t.ppf(.975, max(na - 1, 1))
            rows.append((m, g, pi[ix].sum(), na, abs(est - truth) <= 1.959964 * se, abs(est - truth) <= tz * se))
    return rows


def coverage(T, frac, reps, jobs):
    N = len(T["y"]); B = max(30, int(round(frac * N))); G = groups(T["ood"]); P = designs(T, B)
    P = {k: P[k] for k in ("uniform", "sd*tilt1 (a=.5)", "sd*tilt4 (a=.5)")}
    res = Parallel(n_jobs=jobs)(delayed(coverage_rep)(s, T["y"], T["f"], P, G) for s in range(reps))
    df = pd.DataFrame([x for r in res for x in r], columns=["design", "group", "n_exp", "n_aud", "cov_z", "cov_t"])
    df["task"] = T["name"]; return df


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/diag"); ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--frac", type=float, default=.08); ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--tabular", nargs="*", default=["adult", "bank", "electricity", "magic", "california"])
    a = ap.parse_args(); Path(a.out).mkdir(parents=True, exist_ok=True)
    tasks = [task_mtbench()] + [task_arena(j) for j in JUDGES] + [task_tabular(n, "low_ood") for n in a.tabular]
    cal = pd.DataFrame([calibration(T) for T in tasks]); cal.round(3).to_csv(f"{a.out}/sd_calibration.csv", index=False)
    wid = pd.concat([exact_widths(T, a.frac) for T in tasks]); wid.round(4).to_csv(f"{a.out}/exact_widths.csv", index=False)
    cov = pd.concat([coverage(T, a.frac, a.reps, a.jobs) for T in tasks]); cov.to_csv(f"{a.out}/coverage_cells.csv.gz", index=False)
    print("done", [T["name"] for T in tasks])


if __name__ == "__main__":
    main()
