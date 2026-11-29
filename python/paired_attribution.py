"""Paired attribution comparison on identical data: PermuCATE vs SGShift vs a simple drift statistic.

Setting: p = 15000, n_exist = n_new = 750, 38 drifting alphas (0.25% of p), no PCA.
Scores on all p features:
  permucate           PermuCATE (benchmark)
  sgshift_spec/misspec  SGShift L1 with BIC path selection (benchmark, as in run_one)
  sgshift_path        SGShift-type L1 with a lambda-free score: first lambda on the path at which a feature enters,
                      columns standardised within batch 2, source = RF fitted on batch 1
  zscore              |standardised change in marginal slope| of x_j and x_j^2 between the batches (detect_weak_shift.Stats)
Also within an oracle candidate set (all of D plus random non-drift fill to K = 500): AUC of each score restricted to it.
Two settings: clean (shift x1) and messy (shift x0.25, messy features with covariate-shift decoys).
Seeds match hard_setting_benchmark (2026 + 1000 * rep). Writes results.csv incrementally and summary.md.
"""

import argparse
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import lasso_path
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_ultrahigh_dim as bu  # noqa: E402
import hard_setting_benchmark as hs  # noqa: E402
from detect_weak_shift import Stats  # noqa: E402

SETTINGS = {
    "clean_sr1": dict(shift_ratio=1.0, messy=False),
    "messy_sr0.25": dict(shift_ratio=0.25, messy=True),
    "ar1_sr1": dict(shift_ratio=1.0, messy=False, dgp="ar1"),
    "ar1_sr0.25": dict(shift_ratio=0.25, messy=False, dgp="ar1"),
    "nl_sr1": dict(shift_ratio=1.0, messy=False, dgp="nl"),
    "nl_sr0.25": dict(shift_ratio=0.25, messy=False, dgp="nl"),
    "nl_sr4": dict(shift_ratio=4.0, messy=False, dgp="nl"),
}
DEFAULT_SETTINGS = ["clean_sr1", "messy_sr0.25"]
METHODS = ["permucate", "sgshift_spec", "sgshift_misspec", "sgshift_path", "zscore"]
PAIRS = [
    ("permucate", "sgshift_path"),
    ("permucate", "sgshift_spec"),
    ("permucate", "zscore"),
    ("sgshift_path", "zscore"),
    ("sgshift_path", "sgshift_spec"),
]


def _ar1_draw(rng, n, p, rho):
    E = rng.standard_normal((n, p)).astype(np.float32)
    X = np.empty_like(E)
    X[:, 0] = E[:, 0]
    c = np.float32(np.sqrt(1.0 - rho**2))
    for j in range(1, p):
        X[:, j] = rho * X[:, j - 1] + c * E[:, j]
    return X


def make_nonlinear_pair(n, p, rho, seed, frac_signal=0.005, snr=1.0, shift_ratio=1.0, frac_drift=0.5):
    """Third DGP: highly non-linear. Same AR(1) design and signal-set size as the linear DGP, but each signal column enters
    through a high-frequency term amp*cos(w x + phi) (w in {2, 3}; almost orthogonal to x and x^2) plus random pairwise
    products. Drift in half of the signal columns is a phase flip (sign change of the oscillation) or a frequency change
    (2 <-> 3), so the marginal linear and quadratic slopes barely move. Var(drift component of Y) = shift_ratio * snr."""
    rng = np.random.default_rng(seed)
    X1, X2 = _ar1_draw(rng, n, p, rho), _ar1_draw(rng, n, p, rho)
    s_ = max(2, int(round(frac_signal * p)))
    S = np.sort(rng.choice(p, size=s_, replace=False))
    amp = rng.uniform(0.5, 1.5, size=s_) * rng.choice([-1.0, 1.0], size=s_)
    w = rng.choice([2.0, 3.0], size=s_)
    phi = rng.uniform(0, 2 * np.pi, size=s_)
    pos = rng.permutation(s_)
    pr = pos[: 2 * (s_ // 2)].reshape(-1, 2)
    pamp = rng.uniform(0.3, 1.0, size=len(pr)) * rng.choice([-1.0, 1.0], size=len(pr))
    dpos = np.sort(rng.choice(s_, size=max(1, int(round(frac_drift * s_))), replace=False))
    amp2, w2, phi2 = amp.copy(), w.copy(), phi.copy()
    flip = rng.integers(0, 2, size=len(dpos)).astype(bool)
    for i, f_ in zip(dpos, flip):
        if f_:
            phi2[i] = phi[i] + np.pi
        else:
            w2[i] = 5.0 - w[i]
    pm = np.ones(len(pr))
    drifted = np.zeros(s_, bool)
    drifted[dpos] = True
    pm[drifted[pr[:, 0]] | drifted[pr[:, 1]]] = 0.0

    def signal(X, a, ww, ph, pmult):
        Z = X[:, S].astype(np.float64)
        f = (a * np.cos(ww * Z + ph)).sum(1)
        f += (pamp * pmult * Z[:, pr[:, 0]] * Z[:, pr[:, 1]]).sum(1)
        return f

    f1 = signal(X1, amp, w, phi, 1.0)
    scale = np.sqrt(snr / (f1.var() + 1e-12))
    f2_old = signal(X2, amp, w, phi, 1.0)
    gap = signal(X2, amp2, w2, phi2, pm) - f2_old
    lam = np.sqrt(shift_ratio * snr / (scale**2 * gap.var() + 1e-12))
    Y1 = scale * f1 + rng.standard_normal(n)
    Y2 = scale * (f2_old + lam * gap) + rng.standard_normal(n)
    return X1, Y1, X2, Y2, S[dpos], S


def make_ar1_linear_pair(n, p, rho, seed, frac_signal=0.005, snr=1.0, shift_ratio=1.0, frac_drift=0.5):
    """Second DGP: Gaussian AR(1) design along the column index (neighbours of a signal column are correlated decoys),
    linear mean function with Gaussian noise, and concept drift as an additive change of half of the signal coefficients.
    P(X) is identical in both batches. Var(drift component of Y) = shift_ratio * snr."""
    rng = np.random.default_rng(seed)

    def draw():
        E = rng.standard_normal((n, p)).astype(np.float32)
        X = np.empty_like(E)
        X[:, 0] = E[:, 0]
        c = np.float32(np.sqrt(1.0 - rho**2))
        for j in range(1, p):
            X[:, j] = rho * X[:, j - 1] + c * E[:, j]
        return X

    X1, X2 = draw(), draw()
    s_ = max(2, int(round(frac_signal * p)))
    S = np.sort(rng.choice(p, size=s_, replace=False))
    beta = rng.uniform(0.5, 1.5, size=s_) * rng.choice([-1.0, 1.0], size=s_)
    dpos = np.sort(rng.choice(s_, size=max(1, int(round(frac_drift * s_))), replace=False))
    delta = np.zeros(s_)
    delta[dpos] = rng.uniform(0.5, 1.0, size=len(dpos)) * rng.choice([-1.0, 1.0], size=len(dpos))
    f1 = X1[:, S] @ beta
    scale = np.sqrt(snr / (f1.var() + 1e-12))
    gap = X2[:, S] @ delta
    lam = np.sqrt(shift_ratio * snr / (scale**2 * gap.var() + 1e-12))
    Y1 = scale * f1 + rng.standard_normal(n)
    Y2 = scale * (X2[:, S] @ beta + lam * gap) + rng.standard_normal(n)
    return X1, Y1, X2, Y2, S[dpos], S


def sgshift_path_entry(X2, r):
    Xd = ((X2 - X2.mean(0)) / (X2.std(0) + 1e-8)).astype(np.float32)
    r = r - r.mean()
    lam_max = np.abs(Xd.T @ r).max() / len(r)
    alphas = lam_max * np.logspace(0, -1.2, 40)
    _, coefs, _ = lasso_path(Xd, r, alphas=alphas, max_iter=1000, tol=1e-4)
    nz = np.abs(coefs) > 1e-8
    first = np.where(nz.any(1), nz.argmax(1), 99)
    return -first.astype(float) + 1e-3 * np.abs(coefs[:, -1])


def metrics(score, D, dec, p, rng, K):
    s = np.nan_to_num(np.asarray(score, float), nan=-1e300, neginf=-1e300, posinf=1e300)
    y = np.isin(np.arange(p), D).astype(int)
    top = np.argsort(-s, kind="stable")[: len(D)]
    fill = rng.choice(np.setdiff1d(np.arange(p), D), K - len(D), replace=False)
    cand = np.union1d(D, fill)
    within = roc_auc_score(np.isin(cand, D).astype(int), s[cand])
    return dict(
        ap=average_precision_score(y, s),
        within_ap=average_precision_score(np.isin(cand, D).astype(int), s[cand]),
        auc=roc_auc_score(y, s),
        prec=np.isin(top, D).mean(),
        decoy=np.isin(top, dec).mean() if len(dec) else np.nan,
        within_auc=within,
    )


def run_rep(setting, rep, a):
    cfg = SETTINGS[setting]
    seed = a.seed + 1000 * rep
    p = a.p
    if cfg.get("dgp") == "nl":
        X1, Y1, X2, Y2, D, A = make_nonlinear_pair(a.n, p, 0.5, seed, a.frac_signal, 1.0, cfg["shift_ratio"], 0.5)
    elif cfg.get("dgp") == "ar1":
        X1, Y1, X2, Y2, D, A = make_ar1_linear_pair(a.n, p, 0.5, seed, a.frac_signal, 1.0, cfg["shift_ratio"], 0.5)
    else:
        X1, Y1, X2, Y2, D, A = bu.make_quant_concept_pair(
            a.n,
            p,
            0.5,
            seed,
            frac_signal=a.frac_signal,
            snr=1.0,
            shift_ratio=cfg["shift_ratio"],
            frac_drift=0.5,
            return_alpha=True,
        )
    dec = np.array([], dtype=int)
    if cfg["messy"]:
        X1, X2, dec = hs.messify(X1, X2, A, seed + 77)
    rargs = SimpleNamespace(
        methods=["permucate", "sgshift_l1_spec", "sgshift_l1_misspec"],
        n_estimators=100,
        n_perm=25,
        n_neighbors=20,
        n_null=30,
        boruta_iter=15,
    )
    t0 = time.perf_counter()
    scores, _, times, errors, _ = bu.run_one(X1, Y1, X2, Y2, D, rargs, seed)
    scores = {
        "permucate": scores["permucate"],
        "sgshift_spec": scores["sgshift_l1_spec"],
        "sgshift_misspec": scores["sgshift_l1_misspec"],
    }
    t_bu = time.perf_counter() - t0
    src = bu.rf_reg(seed, 100).fit(X1, Y1)
    t1 = time.perf_counter()
    scores["sgshift_path"] = sgshift_path_entry(X2.astype(np.float32), Y2 - src.predict(X2))
    t_path = time.perf_counter() - t1
    t2 = time.perf_counter()
    S = Stats(np.vstack([X1, X2]), np.r_[Y1, Y2], len(X1))
    z = S.z(np.r_[np.ones(len(X1)), np.zeros(len(X2))].astype(np.float32))
    scores["zscore"] = np.maximum(np.abs(z[:p]), np.abs(z[p:]))
    t_z = time.perf_counter() - t2
    rng = np.random.default_rng(seed + 123)
    rows = []
    for m in METHODS:
        sec = {
            "permucate": times.get("permucate", np.nan),
            "sgshift_spec": times.get("sgshift_l1_spec", np.nan),
            "sgshift_misspec": times.get("sgshift_l1_misspec", np.nan),
            "sgshift_path": t_path,
            "zscore": t_z,
        }[m]
        rows.append(
            dict(setting=setting, rep=rep, method=m, sec=sec, n_drift=len(D), **metrics(scores[m], D, dec, p, rng, a.K))
        )
    print(f"[{setting} rep {rep}] benchmark {t_bu:.0f}s errors={errors}", flush=True)
    return rows


def summarize(d, title="Paired attribution comparison (p=15000, n=750, 38 drifting alphas)"):
    out = [f"# {title}\n"]
    for st, g in d.groupby("setting"):
        R = g.rep.nunique()
        out.append(f"## {st}: {R} replicates\n")
        t = (
            g.groupby("method")
            .agg(
                AUC=("auc", "mean"),
                AUC_se=("auc", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
                precision=("prec", "mean"),
                decoy_share=("decoy", "mean"),
                within_oracle_AUC=("within_auc", "mean"),
                within_se=("within_auc", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
                AUPRC=("ap", "mean"),
                AUPRC_se=("ap", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
                oracle_set_AUPRC=("within_ap", "mean"),
            )
            .reindex(METHODS)
            .round(4)
        )
        out += [t.to_markdown(), ""]
        piv = g.pivot(index="rep", columns="method", values="auc")
        wpiv = g.pivot(index="rep", columns="method", values="within_auc")
        apiv = g.pivot(index="rep", columns="method", values="ap")
        wapiv = g.pivot(index="rep", columns="method", values="within_ap")
        rows = []
        for a_, b_ in PAIRS:
            for label, pv in (
                ("all p AUC", piv),
                ("oracle set AUC", wpiv),
                ("all p AUPRC", apiv),
                ("oracle set AUPRC", wapiv),
            ):
                diff = (pv[a_] - pv[b_]).dropna()
                n = len(diff)
                se = diff.std(ddof=1) / np.sqrt(n)
                tcrit = stats.t.ppf(0.975, n - 1)
                rows.append(
                    [
                        f"{a_} - {b_}",
                        label,
                        f"{diff.mean():+.4f}",
                        f"[{diff.mean() - tcrit * se:+.4f}, {diff.mean() + tcrit * se:+.4f}]",
                        f"{(diff > 0).sum()}/{n}",
                    ]
                )
        out += ["| comparison | metric | mean diff | 95% CI | wins |", "|---|---|---|---|---|"]
        out += ["| " + " | ".join(r) + " |" for r in rows]
        out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=750)
    ap.add_argument("--p", type=int, default=15000)
    ap.add_argument("--frac_signal", type=float, default=0.005)
    ap.add_argument("--K", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--settings", nargs="+", default=DEFAULT_SETTINGS, choices=list(SETTINGS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    csv = os.path.join(a.out, "results.csv")
    rows = pd.read_csv(csv).to_dict("records") if os.path.exists(csv) else []
    done = {(r["setting"], r["rep"]) for r in rows}
    for rep in range(a.reps):
        for st in a.settings:
            if (st, rep) in done:
                continue
            rows += run_rep(st, rep, a)
            pd.DataFrame(rows).to_csv(csv, index=False)
    d = pd.DataFrame(rows)
    text = summarize(d)
    open(os.path.join(a.out, "summary.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
