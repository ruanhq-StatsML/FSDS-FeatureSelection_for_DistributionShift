"""Natural drift on TDSRec (click label), no injected drift.

(1) Detection: for day pairs (1, d), session-level permutation tests of the slope-change z (max / HC / sum of squares),
    a domain-classifier AUC (covariate shift) and the AUC loss of a model trained on day 1 evaluated on day d.
(2) Attribution + downstream test on selected pairs: attribution scores from batch A and half of batch B; then drop
    the top-k attributed features from a model trained on A and evaluate on the other half of B (session-disjoint).
    Compared with dropping k random features (mean of 20 draws) and with no removal.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import log_loss, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_ultrahigh_dim as bu  # noqa: E402
import paired_attribution as pa  # noqa: E402
import tdsrec_digest as td  # noqa: E402
from detect_weak_shift import Stats, global_stats  # noqa: E402

DATA = os.path.join(HERE, "..", "data", "tdsrec", "s3k")


def design(dfs, man, a, b, sessions, rng):
    ref = [dfs[a], dfs[b]]
    out = {}
    for d in (a, b):
        ids = dfs[d].session.unique()
        keep = rng.choice(ids, size=sessions, replace=False)
        out[d] = dfs[d][dfs[d].session.isin(keep)]
    XA, yA, gA, names = td.get_xy(out[a], man, freq_ref=ref)
    XB, yB, gB, _ = td.get_xy(out[b], man, freq_ref=ref)
    return XA, yA, gA, XB, yB, gB, names


def detect(XA, yA, gA, XB, yB, gB, B, rng):
    X, y = np.vstack([XA, XB]), np.r_[yA, yB].astype(float)
    S = Stats(X, y, len(XA))
    sess = np.r_[gA, gB + 10**9]
    uniq, inv = np.unique(sess, return_inverse=True)
    is_a = np.r_[np.ones(len(uniq) // 2 + len(uniq) % 2), np.zeros(len(uniq) // 2)]
    true_a = np.zeros(len(uniq))
    true_a[np.unique(inv[: len(XA)])] = 1
    p = XA.shape[1]
    obs = global_stats(np.nan_to_num(S.z((true_a[inv]).astype(np.float32))), np.arange(0), p)
    null = {k: [] for k in obs}
    for _ in range(B):
        g = rng.permutation(true_a)[inv].astype(np.float32)
        s = global_stats(np.nan_to_num(S.z(g)), np.arange(0), p)
        for k in null:
            null[k].append(s[k])
    pv = {f"p_{k}": (1 + np.sum(np.array(null[k]) >= obs[k])) / (B + 1) for k in ("max", "HC", "sumsq")}
    return {**{f"stat_{k}": obs[k] for k in ("max", "HC", "sumsq")}, **pv}


def split_sessions(g, rng, frac=0.5):
    u = np.unique(g)
    half = set(rng.choice(u, size=int(frac * len(u)), replace=False).tolist())
    return np.array([s in half for s in g])


def drift_perf(XA, yA, gA, XB, yB, gB, rng):
    """Model trained on part of A; evaluated on held-out A vs B."""
    tr = split_sessions(gA, rng, 0.5)
    m = HGB(max_iter=150, learning_rate=0.08, random_state=0).fit(XA[tr], yA[tr])
    auc_a = roc_auc_score(yA[~tr], m.predict_proba(XA[~tr])[:, 1])
    auc_b = roc_auc_score(yB, m.predict_proba(XB)[:, 1])
    ll_a = log_loss(yA[~tr], m.predict_proba(XA[~tr])[:, 1])
    ll_b = log_loss(yB, m.predict_proba(XB)[:, 1])
    return dict(auc_A_heldout=auc_a, auc_B=auc_b, ll_A_heldout=ll_a, ll_B=ll_b)


def domain_auc(XA, gA, XB, gB, rng):
    X, W = np.vstack([XA, XB]), np.r_[np.zeros(len(XA)), np.ones(len(XB))]
    g = np.r_[gA, gB + 10**9]
    te = split_sessions(g, rng, 0.5)
    m = HGB(max_iter=100, random_state=0).fit(X[~te], W[~te])
    return roc_auc_score(W[te], m.predict_proba(X[te])[:, 1])


def attribution_scores(XA, yA, XB, yB, seed):
    X, Y = np.vstack([XA, XB]), np.r_[yA, yB].astype(float)
    W = np.r_[np.zeros(len(XA)), np.ones(len(XB))].astype(int)
    p = XA.shape[1]
    sc = {}
    fit = bu.permucate_fit(X, Y, W, seed, 100)
    sc["permucate"] = bu.permucate_vimp(fit, seed + 5, 25, 20)[0]
    sc["sgshift_spec"], sc["sgshift_misspec"] = bu.sgshift_l1(
        XA.astype(np.float32), yA.astype(float), XB.astype(np.float32), yB.astype(float), seed + 10
    )
    src = bu.rf_reg(seed, 100).fit(XA, yA.astype(float))
    sc["sgshift_path"] = pa.sgshift_path_entry(XB.astype(np.float32), yB - src.predict(XB))
    S = Stats(X, Y, len(XA))
    z = np.nan_to_num(S.z(np.r_[np.ones(len(XA)), np.zeros(len(XB))].astype(np.float32)))
    sc["zscore"] = np.maximum(np.abs(z[:p]), np.abs(z[p:]))
    sc["rf_domain"] = bu.rf_domain_importance(X, W, seed)
    return sc


def removal_test(sc, XA, yA, XB, yB, gB, names, rng, ks=(5, 10, 20, 40)):
    ev = split_sessions(gB, rng, 0.5)
    p = XA.shape[1]
    rows = []

    def fit_eval(drop):
        keep = np.setdiff1d(np.arange(p), drop)
        m = HGB(max_iter=150, learning_rate=0.08, random_state=0).fit(XA[:, keep], yA)
        pr = m.predict_proba(XB[ev][:, keep])[:, 1]
        return roc_auc_score(yB[ev], pr), log_loss(yB[ev], pr)

    base = fit_eval(np.array([], dtype=int))
    rows.append(dict(method="none", k=0, auc=base[0], ll=base[1]))
    for k in ks:
        rr = np.array([fit_eval(rng.choice(p, k, replace=False)) for _ in range(6)])
        rows.append(dict(method="random", k=k, auc=rr[:, 0].mean(), ll=rr[:, 1].mean()))
        for m, s in sc.items():
            top = np.argsort(-np.nan_to_num(s, nan=-1e300), kind="stable")[:k]
            a_, l_ = fit_eval(top)
            rows.append(dict(method=m, k=k, auc=a_, ll=l_))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=1000)
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--detect_pairs", default="1-2,1-3,1-4,1-5,1-6,1-7,6-7")
    ap.add_argument("--attr_pairs", default="1-7,1-4,6-7,1-2")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    man = pd.read_csv(os.path.join(DATA, "feature_manifest.csv"))
    dfs = td.load_days(DATA, range(1, 8))
    det = []
    for pr in filter(None, a.detect_pairs.split(",")):
        d1, d2 = map(int, pr.split("-"))
        rng = np.random.default_rng(a.seed + 10 * d1 + d2)
        XA, yA, gA, XB, yB, gB, names = design(dfs, man, d1, d2, a.sessions, rng)
        t0 = time.perf_counter()
        r = dict(
            pair=pr,
            **detect(XA, yA, gA, XB, yB, gB, a.B, rng),
            domain_auc=domain_auc(XA, gA, XB, gB, rng),
            **drift_perf(XA, yA, gA, XB, yB, gB, rng),
        )
        det.append(r)
        pd.DataFrame(det).to_csv(os.path.join(a.out, "detection.csv"), index=False)
        print(
            f"[detect {pr}] {time.perf_counter() - t0:.0f}s "
            + json.dumps({k: round(v, 4) for k, v in r.items() if k != "pair"}),
            flush=True,
        )
    allrows, scores_store = [], {}
    for pr in filter(None, a.attr_pairs.split(",")):
        d1, d2 = map(int, pr.split("-"))
        rng = np.random.default_rng(a.seed + 7 * d1 + d2)
        XA, yA, gA, XB, yB, gB, names = design(dfs, man, d1, d2, a.sessions, rng)
        t0 = time.perf_counter()
        sc = attribution_scores(XA, yA, XB, yB, a.seed + d2)
        pd.DataFrame({m: s for m, s in sc.items()}, index=names).to_csv(os.path.join(a.out, f"scores_{pr}.csv"))
        rows = removal_test(sc, XA, yA, XB, yB, gB, names, rng)
        for r in rows:
            r["pair"] = pr
        allrows += rows
        pd.DataFrame(allrows).to_csv(os.path.join(a.out, "removal.csv"), index=False)
        print(f"[attr {pr}] {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
