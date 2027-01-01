"""Paired adaptations of the author's two public reference modules.

CFPerm/Python/src/CFPerm_alternative_utils.py @ eef77b2e27f3ec011dd11bc118ed29e5c976c406
FSDS-FeatureSelection_for_DistributionShift/python/gen_fsds/conceptdrift.py
@ c3a7f8155354966913d0281560eabfd5bd32b98b
Adaptations: time groups, swap blocks instead of rows, bounded forest sizes,
held-out per-feature losses, plus-one descriptive reference tails.
No treatment or exchangeability claim for temporal order.
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from .model import design, SEED, KEY


def _as_1d(x) -> np.ndarray:
    return np.asarray(x).reshape(-1)


def _safe_normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    s = float(np.sum(v))
    return v / s if np.isfinite(s) and s > 0 else np.zeros_like(v)


def _fit_cf_importance(
    X: np.ndarray,
    Y: np.ndarray,
    W: np.ndarray,
    *,
    groups: np.ndarray,
    seed: int = 0,
    n_estimators: int = 300,
    min_samples_leaf: int = 10,
    max_depth: Optional[int] = None,
    normalize: bool = True,
) -> np.ndarray:
    """
    Fit a causal forest for batch-effect heterogeneity and return feature_importances_.

    W is the batch indicator (0=existing, 1=new). Under H0 (no shift),
    tau(x)=E[Y|X=x,W=1]-E[Y|X=x,W=0] = 0 for all x.

    Requires: econml + scikit-learn.
    """
    try:
        from econml.dml import CausalForestDML
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import LogisticRegression
    except Exception as e:
        raise ImportError(
            "This method requires `econml` and `scikit-learn`.\n"
            "Install: pip install econml scikit-learn"
        ) from e
    X = np.asarray(X)
    Y = _as_1d(Y)
    W = _as_1d(W)
    p = X.shape[1]
    uniq = np.unique(W)
    binary01 = (
        uniq.size <= 2
        and np.all(np.isin(uniq, (0, 1)))
        and np.issubdtype(W.dtype, np.integer)
    )
    # Residualized W is float and not {0,1}; use continuous-treatment path + KFold
    # so econml never asks for propensity folds missing a treatment class.
    discrete_treatment = bool(binary01)
    if discrete_treatment:
        W_fit = W.astype(int)
        model_t = LogisticRegression(
            solver="lbfgs",
            max_iter=2000,
            random_state=seed,
        )
        cv_t = list(GroupKFold(n_splits=3).split(X, W_fit, groups))
    else:
        W_fit = W.astype(float)
        model_t = RandomForestRegressor(
            n_estimators=120,
            min_samples_leaf=5,
            max_features=max(1, int(round(p / 3))),
            random_state=seed,
            n_jobs=4,
        )
        cv_t = list(GroupKFold(n_splits=3).split(X, W_fit, groups))
    model_y = RandomForestRegressor(
        n_estimators=20,
        max_depth=10,
        max_samples=0.40,
        min_samples_leaf=5,
        max_features=max(1, int(round(p / 3))),
        random_state=seed,
        n_jobs=4,
    )
    cf = CausalForestDML(
        model_y=model_y,
        model_t=model_t,
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_depth=max_depth,
        discrete_treatment=discrete_treatment,
        cv=cv_t,
        n_jobs=4,
        inference=False,
        max_samples=0.2,
        random_state=seed,
    )
    cf.fit(Y=Y, T=W_fit, X=X)
    if not hasattr(cf, "feature_importances_"):
        raise AttributeError(
            "Your econml version does not expose `feature_importances_` on CausalForestDML."
        )
    imp = np.asarray(cf.feature_importances_, dtype=float)
    imp = imp[:p] if imp.shape[0] >= p else np.pad(imp, (0, p - imp.shape[0]))
    return _safe_normalize(imp) if normalize else imp


def _rf(seed, leaf=5, n=48):
    return RandomForestRegressor(
        n,
        min_samples_leaf=leaf,
        max_features=0.5,
        n_jobs=4,
        max_depth=13,
        random_state=seed,
    )


class CDCtx:
    def __init__(self, X0, Y0, X1, Y1, seed, a, b, c, clip=0.02):
        X = np.vstack([X0, X1])
        Y = np.r_[Y0, Y1]
        T = np.r_[np.zeros(len(X0)), np.ones(len(X1))]
        iA, iB, iC = a, b, c
        self.X, self.Y, self.T = X, Y, T
        self.iA, self.iB, self.iC = iA, iB, iC
        self.p, self.seed = X.shape[1], seed
        a = iA
        self.mu0 = _rf(seed).fit(X[a][T[a] == 0], Y[a][T[a] == 0])
        self.mu1 = _rf(seed + 1).fit(X[a][T[a] == 1], Y[a][T[a] == 1])
        self.pi = RandomForestClassifier(
            100,
            min_samples_leaf=5,
            max_features="sqrt",
            n_jobs=4,
            random_state=seed + 2,
        ).fit(X[a], T[a])
        self.clip = clip
        self.phiB, self.phiC = self.phi(iB), self.phi(iC)
        self.tau = _rf(seed + 3, leaf=20).fit(X[iB], self.phiB)
        self.XA_B = X[np.r_[iA, iB]]

    def phi(self, idx):
        X, Y, T = self.X[idx], self.Y[idx], self.T[idx]
        pi = np.clip(self.pi.predict_proba(X)[:, 1], self.clip, 1 - self.clip)
        m0, m1 = self.mu0.predict(X), self.mu1.predict(X)
        return (Y - np.where(T == 1, m1, m0)) * (T - pi) / (pi * (1 - pi)) + (m1 - m0)


def m_cd_loco(ctx: CDCtx, **_):
    XB, XC = ctx.X[ctx.iB], ctx.X[ctx.iC]
    base = (ctx.phiC - ctx.tau.predict(XC)) ** 2
    ds = []
    for j in range(ctx.p):
        keep = [c for c in range(ctx.p) if c != j]
        tau = _rf(ctx.seed + 50 + j, leaf=20).fit(XB[:, keep], ctx.phiB)
        ds.append((ctx.phiC - tau.predict(XC[:, keep])) ** 2 - base)
    return np.column_stack(ds)


def load_pair(data):
    e, l = [pd.read_parquet(Path(data) / (k + ".parquet")) for k in ("early", "late")]
    pd.testing.assert_frame_equal(
        e[KEY + ["split", "target"]], l[KEY + ["split", "target"]]
    )
    x0, x1 = design(e, "early"), design(l, "late")
    if not x0.columns.equals(x1.columns):
        raise ValueError("different feature sets")
    return e, x0, x1


def paired_labels(time_id, replicate, seed=SEED):
    ids, idx = np.unique(time_id, return_inverse=True)
    flag = np.zeros(len(ids), dtype=np.int32)
    if replicate:
        flag = np.random.default_rng(seed + replicate).integers(
            0, 2, len(ids), dtype=np.int32
        )
    return np.r_[flag[idx], 1 - flag[idx]]


def cfperm(data, output, permutations=99, shard=0, shards=1, trees=48):
    """Time-block paired CFPerm. Uses the full paired sample as an exploratory diagnostic."""
    if not (0 <= shard < shards <= permutations + 1 and trees % 4 == 0 and trees > 0):
        raise ValueError("bad shard or tree count")
    d, x0, x1 = load_pair(data)
    folder = Path(output)
    folder.mkdir(exist_ok=True, parents=True)
    y = d.target.to_numpy(float) * 1e4
    time_id = d.time_id.to_numpy()
    groups = np.tile(time_id, 2)
    X = StandardScaler().fit_transform(np.vstack([x0, x1]).astype(float))
    Y = np.tile(y, 2)
    out = []
    for b in range(shard, permutations + 1, shards):
        W = paired_labels(time_id, b)
        imp = _fit_cf_importance(
            X,
            Y,
            W,
            groups=groups,
            seed=SEED,
            n_estimators=trees,
            min_samples_leaf=30,
            max_depth=9,
            normalize=True,
        )
        assert np.isfinite(imp).all()
        row = {"rep": b, **dict(zip(x0.columns, imp))}
        out.append(row)
        print("CF7|" + str(b) + "|" + ",".join(f"{v:.12g}" for v in imp), flush=True)
    draws = pd.DataFrame(out)
    draws.to_csv(folder / f"cf_{shard:02d}.csv", index=False)
    if shards == 1:
        cf_table(draws).to_csv(folder / "cfperm.csv", index=False)
    return draws


def cf_table(draws):
    z = draws.sort_values("rep").set_index("rep")
    if z.index.tolist() != list(range(len(z))) or len(z) < 2:
        raise ValueError("need exactly one observed and all randomization replicates")
    ref = z.iloc[1:].to_numpy()
    obs = z.iloc[0].to_numpy()
    return pd.DataFrame(
        dict(
            feature=z.columns,
            observed=obs,
            reference_mean=ref.mean(0),
            excess=obs - ref.mean(0),
            reference_q95=np.quantile(ref, 0.95, axis=0),
            tail=(1 + (ref >= obs).sum(0)) / len(z),
            max_tail=(1 + (ref.max(1)[:, None] >= obs).sum(0)) / len(z),
        )
    ).sort_values("excess", ascending=False)


def fsds(data, output):
    """Grouped CD-LOCO. A for nuisance, B for tau, C for paired risk contrasts."""
    d, x0, x1 = load_pair(data)
    dst = Path(output)
    dst.mkdir(exist_ok=True, parents=True)
    ids = np.sort(d.loc[d.split.ne("test"), "time_id"].unique())
    np.random.default_rng(SEED + 91).shuffle(ids)
    u = d.time_id.to_numpy()
    groups = np.tile(u, 2)
    a = np.flatnonzero(np.isin(groups, ids[: len(ids) // 2]))
    b = np.flatnonzero(np.isin(groups, ids[len(ids) // 2 :]))
    c = np.flatnonzero(np.tile(d.split.eq("test").to_numpy(), 2))
    assert len(np.unique(np.r_[a, b, c])) == len(groups) == len(a) + len(b) + len(c)
    y = d.target.to_numpy(float) * 1e4
    ctx = CDCtx(x0.to_numpy(), y, x1.to_numpy(), y, SEED, a, b, c)
    risk = m_cd_loco(ctx)
    p = ctx.pi.predict_proba(ctx.X[c])[:, 1]
    assert np.isfinite(risk).all()
    labels = groups[c]
    means = risk.mean(0)
    cl = pd.DataFrame(risk - means).groupby(labels).sum().to_numpy() / len(c)
    se = np.sqrt((cl * cl).sum(0) * len(cl) / (len(cl) - 1))
    out = pd.DataFrame(
        dict(feature=x0.columns, po_loco_bp2=means, se_time_conditional=se)
    )
    out.to_csv(dst / "fsds.csv", index=False)
    pd.DataFrame(risk, columns=x0.columns).assign(
        time_id=labels, half=ctx.T[c], stock_id=np.tile(d.stock_id.to_numpy(), 2)[c]
    ).to_parquet(dst / "paired_losses.parquet", index=False)
    print(
        "OVERLAP7",
        np.quantile(p, [0.01, 0.5, 0.99]),
        "n(A,B,C)",
        len(a),
        len(b),
        len(c),
    )
    for line in out.to_csv(index=False).splitlines():
        print("FSDS7|" + line)
    return out
