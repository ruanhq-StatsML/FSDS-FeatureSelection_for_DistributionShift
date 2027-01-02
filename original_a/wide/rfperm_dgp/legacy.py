#List of the synthetic data generating processes for injecting into the datasets,
#Including simulations for covariate shift and concept drift
import itertools
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.linalg import toeplitz

#By default the shifted features is the first 4 of the 20 features in total.
P = 20
N_PER_DOMAIN = 1000
SHIFTED_FEATURES = np.arange(4, dtype=int)


def banded_toeplitz_corr(rho, p=20, bandwidth=6):
    """AR(1)-style banded correlation: corr[i,j] = rho^|i-j| within bandwidth."""
    from scipy.linalg import toeplitz
    corr = toeplitz(rho ** np.arange(p))
    return np.triu(np.tril(corr, bandwidth), -bandwidth)

"""
Concept drift: same covariate distribution, but CATE changes after n/2.
rho controls feature correlation (nuisance difficulty); delta_beta(Concept Drift Degree) scales
the post-shift treatment effect on the first four features, build on top of the 
multivariate normal data-generating processes.
"""
def generate_concept_drift_dgp(n=2000, p=20, delta_beta=0.0, rho=0.0, seed=None):
    rng = np.random.default_rng(seed)
    corr = banded_toeplitz_corr(float(rho), p=p)
    X0 = rng.multivariate_normal(mean=np.zeros(p), cov=corr, size=n)
    beta0 = np.ones(p)
    Y = X0 @ beta0 + rng.normal(0, 1, n)
    beta = np.zeros(p)
    beta[:4] = np.arange(4) * float(delta_beta)
    Y[n // 2 :] = Y[n // 2 :] + (X0[n // 2 :, :] @ beta)
    W = np.concatenate([np.zeros(n // 2), np.ones(n - n // 2)])
    return X0, Y, W


def generate_covariate_shift_dgp(n=2000, p=20, gamma=0.0, rho=0.0, seed=None):
    """
    Covariate shift: outcome mechanism fixed, but P(X) differs pre/post.
    The first half gets an additive shift in X[:, :4]; gamma controls both
    outcome strength and shift magnitude on those four features(Covariate Shift Degree)
    """
    rng = np.random.default_rng(seed)
    corr = banded_toeplitz_corr(float(rho), p=p)
    X0 = rng.multivariate_normal(mean=np.zeros(p), cov=corr, size=n)
    beta0 = np.zeros(p)
    beta0[:4] = float(gamma)
    shift_score = X0[: n // 2, :4] @ beta0[:4]
    X0[: n // 2, :4] = X0[: n // 2, :4] + np.tile(
        shift_score.reshape(-1, 1), (1, 4)
    )
    Y = X0 @ beta0 + rng.normal(0, 1, n)
    W = np.concatenate([np.zeros(n // 2), np.ones(n - n // 2)])
    return X0, Y, W



class NonlinearTerm(NamedTuple):
    feature: int
    partner: int
    sine: float
    quadratic: float
    product: float


def draw_nonlinear_terms(rng, active=None):
    """Draw partner indices and coefficients once per simulated response rule."""
    active = np.asarray(SHIFTED_FEATURES if active is None else active, dtype=int)
    terms = []
    for j in active:
        others = active[active != j]
        k = int(rng.choice(others)) if others.size else int(j)
        terms.append(NonlinearTerm(int(j), k, rng.uniform(0.5, 1.0),
                                   rng.uniform(0.25, 0.5), rng.uniform(0.2, 0.35)))
    return tuple(terms)


def _curve(z, terms):
    """Evaluate a fixed rule on pre-standardized features, row by row."""
    out = np.zeros(len(z), dtype=float)
    for j, k, a, b, c in terms:
        x = z[:, j]
        out += a * np.sin(x) + b * x**2 + c * x * z[:, k]
    return out


def nonlinear_delta(X, rng, scale=1.0, *, terms=None):
    """Use the known marginal mean and SD of _draw_X. Pass shared terms for paired use."""
    if terms is None:
        terms = draw_nonlinear_terms(rng)
    z = np.asarray(X, dtype=float) / np.sqrt(1.0 + 1e-6)
    return float(scale) * _curve(z, terms)


def _ar1_cov(p, rho):
    idx = np.arange(p)
    cov = float(rho) ** np.abs(idx[:, None] - idx[None, :])
    return cov + 1e-6 * np.eye(p)

def _draw_X(n, p, rho, rng):
    return rng.multivariate_normal(np.zeros(p), _ar1_cov(p, rho), size=n)


def _standardize(col):
    col = np.asarray(col, dtype=float).ravel()
    return (col - col.mean()) / (col.std() + 1e-8)

def _stack_domains(X0, X1, Y0, Y1):
    X = np.vstack([X0, X1])
    Y = np.concatenate([Y0, Y1])
    W = np.concatenate(
        [np.zeros(len(X0), dtype=int), np.ones(len(X1), dtype=int)]
    )
    return X, Y, W

def _base_beta(rng, p):
    beta = np.zeros(p, dtype=float)
    beta[SHIFTED_FEATURES] = rng.uniform(0.5, 1.5, size=len(SHIFTED_FEATURES))
    return beta


def generate_nonlinear_concept_drift_dgp(
    delta_beta,
    rho,
    seed=0,
    p=P,
    n_per_domain=N_PER_DOMAIN,
):
    """Change only the multiplier of a fixed nonlinear component in domain 1.

    Conditional on the shared coefficients, delta_beta=0 gives IID observations
    from a single joint distribution. Keeping seed fixed pairs all doses.
    """
    rng = np.random.default_rng(seed)
    beta = _base_beta(rng, p)
    X0 = _draw_X(n_per_domain, p, rho, rng)
    X1 = _draw_X(n_per_domain, p, rho, rng)
    terms = draw_nonlinear_terms(rng)
    Y0 = X0 @ beta + nonlinear_delta(X0, rng, scale=0.5, terms=terms)
    Y1 = X1 @ beta + nonlinear_delta(X1, rng, scale=0.5 + float(delta_beta), terms=terms)
    Y0 += rng.normal(0, 0.1, n_per_domain)
    Y1 += rng.normal(0, 0.1, n_per_domain)
    return _stack_domains(X0, X1, Y0, Y1)


def generate_nonlinear_covariate_shift_dgp(
    gamma,
    rho,
    seed=0,
    p=P,
    n_per_domain=N_PER_DOMAIN,
):
    """
    Nonlinear Covariate shift: outcome mechanism fixed, but P(X) differs pre/post.
    The first half gets an quadratic & sin shift in X[:, :4]; gamma controls both
    outcome strength and shift magnitude on those four features(Covariate Shift Degree)
    """
    rng = np.random.default_rng(seed)
    beta = _base_beta(rng, p)
    X0 = _draw_X(n_per_domain, p, rho, rng)
    X1 = _draw_X(n_per_domain, p, rho, rng).copy()
    for j in SHIFTED_FEATURES:
        z = _standardize(X1[:, j])
        X1[:, j] += float(gamma) * (
            rng.uniform(0.5, 1.0) * np.sin(z)
            + rng.uniform(0.25, 0.5) * (z ** 2)
        )
        if rng.uniform() > 0.5:
            X1[:, j] += float(gamma) * 0.25 * (z ** 2)
    Y0 = X0 @ beta + rng.normal(0, 0.1, n_per_domain)
    Y1 = X1 @ beta + rng.normal(0, 0.1, n_per_domain)
    return _stack_domains(X0, X1, Y0, Y1)




def synthetic_injection_nonlinear_interaction(
    df1_X, df1_Y, df2_X, df2_Y, n_prop=0.35, seed=2026, *,
    mode="pure", strength=1.0, reference_stats=None,
):
    """Inject a nonlinear contrast without mutating caller-owned arrays.

    Pure (default) changes only the target response. Mixed also transforms a
    subset of the selected input columns. Both modes share a response contrast
    evaluated on the original inputs, without an added noise term. The returned
    indices identify the features entering the contrast, not the transformed
    subset. A zero strength or zero proportion gives an exact no-op.

    Pass (mean, sd) vectors as reference_stats to reuse training statistics.
    Otherwise these are computed once from df1_X, never from the target batch.
    """
    if mode not in ("pure", "mixed"):
        raise ValueError("mode must be 'pure' or 'mixed'")
    if not 0 <= n_prop <= 1 or not np.isfinite(strength):
        raise ValueError("n_prop must be in [0, 1] and strength must be finite")
    x0 = np.asarray(df1_X, dtype=float)
    x1 = np.asarray(df2_X, dtype=float).copy()
    y0 = np.asarray(df1_Y, dtype=float).reshape(-1)
    y1 = np.asarray(df2_Y, dtype=float).reshape(-1).copy()
    if x0.ndim != 2 or x1.ndim != 2 or not x0.shape[1] or x0.shape[1] != x1.shape[1]:
        raise ValueError("inputs must be matrices with the same positive column count")
    if len(x0) == 0 or len(x0) != len(y0) or len(x1) != len(y1):
        raise ValueError("reference must be nonempty and each response must match its rows")
    p = x1.shape[1]
    if strength == 0 or n_prop == 0:
        return np.column_stack((x0, y0)), np.column_stack((x1, y1)), np.empty(0, dtype=int)

    if reference_stats is None:
        center, sd = x0.mean(axis=0), x0.std(axis=0)
    else:
        center, sd = (np.asarray(v, dtype=float) for v in reference_stats)
    if (center.shape != (p,) or sd.shape != (p,) or not np.all(np.isfinite(center))
            or not np.all(np.isfinite(sd)) or np.any(sd < 0)):
        raise ValueError("reference_stats must be finite length-p means and nonnegative SDs")
    z = (x1 - center) / np.where(sd > 0, sd, 1.0)
    rng = np.random.default_rng(seed)
    n_shift = max(1, int(np.round(p * n_prop)))
    active = rng.choice(p, size=n_shift, replace=False)
    terms = draw_nonlinear_terms(rng, active)
    y1 += float(strength) * _curve(z, terms)
    if mode == "mixed":
        selected = active[rng.random(n_shift) > 0.5]
        # Ensure a mixed scenario attempts at least one covariate change.
        if not selected.size:
            selected = active[:1]
        x1[:, selected] += 0.25 * float(strength) * z[:, selected] ** 2
    return np.column_stack((x0, y0)), np.column_stack((x1, y1)), active


def synthetic_injection_linear(df1_X, df1_Y, df2_X, df2_Y, n_prop=0.3, seed=0):
    '''
    Linear Interaction Injection:
    '''
    rng = np.random.default_rng(seed)
    n2, p = df2_X.shape
    n_shift = max(1, int(np.round(p * n_prop)))
    feature_ind = rng.choice(p, size=n_shift, replace=False)
    beta_shift = np.zeros(p)
    beta_shift[feature_ind] = np.linspace(0, 1, len(feature_ind))
    df2_Y = df2_Y + df2_X @ beta_shift + rng.normal(0, 0.05, n2)
    df1 = np.hstack([df1_X, np.asarray(df1_Y, dtype=float).reshape(-1, 1)])
    df2 = np.hstack([df2_X, np.asarray(df2_Y, dtype=float).reshape(-1, 1)])
    return df1, df2, feature_ind


def synthetic_injection_nonlinear(
    df1_X, df1_Y, df2_X, df2_Y, n_prop=0.3, seed=0, strength=1.0
):
    """Concept drift via sin and quadratic terms on ~n_prop of features (domain 2)."""
    rng = np.random.default_rng(seed)
    n2, p = df2_X.shape
    n_shift = max(1, int(np.round(p * n_prop)))
    feature_ind = np.sort(rng.choice(p, size=n_shift, replace=False))

    delta = np.zeros(n2, dtype=float)
    for j in feature_ind:
        x = df2_X[:, j]
        x_std = (x - x.mean()) / (x.std() + 1e-8)
        c_sin = rng.uniform(0.3, strength)
        c_quad = rng.uniform(0.3, strength)
        delta += c_sin * np.sin(x_std) + c_quad * (x_std ** 2)

    df2_Y = df2_Y + delta + rng.normal(0, 0.05, n2)
    df1 = np.hstack([df1_X, np.asarray(df1_Y, dtype=float).reshape(-1, 1)])
    df2 = np.hstack([df2_X, np.asarray(df2_Y, dtype=float).reshape(-1, 1)])
    return df1, df2, feature_ind


def synthetic_injection_interaction(
    df1_X, df1_Y, df2_X, df2_Y, n_prop=0.3, seed=0, strength=1.0
):
    """Concept drift via pairwise interactions on ~n_prop of features (domain 2 only)."""
    rng = np.random.default_rng(seed)
    n2, p = df2_X.shape
    n_shift = max(2, int(np.round(p * n_prop)))
    feature_ind = np.sort(rng.choice(p, size=n_shift, replace=False))

    pairs = list(itertools.combinations(feature_ind, 2))
    if not pairs:
        pairs = [(int(feature_ind[0]), int(feature_ind[0]))]

    delta = np.zeros(n2, dtype=float)
    coefs = rng.uniform(0.3, strength, size=len(pairs))
    for (j, k), c in zip(pairs, coefs):
        delta += c * df2_X[:, j] * df2_X[:, k]

    df2_Y = df2_Y + delta + rng.normal(0, 0.05, n2)
    df1 = np.hstack([df1_X, np.asarray(df1_Y, dtype=float).reshape(-1, 1)])
    df2 = np.hstack([df2_X, np.asarray(df2_Y, dtype=float).reshape(-1, 1)])
    return df1, df2, feature_ind
