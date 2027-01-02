"""CFPerm A/B. R independent datasets, B shuffled labels + observed b=0."""
import numpy as np
import pandas as pd

R, B, n_perm_cate = 500, 999, 50
delta_grid = (0.25, 0.5, 1, 2)
v_grid = (1.25, 1.5, 2, 3)


def baseline(p):
    return (np.arange(p) < 5) / np.sqrt(5)


def DGP(n0=500, n1=500, p=20, mean_shift=0, shift_feature_indice=0,
        mu0=None, Sigma=None, seed=2026, *, beta0=None, beta1=None, x_shift=0, v=1, epsilon=1):
    """mean_shift shifts Y. x_shift and v change X at zero-based indices."""
    rng = np.random.default_rng(seed)
    mu0 = np.zeros(p) if mu0 is None else np.asarray(mu0, float)
    Sigma = np.diag(np.ones(p)) if Sigma is None else np.asarray(Sigma, float)
    beta0 = baseline(p) if beta0 is None else np.asarray(beta0, float)
    beta1 = beta0 if beta1 is None else np.asarray(beta1, float)
    j = np.atleast_1d(shift_feature_indice)
    mu1, Sigma1 = mu0.copy(), Sigma.copy()
    mu1[j] += x_shift
    Sigma1[j, j] *= v

    X0 = rng.multivariate_normal(mu0, Sigma, size=n0, method="cholesky")
    X1 = rng.multivariate_normal(mu1, Sigma1, size=n1, method="cholesky")
    Y0 = X0 @ beta0 + epsilon * rng.normal(size=n0)
    Y1 = mean_shift + X1 @ beta1 + epsilon * rng.normal(size=n1)
    df = pd.DataFrame(np.vstack([X0, X1]), columns=[f"X_{j+1}" for j in range(p)])
    return df.assign(Y=np.r_[Y0, Y1], T=np.repeat([0, 1], [n0, n1]))


def configs(p=20):
    beta = baseline(p)
    e1, e6 = np.eye(p)[[0, 5]]
    return {
        "N0": lambda d: {},
        "A1": lambda d: dict(mean_shift=d),
        "A2": lambda d: dict(beta1=(1 + d) * beta),
        "A3": lambda d: dict(beta1=beta + d * e1),
        "A4": lambda d: dict(beta1=beta + d / np.sqrt(p)),
        "A5": lambda d: dict(beta1=beta + d * e6),
        "B1": lambda d: dict(x_shift=d, shift_feature_indice=0),
        "B2": lambda d: dict(x_shift=d, shift_feature_indice=5),
        "B3": lambda d: dict(x_shift=d / np.sqrt(p), shift_feature_indice=np.arange(p)),
        "B4": lambda v: dict(v=v, shift_feature_indice=0),
        "B5": lambda v: dict(v=v, shift_feature_indice=5),
        "B6": lambda v: dict(v=v, shift_feature_indice=np.arange(p)),
    }


DGPs = configs()
strengths = {k: v_grid if k in ("B4", "B5", "B6") else delta_grid for k in DGPs}
strengths["N0"] = (None,)
grid = [(name, d) for name in DGPs for d in strengths[name]]


STAGES = {"pilot": (20, 99, [0,3,11,15,23,35]), "main": (500,999,list(range(45)))}


def seeds(grid_id, rep, stage="main", master=20261221):
    tag = {"pilot": 1, "main": 2}[stage]
    streams = np.random.SeedSequence([master, tag, grid_id, rep]).spawn(6)
    names = ("data", "star", "split", "labels", "fit", "inner")
    # Float64 readers retain all 52 bits. sklearn requires a uint32 fit seed.
    return {k: int(s.generate_state(1, dtype=np.uint64)[0]) % (2**32 if k=="fit" else 2**52)
            for k,s in zip(names,streams)}


def q_parts(tau):
    """Descriptive moments across reference observations within a labeling."""
    theta = np.mean(tau)
    return np.mean(tau**2), theta, np.mean((tau-theta)**2)


def replacements(X, train, test, s, fit):
    rng = np.random.default_rng(s["inner"])
    Z = np.empty((len(test), X.shape[1], n_perm_cate), np.float32)
    for j in range(X.shape[1]):
        W = np.delete(X, j, axis=1)
        mu = fit(W[train], X[train, j], s["fit"] + 100 + j).predict(W[test])
        residual = X[test, j] - mu
        for k in range(n_perm_cate):
            Z[:, j, k] = mu + rng.permutation(residual)
    return np.sort(Z, axis=2)


def vimp(model, X, psi, Z):
    base = np.mean((psi - model.predict(X)) ** 2)
    W = np.repeat(X, Z.shape[2], axis=0)
    V = np.empty(X.shape[1])
    for j in range(X.shape[1]):
        W[:, j] = Z[:, j, :].ravel()
        V[j] = np.mean((psi[:, None] - model.predict(W).reshape(len(X), -1)) ** 2) - base
        W[:, j] = np.repeat(X[:, j], Z.shape[2])
    return V


