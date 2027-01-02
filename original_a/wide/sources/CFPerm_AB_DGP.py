"""CFPerm A/B. Run this file to inspect the 45 settings. NumPy only."""
import numpy as np

n, p = 500, 20
n_perm = 99
delta_grid = (0.25, 0.5, 1, 2)
v_grid = (1.25, 1.5, 2, 3)
cases = ("N0", "A1", "A2", "A3", "A4", "A5", "B1", "B2", "B3", "B4", "B5", "B6")
pilot = (("N0", None), ("A1", 1), ("A3", 1), ("A4", 1), ("B1", 1), ("B4", 2))
beta0 = np.r_[np.ones(5) / np.sqrt(5), np.zeros(p - 5)]


def parameters(case, delta=1, v=2):
    """Batch 1. X1 and X6 have Python indices 0 and 5."""
    a = 0.0
    beta = beta0.copy()
    mu = np.zeros(p)
    Sigma = np.eye(p)

    if case == "N0":
        pass
    elif case == "A1":
        a = delta
    elif case == "A2":
        beta *= 1 + delta
    elif case == "A3":
        beta[0] += delta
    elif case == "A4":
        beta += delta / np.sqrt(p)
    elif case == "A5":
        beta[5] += delta
    elif case == "B1":
        mu[0] = delta
    elif case == "B2":
        mu[5] = delta
    elif case == "B3":
        mu[:] = delta / np.sqrt(p)
    elif case == "B4":
        Sigma[0, 0] = v
    elif case == "B5":
        Sigma[5, 5] = v
    elif case == "B6":
        Sigma *= v
    else:
        raise ValueError(case)

    return a, beta, mu, Sigma


def dgp(case, delta=1, v=2, seed=42):
    """X ~ N(mu, Sigma), Y = a + X @ beta + N(0, 1). Pass seed_data to replay."""
    a, beta, mu, Sigma = parameters(case, delta, v)
    rng = np.random.default_rng(seed)

    # Diagonal Sigma. This preserves the exact draw order of the pilot.
    X = rng.normal(size=(2 * n, p))
    X[n:] = mu + X[n:] * np.sqrt(Sigma.diagonal())
    eps = rng.normal(size=2 * n)

    Y = X @ beta0 + eps
    Y[n:] = a + X[n:] @ beta + eps[n:]
    T = np.repeat([0, 1], n)
    return X, Y, T


def tau(X, case, delta=1, v=2):
    a, beta, _, _ = parameters(case, delta, v)
    return a + X @ (beta - beta0)


def grid():
    yield "N0", {}
    for case in cases[1:]:
        if case in ("B4", "B5", "B6"):
            for v in v_grid:
                yield case, {"v": v}
        else:
            for delta in delta_grid:
                yield case, {"delta": delta}


if __name__ == "__main__":
    print(" id case    value  pilot   E[Y1]    SNR1  E[tau^2]")
    for i, (case, kw) in enumerate(grid()):
        a, beta, mu, Sigma = parameters(case, **kw)
        key, value = next(iter(kw.items()), ("", None))
        label = f"{key}={value}" if key else "-"
        flag = "*" if (case, value) in pilot else ""
        EY1 = a + mu @ beta
        snr = beta @ Sigma @ beta
        tau2 = a**2 + np.sum((beta - beta0)**2)
        print(f"{i:3}  {case} {label:>10} {flag:>5} {EY1:7.3f} {snr:7.3f} {tau2:9.4f}")
