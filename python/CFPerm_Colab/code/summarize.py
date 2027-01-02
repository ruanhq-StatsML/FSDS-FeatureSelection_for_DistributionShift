"""Design moments at unit noise and Wilson intervals for rejection rates."""

import numpy as np
from CFPerm_AB import DGPs, baseline, grid


def design(i):
    name, d = grid[i]
    kw = DGPs[name](d)
    beta0 = baseline(20)
    beta1 = kw.get("beta1", beta0)
    j = kw.get("shift_feature_indice", 0)
    mu, var = np.zeros(20), np.ones(20)
    mu[j], var[j] = kw.get("x_shift", 0), kw.get("v", 1)
    a = kw.get("mean_shift", 0)
    return dict(
        grid_id=i,
        setting=name,
        strength=d,
        parameter="v" if "v" in kw else "delta" if i else "none",
        shift={"N": "Null", "A": "ConceptDrift", "B": "CovariateShift"}[name[0]],
        metric="power" if i else "type_I",
        n0=500,
        n1=500,
        p=20,
        SNR0=1,
        SNR1=round(float(np.sum(var * beta1**2)), 12),
        E_Y1=a + mu @ beta1,
        E_tau=a,
        E_tau2=round(float(a * a + np.sum((beta1 - beta0) ** 2)), 12),
    )


def wilson(k, n):
    z = 1.959963984540054
    r, d = k / n, 1 + z * z / n
    mid = (r + z * z / (2 * n)) / d
    half = z * np.sqrt(r * (1 - r) / n + z * z / (4 * n * n)) / d
    return dict(
        k=k,
        rate=r,
        mcse=np.sqrt(r * (1 - r) / n),
        lo=0 if k == 0 else mid - half,
        hi=1 if k == n else mid + half,
    )
