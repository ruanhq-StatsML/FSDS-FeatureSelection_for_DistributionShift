"""Extracted input transforms from Federated_Aggregation_20261227/DGP_list.py"""
import numpy as np
def plant(regime, X0, Y0, X1, Y1, support, snr, rng):
    """TabReD shift functions. Preserve the original plant argument and return order."""
    X0, Y0, X1, Y1 = [np.array(v, float, copy=True) for v in (X0, Y0, X1, Y1)]
    s = np.asarray(support, int)
    sd = np.where(X0.std(0) > 1e-8, X0.std(0), 1.)
    mu = X0.mean(0)
    if regime == 'cs_linear':
        X1[:, s] += snr * sd[s]
    elif regime == 'cd_linear':
        beta = np.zeros(X1.shape[1])
        beta[s] = snr * rng.choice([-1., 1.], size=len(s))
        Y1 += ((X1 - mu) / sd) @ beta
    elif regime in ('cs_nonlinear', 'cd_nonlinear'):
        z = X1[:, s]
        if regime == 'cs_nonlinear':
            z = (z - mu[s]) / sd[s]
        else:
            z = (z - z.mean(0)) / (z.std(0) + 1e-8)
        a, b, c = [rng.uniform(lo, hi, len(s)) for lo, hi in ((.5, 1.), (.25, .5), (.2, .35))]
        f = a * np.sin(z) + b * z**2 + c * z * np.roll(z, -1, axis=1)
        if regime == 'cs_nonlinear':
            X1[:, s] = mu[s] + snr * sd[s] * f
        else:
            delta = f.sum(1)
            Y1 += snr * (Y0.std() + 1e-8) * delta / (delta.std() + 1e-8)
    else:
        raise ValueError(regime)
    return X0, Y0, X1, Y1

def _ci_site(seed, site, mode, n):
    rng = np.random.default_rng([seed, site])
    data = []
    for w in (0, 1):
        x = rng.normal(size=(n, 8))
        if w and mode in ('correlation', 'mixed'):
            x[:, 1] = (.6 if site < 3 else -.6) * x[:, 0] + .8 * x[:, 1]
            if site == 0:
                x[:, 3] = .6 * x[:, 2] + .8 * x[:, 3]
        y = x[:, 0] + .5 * x[:, 5] + rng.normal(size=n)
        if w and mode in ('concept', 'mixed'):
            y += .6 * x[:, 4]
        data.append((x, y))
    return data[0][0], data[1][0], data[0][1], data[1][1]
