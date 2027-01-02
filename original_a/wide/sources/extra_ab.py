"""Noise-free paired arms adapted from CFPerm_AB_DataFrame.py and FSDS_TimeSeries_Replay/simulation.py.

make returns (X, mu, {arm: (replacement_X_or_None, replacement_mu)}).
Only the final h responses/features are returned for each alternative. The caller
adds shared unit-variance observation noise. Reference sizes and AR error process
are chosen by the streaming runner, not by the original two-batch experiments.
For TS, each complete 1200-row path starts with its own stationary feature history.
Call with n=1200,h=200 for a change at 1001. When h=n every path changes at row 1.
"""
import numpy as np
from scipy.signal import lfilter

groups = ['ab', 'ts', 'ts_lag', 'corr', 'direction']


def _ab_mean(x):
    return x[:, :5].sum(1) / np.sqrt(5)


def _ab(rng, n, h):
    x = rng.normal(size=(n, 20))
    y = _ab_mean(x)
    arms = {}
    if h:
        u, f = x[-h:], y[-h:]
        for d in (.25, .5, 1, 2):
            for i, shift in enumerate((1., f, u[:, 0], u.sum(1) / np.sqrt(20), u[:, 5]), 1):
                arms[f'A{i}_d{d:g}'] = (None, f + d * shift)
        for i, col in enumerate((0, 5, slice(None)), 1):
            for d in (.25, .5, 1, 2):
                z = u.copy()
                z[:, col] += d if i < 3 else d / np.sqrt(20)
                arms[f'B{i}_d{d:g}'] = (z, _ab_mean(z))
            for v in (1.25, 1.5, 2, 3):
                z = u.copy()
                z[:, col] *= np.sqrt(v)
                arms[f'B{i+3}_v{v:g}'] = (z, _ab_mean(z))
    return x, y, arms


def _ts_mean(x):
    return .6 * x[:, 3] - .5 * x[:, 8] + .5 * np.sin(x[:, 10])


def _ts(rng, n, h, lag):
    # Exact stationary initial draw replaces the original AR burn-in. Columns
    # are X1@1,X1@6,X1@24,...,X6@24. Never borrow lags from another path.
    t = 1200 if n % 1200 == 0 else n
    z = rng.normal(size=(n // t, t + 24, 6))
    z[:, 1:] *= np.sqrt(1 - .7**2)
    z = lfilter([1.], [1., -.7], z, axis=1)
    lags = (1, 6, 24)
    x = np.stack([z[:, 24-j:24-j+t] for j in lags], axis=-1).reshape(n, 18)
    y = _ts_mean(x)
    if lag:
        y += x[:, 0]
    if not h:
        return x, y, {}
    u, f = x[-h:], y[-h:]
    if lag:
        return x, y, {'lag_switch': (None, f + u[:, 1] - u[:, 0])}
    # A level change at time s affects the input X2@s only after each lag.
    # Reset event time at each new path even when h spans multiple paths.
    age = np.minimum(np.arange(h), np.arange(n-h, n) % t)
    v = u.copy()
    v[:, 3:6] += .8 * (age[:, None] >= lags)
    q = u[:, 1]**2 - 1
    g = _ts_mean(v)
    return x, y, {'X_mean': (v, g), 'nonlinear': (None, f + .8*q),
                  'mixed': (v, g + .8*q), 'weak': (None, f + .2*q)}


def make(group, seed, n, h):
    """Return n baseline rows and paired counterfactuals on a suffix of length h."""
    if group not in groups or not 0 <= h <= n or n <= 0:
        raise ValueError((group, n, h))
    rng = np.random.default_rng(seed)
    if group == 'direction':
        return _direction(rng, n, h)
    if group == 'corr':
        return _corr(rng, n, h)
    if group == 'ab':
        return _ab(rng, n, h)
    return _ts(rng, n, h, group == 'ts_lag')


def _corr(rng, n, h):
    """RFPerm_vs_CFPerm README. Use exchangeable positive block correlations."""
    x = rng.normal(size=(n, 20))
    y = x[:, :4].sum(1)
    arms = {}
    if h:
        for r in (.3, .6):
            for key in ('active', 'nuisance', 'balanced'):
                S = np.eye(20)
                if key == 'balanced':
                    S[0, 1] = S[1, 0] = r
                    S[2, 3] = S[3, 2] = -r
                else:
                    j = slice(4) if key == 'active' else slice(4, 20)
                    S[j, j] = r
                    np.fill_diagonal(S, 1.)
                z = x[-h:] @ np.linalg.cholesky(S).T
                arms[f'{key}_r{r:g}'] = (z, z[:, :4].sum(1))
    return x, y, arms


def _direction(rng, n, h, p=20, settings=None):
    """RFPerm_vs_CFPerm and RFPerm_Dense_Replay. Divide original means and SD3
    noise by 3 for the common unit-SD runner. d is reported on the original scale.
    Temporal default uses nine p=20 representative arms at the archived strengths.
    """
    S = .3 ** np.abs(np.subtract.outer(np.arange(8), np.arange(8)))
    x = rng.normal(size=(n, p))
    x[:, :8] = x[:, :8] @ np.linalg.cholesky(S).T
    y = x[:, :8].sum(1) / 3
    if h == 0:
        return x, y, {}
    if settings is None:
        settings = [(mu, v, 0, 'no_cd') for mu, v in ((.2, 1), (0, 2), (.2, 2))]
        settings += [(mu, v, 2, key) for mu, v in ((0, 1), (.2, 2))
                     for key in ('sparse_2', 'sparse_3', 'dense_half')]
    arms, cache = {}, {(0, 1): x[-h:]}
    order = np.r_[6, 7, np.arange(6), np.arange(8, p)]
    for mu, v, d, key in settings:
        if (mu, v) not in cache:
            z = x[-h:].copy()
            z[:, :8] = z[:, :8] * np.sqrt(v) + mu
            cache[mu, v] = z
        z = cache[mu, v]
        f = z[:, :8].sum(1)
        if d:
            k = dict(sparse_2=2, sparse_3=3, dense_half=p//2)[key]
            a = np.zeros(p)
            a[order[:k]] = (-1.) ** np.arange(k)
            scale = np.sqrt(a[:8] @ S @ a[:8] + max(0, k-8))
            f += d * (z @ a) / scale
        arms[f'{key}_mu{mu:g}_v{v:g}_d{d:g}'] = (None if (mu, v) == (0, 1) else z, f/3)
    return x, y, arms


def make_full(seed, n, h, p, settings_csv):
    """Optional full archived grid per p supplied as Settings_528.csv.
    Call in small chunks for large p. Null always comes from x,y.
    """
    import csv
    with open(settings_csv, newline='') as stream:
        settings = [(float(r['mu']), float(r['variance']), float(r['d']), r['pattern'])
                    for r in csv.DictReader(stream) if int(r['p']) == p and r['panel'] != 'IID']
    if p not in (20, 100, 500) or len(settings) != (253 if p == 20 else 136):
        raise ValueError('Unexpected Settings_528 grid')
    return _direction(np.random.default_rng(seed), n, h, p, settings)
