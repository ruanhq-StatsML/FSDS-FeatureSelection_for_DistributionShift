"""Semi-synthetic task on given covariates (real PBMC3k cells or TabDDPM samples): a stable sparse non-linear outcome
Y = f(X) + t5 noise in both batches (reused from the quant generator with shift_ratio -> 0), and the repository's own
complex concept-drift injector `synthetic_DGP.synthetic_injection_nonlinear_interaction` (sin + quadratic + pairwise
interaction on n_prop of the features, plus x^2 covariate distortion on about half of them) applied to batch 2.
The injected drift is rescaled so that Var(drift part of Y) = shift_ratio * snr, the same calibration as the other DGPs.
"""

import numpy as np

import benchmark_ultrahigh_dim as bu
from synthetic_DGP import synthetic_injection_nonlinear_interaction


def make_semisyn_pair(X1, X2, seed, n_prop=0.0025, snr=1.0, shift_ratio=1.0, frac_signal=0.005, alpha_pool=None):
    X1s, Y1, X2s, Y2, _, alpha = bu.make_quant_concept_pair(
        len(X1),
        X1.shape[1],
        0.5,
        seed,
        frac_signal=frac_signal,
        snr=snr,
        shift_ratio=1e-12,
        return_alpha=True,
        X_given=(X1, X2),
        alpha_pool=alpha_pool,
    )
    _, df2, D = synthetic_injection_nonlinear_interaction(X1s, Y1, X2s, np.zeros(len(X2s)), n_prop=n_prop, seed=seed)
    delta = df2[:, -1]
    delta = (delta - delta.mean()) * np.sqrt(shift_ratio * snr / (delta.var() + 1e-12))
    return X1s, Y1, df2[:, :-1], Y2 + delta, np.sort(D), alpha
