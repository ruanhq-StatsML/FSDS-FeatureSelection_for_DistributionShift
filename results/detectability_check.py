"""Empirical detectability of the drift features: per-feature z-score of the change in the marginal slope between the two
batches (the simplest linear drift statistic) for D, for the stable alphas and for the p-|alpha| null features, vs the
Bonferroni threshold at p and at K=500, and the sample size the sparse-detection boundary would require."""
import sys, numpy as np
sys.path.insert(0, "../python")
import benchmark_ultrahigh_dim as bu
from scipy.stats import norm

n, p, K = 750, 15000, 500
out = []
for sr in (1.0, 0.25, 0.0625):
    zD, zS, zN, thr, d2 = [], [], [], [], []
    for seed in range(4):
        X1, Y1, X2, Y2, D, A = bu.make_quant_concept_pair(n, p, 0.5, seed, frac_signal=0.005, snr=1.0, shift_ratio=sr, frac_drift=0.5, return_alpha=True)
        def slope(X, y):
            Xc, yc = X - X.mean(0), y - y.mean()
            b = Xc.T @ yc / (Xc**2).sum(0)
            r = yc[:, None] - Xc * b
            se = np.sqrt((r**2).mean(0) / (Xc**2).sum(0))
            return b, se
        b1, s1 = slope(X1, Y1); b2, s2 = slope(X2, Y2)
        z = (b2 - b1) / np.sqrt(s1**2 + s2**2)
        null = np.setdiff1d(np.arange(p), A)
        zD += list(np.abs(z[D])); zS += list(np.abs(z[np.setdiff1d(A, D)])); zN += list(np.abs(z[null]))
        d2.append(np.mean((b2[D] - b1[D]) ** 2))
    zD, zS, zN = map(np.array, (zD, zS, zN))
    t_p, t_K = norm.isf(0.05 / (2 * p)), norm.isf(0.05 / (2 * K))
    out.append(f"shift x{sr}: median|z| drift={np.median(zD):.2f}  stable alphas={np.median(zS):.2f}  null={np.median(zN):.2f}  "
               f"share drift with |z|>Bonf(p)={np.mean(zD > t_p):.2f} (thr {t_p:.2f}), >Bonf(K=500)={np.mean(zD > t_K):.2f} (thr {t_K:.2f}); "
               f"null max|z|={zN.max():.2f}; drift |z|>null 99.9% quantile: {np.mean(zD > np.quantile(zN, 0.999)):.2f}")
print("\n".join(out))
open("detectability_check.txt", "w").write("\n".join(out) + "\n")
