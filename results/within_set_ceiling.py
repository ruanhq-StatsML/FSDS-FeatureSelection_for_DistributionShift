"""AUC of the best simple drift scorer (|slope-difference z|, linear and quadratic) inside an oracle candidate set
(all of D + random fill to K=500) and on all p: how much within-set ranking signal exists at n=750 per batch."""
import sys, numpy as np
sys.path.insert(0, "../python")
import benchmark_ultrahigh_dim as bu
from detect_weak_shift import Stats
from sklearn.metrics import roc_auc_score
n, p, K = 750, 15000, 500
lines = []
for sr in (1.0, 0.25, 0.0625):
    w, f = [], []
    for seed in range(6):
        X1, Y1, X2, Y2, D, A = bu.make_quant_concept_pair(n, p, 0.5, seed, frac_signal=0.005, snr=1.0, shift_ratio=sr, frac_drift=0.5, return_alpha=True)
        S = Stats(np.vstack([X1, X2]), np.r_[Y1, Y2], n)
        z = S.z(np.r_[np.ones(n), np.zeros(n)].astype(np.float32))
        sc = np.maximum(np.abs(z[:p]), np.abs(z[p:]))
        rng = np.random.default_rng(seed)
        cand = np.union1d(D, rng.choice(np.setdiff1d(np.arange(p), D), K - len(D), replace=False))
        y = np.isin(cand, D).astype(int)
        w.append(roc_auc_score(y, sc[cand])); f.append(roc_auc_score(np.isin(np.arange(p), D).astype(int), sc))
    lines.append(f"shift x{sr}: within-oracle-set AUC of max(|z_lin|,|z_quad|) = {np.mean(w):.3f} (s.e. {np.std(w, ddof=1)/np.sqrt(len(w)):.3f}); all-p AUC = {np.mean(f):.3f}")
print("\n".join(lines)); open("within_set_ceiling.txt", "w").write("\n".join(lines) + "\n")
