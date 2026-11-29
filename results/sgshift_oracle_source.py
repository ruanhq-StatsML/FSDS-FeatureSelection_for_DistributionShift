"""SGShift (L1 on the residual of the source model) with different source models, messy features, p=15000, n=750.
 rf_learned : source = RF fitted on batch 1 (what the benchmark uses)
 oracle_lin : source = the true stable mean function, lasso dictionary = X                    (best case, mis-specified shape)
 oracle_quad: source = the true stable mean function, lasso dictionary = [X, X^2 - 1]        (best case, richer dictionary)
Score of feature j = |coef| on the path point chosen by BIC (max over the linear and quadratic coefficient for oracle_quad)."""
import sys, numpy as np
sys.path.insert(0, "../python")
import benchmark_ultrahigh_dim as bu, hard_setting_benchmark as hs
from sklearn.metrics import roc_auc_score
n, p = 750, 15000
lam = np.sort(np.logspace(-2.5, 0.3, 8))[::-1]
def score(Xd, r, q):
    c, b = bu._bic_path_select(Xd, r, lam)
    a = np.abs(c[:, b]) + 1e-6 * np.abs(c).max(axis=1)
    return np.maximum(a[:p], a[p:]) if q else a, int((np.abs(c[:, b]) > 1e-4).sum())
def metr(sc, D, decoy):
    y = np.isin(np.arange(p), D).astype(int)
    top = np.argsort(-sc)[: len(D)]
    return roc_auc_score(y, sc), np.isin(top, D).mean(), np.isin(top, decoy).mean()
lines = []
for sr in (1.0, 0.25):
    R = {}
    for seed in range(4):
        X1, Y1, X2, Y2, D, A, f2 = bu.make_quant_concept_pair(n, p, 0.5, seed, frac_signal=0.005, snr=1.0, shift_ratio=sr, frac_drift=0.5, return_alpha=True, return_f=True)
        X1, X2, dec = hs.messify(X1, X2, A, seed + 77)
        src = bu.rf_reg(seed, 100).fit(X1, Y1)
        r_rf = Y2 - src.predict(X2)
        r_or = Y2 - f2
        Xq = np.hstack([X2, (X2**2 - 1)]).astype(np.float32)
        for name, (Xd, r, q) in {"rf_learned": (X2, r_rf, False), "oracle_lin": (X2, r_or, False), "oracle_quad": (Xq, r_or, True)}.items():
            sc, nnz = score(Xd, r, q)
            R.setdefault(name, []).append(metr(sc, D, dec) + (nnz,))
    for k, v in R.items():
        v = np.array(v)
        lines.append(f"shift x{sr} {k:12s} AUC={v[:,0].mean():.3f} (s.e. {v[:,0].std(ddof=1)/2:.3f})  precision@|D|={v[:,1].mean():.3f}  decoy share of top-|D|={v[:,2].mean():.3f}  selected by BIC={v[:,3].mean():.0f}")
print("\n".join(lines)); open("sgshift_oracle_source.txt", "w").write("\n".join(lines) + "\n")
