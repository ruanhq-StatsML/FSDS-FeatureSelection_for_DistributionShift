"""SGShift-type L1 attribution with a lambda-free score: the largest lambda at which the feature enters the lasso path
(40 lambdas, columns standardised within the new batch) on the residual Y2 - f_source(X2).  The BIC rule used in the benchmark selects ~740 (= n) features when p >> n,
which turns the ranking into noise; the entry order does not depend on that choice.
Sources: RF fitted on batch 1 (learned) and the true stable mean function (oracle).  Messy features, p=15000, n=750."""
import sys, numpy as np
sys.path.insert(0, "../python")
import benchmark_ultrahigh_dim as bu, hard_setting_benchmark as hs
from sklearn.linear_model import lasso_path
from sklearn.metrics import roc_auc_score
n, p = 750, 15000
def entry(Xd, r):
    Xd = ((Xd - Xd.mean(0)) / (Xd.std(0) + 1e-8)).astype(np.float32)
    lam_max = np.abs(Xd.T @ (r - r.mean())).max() / len(r)
    al = lam_max * np.logspace(0, -1.2, 40)
    _, c, _ = lasso_path(Xd, r - r.mean(), alphas=al, max_iter=1000, tol=1e-4)
    nz = np.abs(c) > 1e-8
    first = np.where(nz.any(1), nz.argmax(1), 99)
    return -first.astype(float) + 1e-3 * np.abs(c[:, -1])
lines = []
for tag, kw in (("uniform drift", dict(dom_k=0)), ("5 dominant drift features (x5)", dict(dom_k=5, dom_mult=5.0))):
    for sr in (1.0, 0.25):
        R = {}
        for seed in range(4):
            X1, Y1, X2, Y2, D, A, f2 = bu.make_quant_concept_pair(n, p, 0.5, seed, frac_signal=0.005, snr=1.0, shift_ratio=sr, frac_drift=0.5, return_alpha=True, return_f=True, **kw)
            X1, X2, dec = hs.messify(X1, X2, A, seed + 77)
            src = bu.rf_reg(seed, 100).fit(X1, Y1)
            for name, r in (("rf_learned", Y2 - src.predict(X2)), ("oracle", Y2 - f2)):
                s = entry(X2.astype(np.float32), r)
                y = np.isin(np.arange(p), D).astype(int)
                top = np.argsort(-s)[: len(D)]
                dm = D[: kw.get("dom_k", 0)]
                R.setdefault(name, []).append([roc_auc_score(y, s), np.isin(top, D).mean(), np.isin(top, dec).mean(), np.isin(dm, np.argsort(-s)[: 2 * len(D)]).mean() if len(dm) else np.nan])
        for k, v in R.items():
            v = np.array(v)
            lines.append(f"{tag}, shift x{sr}, source={k}: AUC={v[:,0].mean():.3f} (s.e. {v[:,0].std(ddof=1)/2:.3f}) precision@|D|={v[:,1].mean():.3f} decoy share={v[:,2].mean():.3f}" + (f" dominant in top-2|D|={np.nanmean(v[:,3]):.2f}" if not np.isnan(v[:,3]).all() else ""))
            print(lines[-1], flush=True)
open("sgshift_path_entry.txt", "w").write("\n".join(lines) + "\n")
