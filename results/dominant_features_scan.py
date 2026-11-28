"""Screening when a few drift features dominate: p=15000, n=750, 38 drifting alphas, the first dom_k of them with loading x dom_mult.
Reports share of the drift variance carried by the dominant features, retention (K=500) of dominant vs weak drift features
by the lin / nonlinear screens, and the AUC of the |slope-difference z| scorer for dominant vs null and weak-drift vs null."""
import sys, numpy as np
sys.path.insert(0, "../python")
import benchmark_ultrahigh_dim as bu, screening_fsds as sf
from detect_weak_shift import Stats
from sklearn.metrics import roc_auc_score
n, p, K = 750, 15000, 500
lines = []
for dk, dm in ((0, 1.0), (5, 5.0), (5, 10.0)):
    for sr in (1.0, 0.25):
        R = []
        for seed in range(6):
            X1, Y1, X2, Y2, D, A = bu.make_quant_concept_pair(n, p, 0.5, seed, frac_signal=0.005, snr=1.0, shift_ratio=sr, frac_drift=0.5, return_alpha=True, dom_k=dk, dom_mult=dm)
            dom = D[: max(dk, 1)] if dk else D[:5]
            weak = np.setdiff1d(D, dom)
            Z = np.zeros((n, 0))
            sc = {k: [sf.scan(X, y, Z, k)[0] for X, y in ((X1, Y1), (X2, Y2))] for k in ("lin", "np", "sq")}
            lin = sf.union(*sc["lin"], K)
            nl = sf.fill(np.union1d(np.union1d(sf.union(*sc["lin"], K // 3), sf.union(*sc["np"], K // 3)), sf.union(*sc["sq"], K // 3)), *sc["np"], K)
            S = Stats(np.vstack([X1, X2]), np.r_[Y1, Y2], n)
            z = S.z(np.r_[np.ones(n), np.zeros(n)].astype(np.float32))
            s = np.maximum(np.abs(z[:p]), np.abs(z[p:]))
            null = np.setdiff1d(np.arange(p), A)
            def auc(g):
                idx = np.r_[g, null]; return roc_auc_score(np.r_[np.ones(len(g)), np.zeros(len(null))], s[idx])
            R.append([np.isin(dom, lin).mean(), np.isin(weak, lin).mean(), np.isin(dom, nl).mean(), np.isin(weak, nl).mean(), auc(dom), auc(weak),
                      np.isin(dom, np.argsort(-s)[:len(D)]).mean()])
        m = np.mean(R, 0)
        lines.append(f"dom_k={dk} x{dm:g} shift x{sr}: retained(lin) dom={m[0]:.2f} weak={m[1]:.2f} | retained(nl) dom={m[2]:.2f} weak={m[3]:.2f} | AUC(|z|) dom={m[4]:.2f} weak={m[5]:.2f} | dom in top-|D|={m[6]:.2f}   [first {max(dk,1) if dk else 5} drift features; chance retention 0.033]")
        print(lines[-1], flush=True)
open("dominant_features_scan.txt", "w").write("\n".join(lines) + "\n")
