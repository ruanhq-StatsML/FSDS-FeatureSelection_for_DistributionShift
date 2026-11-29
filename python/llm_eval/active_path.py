"""Core fixed-Judge, without-replacement PAI/PPI sampling and path diagnostics."""
import numpy as np


def probabilities(weights, eps=.25):
    """Exact minimizer of sum(w_i^2/p_i), subject to p_i >= eps/M."""
    w = np.maximum(np.asarray(weights, float), 0); m = len(w)
    if m == 0 or not 0 < eps <= 1 or not np.isfinite(w).all():
        raise ValueError('Nonempty finite weights and 0 < eps <= 1 required')
    if w.sum() == 0 or eps == 1: return np.ones(m)/m
    floor = eps/m; free = np.ones(m, bool); p = np.full(m, floor)
    while True:
        q = w[free] / w[free].sum() * (1-floor*(~free).sum())
        low = q < floor
        if not low.any():
            p[free] = q
            return p/p.sum()
        free[np.flatnonzero(free)[low]] = False


def audit_path(proxy, weights, query, budget, rng, eps=.25, offline_gold=None):
    """Gold is accessed only through query; offline_gold is for diagnostics only.

    Weights remain fixed during the batch; probabilities change as rows leave.
    The oracle is implemented externally using weights=abs(gold-proxy).
    """
    f = np.asarray(proxy, float); w = np.asarray(weights, float); N = len(f)
    if f.ndim != 1 or w.shape != f.shape or not 1 <= budget <= N:
        raise ValueError('Aligned vectors and valid budget required')
    R = np.arange(N); base = f.mean(); corrected = 0.; z = []; audit = []; probs = []; v = []; gap = []
    for t in range(budget):
        p = probabilities(w[R], eps)
        if offline_gold is not None:
            r = np.asarray(offline_gold)[R]-f[R]
            second = r*r; signed = r.sum(); opt = probabilities(np.abs(r), eps)
            v.append(max(0., (np.dot(second, 1/p)-signed**2)/N**2))
            gap.append(max(0., np.dot(second, 1/p-1/opt)/N**2))
        j = rng.choice(len(R), p=p); i = R[j]; residual = query(i)-f[i]
        z.append(base + (corrected+residual/p[j])/N)
        corrected += residual; audit.append(i); probs.append(p[j]); R = np.delete(R,j)
    z=np.asarray(z); steps=np.arange(1,budget+1); est=np.cumsum(z)/steps
    se=np.full(budget,np.nan); se[1:]=np.sqrt(np.maximum(0,np.cumsum(z*z)[1:]-steps[1:]*est[1:]**2)/(steps[1:]*(steps[1:]-1)))
    return dict(estimate=est,se=se,index=np.asarray(audit),probability=np.asarray(probs),
                design_var=np.cumsum(v)/steps**2 if v else None,
                local_gap=np.asarray(gap) if gap else None,
                regret_contribution=np.cumsum(gap)/steps**2 if gap else None)
