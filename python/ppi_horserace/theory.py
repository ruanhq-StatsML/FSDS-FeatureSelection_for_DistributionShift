"""Oracle (full-pool) variance of every strategy vs the simulated CI width in results/*.csv. See DERIVATION.md.
Design-based variances on the fixed pool (y known):  SRS  V = (1-B/N) Var(y - g)/B
  strata  V = sum_k W_k^2 (1-n_k/N_k) Var_k(y - lam_k J)/n_k     Poisson  V = N^-2 sum (1-pi)/pi (r - rbar)^2.   Predicted rel. width = sqrt(V / V_human)."""
import numpy as np, pandas as pd
from horserace import BUILD, alloc
import ood_audit as oa

lam = lambda y, g: float(np.clip(np.cov(y, g)[0, 1] / g.var(), 0, 2)) if g.var() > 1e-12 else 0.0
srs = lambda r, B, N: (1 - B / N) * r.var() / B
rows, extra = [], []
for task, mk in BUILD.items():
    t = mk(); y, N, J = t.yp, t.N, t.Jp[:, 0]
    emp = pd.read_csv(f"results/{t.name}.csv")
    st = np.minimum((t.rank * 4).astype(int), 3); Nk = np.bincount(st, minlength=4)
    for B in sorted(emp.budget.unique()):
        V = {"Human-only": srs(y, B, N), "PPI": srs(y - J, B, N), "PPI++": srs(y - lam(y, J) * J, B, N)}
        if t.Jp.shape[1] > 1:
            A = np.c_[np.ones(N), t.Jp]; V["MultiPPI"] = srs(y - A @ np.linalg.lstsq(A, y, rcond=None)[0], B, N)
        for k in ("RePPI", "Meta-RePPI", "OOD-RePPI"):
            g = t.ghist[k]; V[f"{k}[hist]"] = srs(y - lam(y, g) * g, B, N)
        for name, nk in {"StratPPI-prop": alloc(Nk, np.ones(4), B), "StratPPI-ney": alloc(Nk, np.array([t.sd["ood"][st == k].mean() for k in range(4)]), B)}.items():
            v = 0
            for k in range(4):
                m = st == k; l = lam(y[m], J[m]); v += (Nk[k] / N) ** 2 * (1 - nk[k] / Nk[k]) * (y[m] - l * J[m]).var() / nk[k]
            V[name] = v
        pois = lambda g, sk, lm: (lambda pi: (np.sum((1 - pi) / pi * (y - g - np.mean(y - g)) ** 2) / N ** 2, pi))(oa.inclusion_probs(t.sd[sk], t.rank, B, lm, .5))
        for name, gk, sk, lm in [("Robust-Active PPI", "Meta-RePPI", "base", 0.), ("Active OOD-RePPI", "OOD-RePPI", "ood", .5)]:
            g = t.ghist[gk]; V[name], _ = pois(g, sk, lm)
            pi = oa.inclusion_probs(t.sd[sk], t.rank, B, lm, .5); G = t.top; rG = (y - g)[G]; NG = G.sum()
            vG = np.sum((1 - pi[G]) / pi[G] * (rG - rG.mean()) ** 2) / NG ** 2; vG0 = (1 - B / N) * (rG - rG.mean()).var() / (B * NG / N)   # top-20% subgroup, SRS expected n_G = B*NG/N
            extra.append(dict(task=t.name, budget=B, strategy=name, design_effect=V[name] / srs(y - g, B, N), design_effect_top20=vG / vG0))
        for n, v in V.items():
            e = emp[(emp.budget == B) & (emp.strategy == n)].rel_width.iloc[0]
            rows.append(dict(task=t.name, budget=B, strategy=n, predicted=np.sqrt(v / V["Human-only"]), simulated=e))
    w = Nk / N; sk = np.array([(y[st == k] - lam(y[st == k], J[st == k]) * J[st == k]).std() for k in range(4)]); tot = (y - lam(y, J) * J).var()
    extra.append(dict(task=t.name, strategy="strata: prop / total, Neyman / total", design_effect=np.sum(w * sk ** 2) / tot, corr_S_resid=np.sum(w * sk) ** 2 / tot))
    extra.append(dict(task=t.name, strategy="judge: rho, sd(J)/sd(y)", design_effect=np.corrcoef(y, J)[0, 1], corr_S_resid=J.std() / y.std()))
    g0, g1 = t.ghist["Meta-RePPI"], t.ghist["OOD-RePPI"]
    extra.append(dict(task=t.name, strategy="S-gain E[(m1-m0)^2]/Var(y-m0)", design_effect=np.mean((g1 - g0) ** 2) / np.var(y - g0), corr_S_resid=np.corrcoef(t.blk["S"][1][:, 0], (y - g0) ** 2)[0, 1]))
d = pd.DataFrame(rows); d["gap"] = d.simulated - d.predicted
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(d.pivot_table(index="strategy", columns=["task", "budget"], values="predicted", sort=False).round(2).to_string())
print("\nsimulated - predicted: mean abs %.3f, max abs %.3f" % (d.gap.abs().mean(), d.gap.abs().max()))
print(d.loc[d.gap.abs() > .04].round(3).to_string(index=False))
print(pd.DataFrame(extra).round(3).to_string(index=False)); d.to_csv("results/theory_check.csv", index=False)
