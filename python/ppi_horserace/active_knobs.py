"""Knobs of the active design on the full pool (B=100): v_hat quality, oracle ceiling, alpha, lambda. Output feeds DERIVATION.md sec. 4."""
import numpy as np, sys
sys.path.insert(0,'.')
from horserace import BUILD
import ood_audit as oa
from scipy.stats import spearmanr
for task, mk in BUILD.items():
    t = mk(); y, N = t.yp, t.N; B = 100
    g = t.ghist["OOD-RePPI"]; r = y - g; rc = r - r.mean(); G = t.top
    srs = (1 - B/N) * rc.var() / B
    def V(pi, m=slice(None)): return np.sum((1-pi)/pi * rc**2) / N**2
    out = dict(task=t.name, corr_vhat_absr=round(np.corrcoef(t.sd["ood"], np.abs(rc))[0,1],3),
        corr_vhat_absr_top=round(np.corrcoef(t.sd["ood"][G], np.abs(rc)[G])[0,1],3),
        sd_ratio_top_vs_rest_true=round(rc[G].std()/rc[~G].std(),2),
        sd_ratio_top_vs_rest_vhat=round(t.sd["ood"][G].mean()/t.sd["ood"][~G].mean(),2),
        mean_vhat_over_true_top=round(t.sd["ood"][G].mean()/np.sqrt((rc[G]**2).mean()),2), mean_vhat_over_true_rest=round(t.sd["ood"][~G].mean()/np.sqrt((rc[~G]**2).mean()),2))
    # oracle pi ∝ |r|, mixed alpha=.5 (ceiling) and unmixed
    for nm, a, v, lm in [("used a=.5", .5, t.sd["ood"], .5), ("vhat only a=.5 lam0", .5, t.sd["ood"], 0), ("oracle |r| a=.5", .5, np.abs(rc)+1e-6, 0), ("oracle |r| a=0", 0, np.abs(rc)+1e-6, 0)]:
        pi = oa.inclusion_probs(v, t.rank, B, lm, a, floor=0.0 if a==0 else .3); out[nm] = round(V(pi)/srs, 3)
    for a in (0, .25, .5, .75, 1):
        pi = oa.inclusion_probs(t.sd["ood"], t.rank, B, .5, a, floor=0.01); out[f"alpha{a}"] = round(V(pi)/srs, 3)
        out[f"alpha{a}_top"] = round(np.sum(((1-pi)/pi*rc**2)[G]) / G.sum()**2 / ((1-B/N)*rc[G].var()/(B*G.sum()/N)), 3)
    for lm in (0, .5, 1, 2):
        pi = oa.inclusion_probs(t.sd["ood"], t.rank, B, lm, .5); out[f"lam{lm}"] = round(V(pi)/srs, 3)
        out[f"lam{lm}_top"] = round(np.sum(((1-pi)/pi*rc**2)[G]) / G.sum()**2 / ((1-B/N)*rc[G].var()/(B*G.sum()/N)), 3)
    pi = oa.inclusion_probs(t.sd["ood"], t.rank, B, .5, .5); out["pi_top_over_avg"]=round(pi[G].mean()/pi.mean(),2); out["maxw_over_srs"]=round((pi.mean()/pi.min()),2)
    print(out)
