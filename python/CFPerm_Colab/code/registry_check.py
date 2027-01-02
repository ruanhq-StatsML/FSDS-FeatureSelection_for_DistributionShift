"""Compare three pilot labelings against sklearn, then audit all 100 saved rows per case."""
import os
import sys
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True
import ast
import argparse
from pathlib import Path
import numpy as np
here = Path(__file__).resolve().parent
root = here.parent
from model_registry_class import ModelRegistry
from CFPerm_AB import DGP, DGPs, grid, seeds

registry = ModelRegistry(ntree=150, nthread=1).as_r_style_dict()
cases = [(0, 1, 0), (11, 1, 0), (15, 1, 99)]


def get_labels(i, r, b):
    rng = np.random.default_rng(seeds(i, r, "pilot")["labels"])
    T = np.repeat([0,1], 500)
    w = T
    for _ in range(b):
        w = rng.permutation(T)
    return w


def reference(i, r, eps, b):
    s = seeds(i, r, "pilot")
    name, d = grid[i]
    df = DGP(seed=s["data"], epsilon=eps, **DGPs[name](d))
    X = np.ascontiguousarray(df.iloc[:,:20],dtype=float)
    y = df.Y.values
    w = get_labels(i, r, b)
    assert np.array_equal(df["T"].values,np.repeat([0,1],500))
    tr, te = np.split(np.random.default_rng(s["split"]).permutation(1000),2)
    star = np.random.default_rng(s["star"]).standard_normal((1000,20))
    truth = {"N0":np.zeros(1000),"A1":np.ones(1000),"A3":star[:,0],
             "A4":star.sum(axis=1)/np.sqrt(20)}[name]
    reg = registry["rf_regressor"]
    clf = registry["rf_classifier"]
    preds = []
    for arm in (0,1):
        idx = tr[w[tr]==arm]
        model = reg["fit"](X[idx],y[idx],seed=s["fit"])
        preds.append(reg["predict"](model, X))
    m0,m1 = preds
    prop = clf["fit"](X[tr],w[tr],seed=s["fit"]+2)
    e = clf["predict"](prop,X)
    pi = np.clip(e,.01,.99)
    psi = m1 - m0 + (y-np.where(w==1,m1,m0))*(w-pi)/(pi*(1-pi))
    tau = reg["fit"](X[tr],psi[tr],seed=s["fit"]+3)
    tau_star = reg["predict"](tau,star)
    original_loss = np.mean((psi[te]-reg["predict"](tau,X[te]))**2)
    v = np.empty(20)
    rng = np.random.default_rng(s["inner"])
    W = np.broadcast_to(X[te],(50,len(te),20)).copy()
    for j in range(20):
        z = np.delete(X,j,axis=1)
        nu = reg["fit"](z[tr],X[tr,j],seed=s["fit"]+100+j)
        mu = reg["predict"](nu,z[te])
        res = X[te,j]-mu
        for k in range(50):
            W[k,:,j] = mu + rng.permutation(res)
        est = reg["predict"](tau,W.reshape(-1,20)).reshape(50,-1)
        v[j] = (np.mean((psi[te]-est)**2,axis=1)-original_loss).mean()
        W[:,:,j] = X[te,j]
    return dict(scores=np.r_[v,np.mean(tau_star**2),tau_star.mean(),tau_star.var(),w[tr].sum()],
                tau=tau_star,truth=truth,propensity=e[te],pseudo=psi[te],train=tr,test=te)


def independent_decisions(V):
    perm = V[1:].T
    S,M = np.abs(V).sum(1),np.abs(V).max(1)
    pS = (S[:,None] >= S).mean(axis=0)
    pM = (M[:,None] >= M).mean(axis=0)
    q = np.minimum(pS,pM)
    pSM = np.mean(q<=q[0])
    cut = np.quantile(np.quantile(perm,.95,axis=1),.99)
    ids = np.flatnonzero(V[0]>cut).tolist()
    return dict(p_SUM=pS[0],p_MAX=pM[0],p_SUMMAX=pSM,
                rej_sum=pS[0]<=.05,rej_max=pM[0]<=.05,rej_summax=pSM<=.05,
                rejected=int(bool(ids)),rejected_feature=ids,threshold=cut,imp=V[0],perm_imp=perm,
                feature_specific_pval=np.mean(V>=V[0],axis=0),
                rej_alter=q[0]<=.05,rej_whole=(q[0]<=.05 and bool(ids)))


def replay_uploaded(V,i,r):
    """Replay the supplied function on saved V, fixing W_b and absolute MAX."""
    text=(root/"code/original/CFPerm_vimp_combined.py").read_text()
    start=text.index("def cfperm_feature_pvals_with_alter(")
    end=text.index("'''",start)
    src=text[start:end].replace("perm_imp[:, b] = permuCATE_vimp(X, Y, W,", "perm_imp[:, b] = permuCATE_vimp(X, Y, W_b,").replace("obs_max = np.max(imp)", "obs_max = np.max(np.abs(imp))")
    counter=iter(range(len(V)))
    def get_vimp(X,y,w,*args,**kwargs):
        b=next(counter)
        assert np.array_equal(w,get_labels(i,r,b))
        return V[b]
    scope=dict(np=np,_as_1d=np.ravel,MODEL_REGISTRY=registry,permuCATE_vimp=get_vimp)
    exec(compile(ast.parse(src),"<original-report-fields>","exec"),scope)
    ret=scope["cfperm_feature_pvals_with_alter"](np.zeros((1000,20)),np.zeros(1000),get_labels(i,r,0),
              np.ones(20),vimp="permucate",model_e="rf_classifier",seed=seeds(i, r, "pilot")["labels"],n_perm=len(V)-1)
    own=independent_decisions(V)
    assert set(ret) == {"imp", "perm_imp", "feature_specific_pval", "threshold",
                        "rejected", "rejected_feature", "rej_sum", "rej_max", "rej_alter", "rej_whole"}
    for key, val in ret.items():
        np.testing.assert_allclose(own[key],val,atol=1e-14,rtol=0)
    return own


def check(z, i, r, b):
    assert z["stage"] == "pilot" and z["epsilon"] == 1 and z["n_perm"] == 99
    assert z["grid_id"] == i and z["rep"] == r and z["model_e"] == "rf_classifier"
    assert all(z["seed_"+k] == v for k,v in seeds(i,r,"pilot").items())
    scores = z["scores"]
    assert scores.shape == (100,24) and np.isfinite(scores).all()
    V = scores[:,:20]
    Q,theta,H,n1 = scores[:,20:].T
    np.testing.assert_allclose(Q, theta**2 + H, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(Q[0], np.mean(z["tau0"]**2), atol=1e-14, rtol=0)
    np.testing.assert_allclose(theta[0], np.mean(z["tau0"]), atol=1e-14, rtol=0)
    counts = [get_labels(i,r,k)[z["train"]].sum() for k in range(100)]
    np.testing.assert_array_equal(n1, counts)
    decision = replay_uploaded(V,i,r)
    p_Q = (1 + np.count_nonzero(Q[1:] >= Q[0])) / 100
    decision.update(p_Q=p_Q, rej_Q=int(p_Q<=.05), q1_upper=np.quantile(V[1:],.95,axis=0))
    saved = {"imp":V[0], "perm_imp":V[1:].T}
    for k,v in decision.items():
        key = k.lower() if k in ("p_SUM","p_MAX","p_SUMMAX") else k
        actual = saved[key] if key in saved else z[key]
        np.testing.assert_allclose(actual,v,atol=1e-14,rtol=0,err_msg=key)
    print("  10 corrected output fields, Q identity and p-values verified",
          {k:float(z[k]) for k in ("p_sum","p_max","p_summax","p_Q","rej_alter","rej_whole")})
    oracle = reference(i,r,1,b)
    np.testing.assert_allclose(scores[b],oracle["scores"],atol=1e-11,rtol=1e-12)
    np.testing.assert_allclose(z["truth"],oracle["truth"],atol=1e-12,rtol=0)
    for k in ("train","test"):
        np.testing.assert_array_equal(z[k],oracle[k])
    delta = np.abs(scores[b]-oracle["scores"])
    print(f"  sklearn max |VIMP diff|={delta[:20].max():.3g}, |Q diff|={delta[20]:.3g}, "
          f"|theta diff|={delta[21]:.3g}, |H diff|={delta[22]:.3g}")
    if b==0:
        for a,k in (("tau","tau0"),("propensity","propensity"),("pseudo","pseudo")):
            np.testing.assert_allclose(z[k],oracle[a],atol=1e-11,rtol=1e-12)
            print(f"  max |{k} diff|={np.max(np.abs(z[k]-oracle[a])):.3g}")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw",type=Path,default=root/"pilot/raw")
    raw = parser.parse_args().raw
    for i,r,b in cases:
        filename = f"s{i:02}_r{r:03}.npz"
        print(f"{filename}  DGP={grid[i][0]}  epsilon=1  b={b}")
        with np.load(raw/filename) as z:
            check(z,i,r,b)
    print("PASS: three sklearn labelings and three saved 100 x 20 pilot matrices.")
