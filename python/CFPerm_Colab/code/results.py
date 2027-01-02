"""Rebuild the observed, labeling, and setting-level tables from frozen fits."""
import argparse
import csv
import gzip
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from CFPerm_AB import STAGES, seeds, grid
from summarize import design, wilson

TESTS = ["SUM","MAX","SUMMAX","Q"]
RULES = TESTS + ["rej_alter","rej_whole"]
FEATURES = [f"X_{j}" for j in range(1,21)]


def write_array(path, header, values):
    with gzip.open(path, "wt", compresslevel=2, newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(values)


def draw(root, out, stage, i, r, statistics):
    B = STAGES[stage][1]
    key = f"s{i:02}_r{r:03}"
    s = seeds(i,r,stage)
    with np.load(root / "raw" / f"{key}.npz") as f:
        z = {k:f[k] for k in f.files}
    assert str(z["stage"]) == stage and z["model_e"]=="rf_classifier"
    assert z["grid_id"]==i and z["rep"]==r and z["n_perm"]==B
    assert all(z["seed_"+k]==v for k,v in s.items())
    a = z["scores"]
    assert a.shape == (B+1,24) and np.isfinite(a).all()
    V = a[:,:20]
    Q,theta,H,n1 = a[:,20:].T
    S,M = np.abs(V).sum(1),np.abs(V).max(1)
    pS,pM = (rankdata(-x,method="max")/(B+1) for x in (S,M))
    q = np.minimum(pS,pM)
    p = [pS[0],pM[0],np.mean(q<=q[0]),np.mean(Q>=Q[0])]
    assert all(0 < x <= 1 for x in p)
    tau,truth = z["tau0"],z["truth"]
    assert tau.shape == truth.shape == (1000,)
    err = tau-truth
    mse = np.mean(err**2)
    np.testing.assert_allclose(Q,H+theta**2,atol=1e-12,rtol=0)
    np.testing.assert_allclose([Q[0],theta[0],H[0],mse],
            [np.mean(tau**2),tau.mean(),tau.var(),err.mean()**2+err.var()],atol=1e-12,rtol=0)
    if i==0 or i>=21:
        assert not truth.any() and abs(Q[0]-mse)<1e-12
    cut = np.quantile(np.quantile(V[1:],.95,axis=0),.99)
    hit = V[0]>cut
    alt = min(p[:2])<=.05
    assert cut==z["threshold"] and np.array_equal(np.flatnonzero(hit),z["rejected_feature"])
    assert alt==z["rej_alter"] and (alt and hit.any())==z["rej_whole"]
    name,d = grid[i]
    statistics.writerows((i,name,d,1,r,b,int(b==0),int(n1[b]),S[b],M[b],pS[b],pM[b],
                           q[b],1-q[b],Q[b],theta[b],H[b]) for b in range(B+1))
    write_array(out/"matrices"/f"{key}_VIMP.csv.gz",FEATURES,V)
    write_array(out/"matrices"/f"{key}_tau.csv.gz",["tau","truth"],np.c_[tau,truth])
    row = dict(stage=stage,**design(i),epsilon=1,rep=r,master=20261221,
               **{"seed_"+k:v for k,v in s.items()},n_perm=B,alpha=.05,n_labelings=B+1,
               status="valid",cpu_seconds=float(z["cpu_seconds"]),S=S[0],M=M[0],Q=Q[0],
               theta=theta[0],tau_sd=np.sqrt(H[0]),level_sq=theta[0]**2,H=H[0],
               H_perm=H[1:].mean(),Q_perm=Q[1:].mean(),truth_mean=truth.mean(),
               truth_Q=np.mean(truth**2),MSE=mse,level_error=err.mean()**2,centered_error=err.var(),
               threshold=cut,n_selected=hit.sum(),rejected=int(hit.any()),
               rej_alter=int(alt),rej_whole=int(alt and hit.any()))
    for t,x in zip(TESTS,p):
        label = t if t=="Q" else t.lower()
        assert x==z["p_"+label] and (x<=.05)==z["rej_"+label]
        row["p_"+t],row["reject_"+t] = x,int(x<=.05)
    for label,x in zip(("S","M","Q"),(S,M,Q)):
        row[label+"_perm50"],row[label+"_perm95"]=np.percentile(x[1:],[50,95])
    for j,v in enumerate(V[0],1):
        row[f"V_{j}"]=v
        row[f"feature_p_{j}"]=z["feature_specific_pval"][j-1]
    for t in (0,1):
        idx = (z["test"]>=500)==t
        e,y = z["propensity"][idx],z["pseudo"][idx]
        row[f"holdout_n{t}"]=idx.sum()
        for a in (5,50,95):
            row[f"e{t}_p{a:02}"]=np.percentile(e,a)
        row[f"e{t}_clip"]=np.mean((e<.01)|(e>.99))
        row[f"psi{t}_mean"],row[f"psi{t}_sd"]=y.mean(),y.std(ddof=1)
    return row


def collect(root,out,stage,R):
    limit,B,ids=STAGES[stage]
    if not 1<=R<=limit: raise ValueError("Invalid R")
    if list((root/"failed").glob("*.json")):
        raise SystemExit("Failed datasets are recorded. Review status_manifest.csv before reporting.")
    files = [root/"raw"/f"s{i:02}_r{r:03}.npz" for i in ids for r in range(1,R+1)]
    absent = [f for f in files if not f.is_file()]
    if absent: raise SystemExit(f"{len(absent)} missing. First missing file {absent[0]}")
    (out/"matrices").mkdir(exist_ok=True,parents=True)
    with gzip.open(out/"statistics.csv.gz","wt",compresslevel=2,newline="") as f:
        writer=csv.writer(f)
        writer.writerow("grid_id setting strength epsilon rep b observed train_n1 S M pS pM min_p SUMMAX Q theta H".split())
        df=pd.DataFrame([draw(root,out,stage,i,r,writer) for i in ids for r in range(1,R+1)])
    assert np.isfinite(df.drop(columns="strength").select_dtypes("number")).all().all()
    df.to_csv(out/"replicates.csv.gz",index=False)
    summary,rates=[],[]
    for i,g in df.groupby("grid_id"):
        x=dict(stage=stage,**design(i),epsilon=1,R=R,n_perm=B,alpha=.05)
        a=dict(**x,MSE=g.MSE.mean(),MSE_se=g.MSE.sem(),MSE_q25=g.MSE.quantile(.25),
               MSE_median=g.MSE.median(),MSE_q75=g.MSE.quantile(.75))
        for col in ("Q","theta","level_sq","H","H_perm","Q_perm","centered_error","level_error"):
            a[col]=g[col].mean()
        for t in RULES:
            k=int(g["reject_"+t if t in TESTS else t].sum())
            rates.append(dict(**x,test=t,**wilson(k,R)))
            a[t if t!="Q" else "Q_rate"]=k/R
        summary.append(a)
    pd.DataFrame(summary).to_csv(out/"summary.csv",index=False)
    pd.DataFrame(rates).to_csv(out/"wilson.csv",index=False)
    diag=["theta","tau_sd","level_sq","H","Q","truth_mean","truth_Q","H_perm","Q_perm","MSE",
          "level_error","centered_error","S","M","threshold","n_selected"]
    diag += [k for k in df if k.startswith(("e0_","e1_","psi0_","psi1_","S_perm","M_perm","Q_perm"))]
    df.groupby(["grid_id","setting"])[diag].quantile([.25,.5,.75]).rename_axis(
        ["grid_id","setting","quantile"]).to_csv(out/"diagnostics.csv")
    v=df.melt(["grid_id","setting","rep"],[f"V_{j}" for j in range(1,21)],"feature","V")
    v["absV"]=v.V.abs()
    v.groupby(["grid_id","setting","feature"])[["V","absV"]].quantile([.25,.5,.75]).rename_axis(
        ["grid_id","setting","feature","quantile"]).to_csv(out/"feature_summary.csv")
    print(f"{stage} validated {len(df)} datasets, {len(df)*(B+1)} labelings, {len(summary)} settings.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--stage",choices=STAGES,required=True)
    p.add_argument("--root",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--R",type=int)
    a=p.parse_args()
    root=a.root or Path(a.stage)
    collect(root,a.out or root/"results",a.stage,a.R or STAGES[a.stage][0])
