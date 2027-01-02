import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
from design import make,grid,BASE
from rf import marginal,run_rf
from mmd import fast_mmd
from scipy.stats import rankdata
import time,numpy as np,sys,json,argparse,multiprocessing as mp
from pathlib import Path
def metrics(score,S,proxies,tie):
    # AUROC averages ties. Fixed seeded tie breaks for actionable lists, plus fractional check.
    p=len(score); k=len(S);r=rankdata(score)
    auc=(r[S].sum()-k*(k+1)/2)/(k*(p-k))
    order=np.lexsort((tie,-score));rr=np.empty(p,int);rr[order]=np.arange(p)+1
    h=rr[S];edge=score[order[k-1]]
    frac=np.sum(score[S]>edge)+(k-np.sum(score>edge))*np.mean(np.isin(np.flatnonzero(score==edge),S))
    prox=np.sum(rr[proxies]<=k)
    return dict(auc=float(auc),f1=float((h<=k).mean()),frac_f1=float(frac/k),hits=int((h<=k).sum()),
        top20=int((h<=20).sum()),top50=int((h<=50).sum()),first=int(h.min()),anyhit=int(h.min()<=k),
        proxy_at_k=int(prox),zeros=float(np.mean(score==0)),true_zero=float(np.mean(score[S]==0)),
        true_ranks=h.tolist(),top_ids=order[:max(k,20)].tolist(),true_scores=score[S].tolist())
def trial(item):
    idx,rep,trees,mode,root=item
    s,t,a,n,p,k,doM=grid()[idx]
    path=Path(root)/f'{mode}_{idx:03}_{rep:03}_{trees}.json'
    if path.exists():return
    X,S,pr,act=make(s,t,a,n,p,k,rep)
    seed=2451+7919*rep
    tie=np.random.default_rng(seed+107).random(p)
    res={};start=time.perf_counter()
    if mode!='mmd':
        sc,pred=run_rf(X,seed,trees)
        res.update(rf_sec=time.perf_counter()-start,split=float(np.mean(sc['RF-MDI'][S]>0)),
           domain_auc=float((rankdata(pred)[n:].sum()-n*(n+1)/2)/n**2))
        if mode!='trees':sc.update(marginal(X))
    else: sc={}
    if mode=='mmd' or (mode=='main' and doM):
        mstart=time.perf_counter()
        sc['MMD']=np.round(fast_mmd(X[:n],X[n:]),14)
        res.update(mmd_sec=time.perf_counter()-mstart)
    res.update(idx=idx,rep=rep,seed=seed,trees=trees,source=s,kind=t,a=a,n=n,p=p,k=k,
          support=S.tolist(),altered=act.tolist(),mode=mode,scores={name:metrics(v,S,pr,tie) for name,v in sc.items()})
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(res));tmp.replace(path)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--reps',type=int,default=20)
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--jobs',type=int,default=7)
    ap.add_argument('--trees',type=int,default=150)
    ap.add_argument('--mode',default='main',choices=['main','mmd','trees'])
    ap.add_argument('--ids',type=str,default='')
    ap.add_argument('--root',type=Path,default=BASE/'raw')
    args=ap.parse_args();args.root.mkdir(exist_ok=True,parents=True)
    ids=list(map(int,args.ids.split(','))) if args.ids else list(range(len(grid())))
    items=[(i,b,args.trees,args.mode,str(args.root)) for b in range(args.start,args.reps) for i in ids]
    t0=time.time()
    print(len(items),flush=True)
    with mp.Pool(args.jobs) as pool:
        for j,_ in enumerate(pool.imap_unordered(trial,items,chunksize=1),1):
            if j%20==0 or j==len(items):print(j,round(time.time()-t0,1),flush=True)
