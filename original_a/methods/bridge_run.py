import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from feature_bench import *
import csv,traceback, time, json
from multiprocessing import Pool
sys.path[0:0]=[str(BASE.parent/'wide'),str(BASE.parent)]
from bridge import bridge,cases
def run(item):
    name,case,rep=item
    out=BASE/'raw'/(f'{name}_{case}_{rep}.json')
    if out.exists():return
    X,S,seed=bridge(case,rep)
    n=len(X)//2
    y=np.repeat([0,1],n)
    t=time.perf_counter()
    try:
        native=None
        if name=='RF-Shadow': a=rfdom_shadow(X,y,seed+1)
        elif name=='RF-PIMP': a=rfdom_pimp(X,y,seed+2,n_null=10)
        elif name=='RF-Boruta':a=rfdom_boruta(X,y,seed+3,n_iter=5)
        elif name=='DataFix':a,native=datafix_locate(X[:n],X[n:],seed+11,trees=75,folds=3)
        elif name=='FSL-Net-NP':
            from fsl_port import predict
            a=predict(X[:n],X[n:])
        elif name=='BorutaPy':
            from boruta import BorutaPy
            model=RandomForestClassifier(n_estimators=150,n_jobs=1,class_weight="balanced",max_features='sqrt',min_samples_leaf=max(1,round(np.sqrt(len(X))/2)),random_state=seed)
            sel=BorutaPy(model,n_estimators='auto',max_iter=15,random_state=seed)
            sel.fit(X,y)
            native=sel.support_.astype(int)
            rr=np.array(sel.ranking_,float);a=(rr.max()-rr+1)/rr.max()
        else:raise ValueError(name)
        assert a.shape==(20,) and np.isfinite(a).all()
        res=dict(method=name,case=case,rep=rep,seed=seed,score=a.tolist(),S=S.tolist(),elapsed=time.perf_counter()-t,native=None if native is None else native.tolist())
        tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(res));tmp.replace(out)
        print(name,case,rep,round(res['elapsed'],2),flush=True)
    except Exception:
        traceback.print_exc()
        raise
def collect():
    path=BASE/'scores.csv';tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['case','rep','seed','method','feature','score','truth','native'])
        for fn in sorted((BASE/'raw').glob('*.json')):
            d=json.loads(fn.read_text())
            for j,score in enumerate(d['score']):
                w.writerow([d['case'],d['rep'],d['seed'],d['method'],j,score,int(j in d['S']),'' if d['native'] is None else d['native'][j]])
    tmp.replace(path)
if __name__=='__main__':
    (BASE/'raw').mkdir(exist_ok=True)
    if len(sys.argv)>1 and sys.argv[1]=='collect':collect();raise SystemExit
    names=sys.argv[1].split(',') if len(sys.argv)>1 else ['RF-Shadow','RF-PIMP','RF-Boruta','DataFix','FSL-Net-NP','BorutaPy']
    jobs=int(sys.argv[2]) if len(sys.argv)>2 else 2
    reps=int(sys.argv[3]) if len(sys.argv)>3 else 5
    with Pool(jobs) as pool:
        for _ in pool.imap_unordered(run,[(name,case,rep) for rep in range(reps) for case in cases for name in names]):pass
    collect()
