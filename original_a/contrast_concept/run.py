"""Re-run the unchanged-X concept reference without altering the parent experiments."""
from pathlib import Path
import sys, os
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
sys.path[:0]=[str(ROOT/'legacy'),str(ROOT/'xonly')]
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import Ridge
from scipy.stats import rankdata
import experiment,design,correction,ridge
from CFPerm_AB_DGP import dgp
from scoring import all_scores
R=10.**np.linspace(-5,1,7)
cases=experiment.CASES+design.CASES
grid=[(c,r) for c in cases for r in R]+[('zero_marker',0.)]
METHODS=['FSDS-PO-Ridge0.2','FSDS-PO-Ridge5000','FSDS-PO-RidgeCV']
SEEDS=range(8126000,8126030)
def sample(s):
    # Use both unmodified generators at r=.1 and rescale their realized drift.
    X,ref,W=dgp('N0',seed=s)
    changes=[]
    for family in [experiment,design]:
        xx,ys,w=family.generate(s)
        assert np.array_equal(X,xx) and np.array_equal(w,W) and np.array_equal(ys[-1],ref)
        m=len(family.SNR)
        for i,c in enumerate(family.CASES):
            d=(ys[i*m]-ref)/np.sqrt(.1)
            for r in R:
                new=d*np.sqrt(r)
                if r<=.100000000001:
                    j=np.flatnonzero(np.isclose(family.SNR,r,atol=1e-13))[0]
                    np.testing.assert_allclose(ref+new,ys[i*m+j],rtol=2e-13,atol=3e-14)
                changes.append(new)
    changes.append(np.zeros_like(W))
    changes=np.asarray(changes)
    assert not np.any(changes[:,W==0])
    return X,ref+changes,W,changes
def setup():
    # Exact permutation indices used by FSDS_L2_Path.moments restricted to features and seeds used here.
    Path('cache').mkdir(exist_ok=True)
    for fold in [0,1]:
        a=np.empty((20,len(SEEDS)+24,500),dtype='uint16')
        for j in range(20):
            for h in range(a.shape[1]):
                a[j,h]=np.random.default_rng(SEEDS[0]+1000*fold+10000*j+h).permutation(500)
        target=Path(f'cache/indices_{fold}.npy')
        tmp=target.with_suffix(f'.{os.getpid()}.tmp.npy')
        np.save(tmp,a)
        tmp.replace(target)
    ridge.OUTCOME=['RidgeCV']
    def selected(x,y,matrix,seed):
        for a in (.2,5000):
            m=Ridge(alpha=a).fit(x,y.T)
            yield m.intercept_,m.coef_,np.full(len(y),a)
        cv=ridge.ridge_cv(x,y)
        yield cv.intercept_,cv.coef_,cv.alpha_
    ridge.final_models=selected
def scores(seed):
    X,Y,W,change=sample(seed)
    tr,te=W==0,W==1
    folds=StratifiedKFold(2,shuffle=True,random_state=seed)
    # Rows for held-out truth enter diagnostics only. Replace with zeros to keep training blind.
    a=[ridge.fold_fit(X,Y,W,np.zeros_like(change),ii,jj,seed,i)[0]
       for i,(ii,jj) in enumerate(folds.split(X,W))]
    out=dict(zip(METHODS,np.mean(a,axis=0)))
    src=Ridge(alpha=.2).fit(X[tr],Y[0,tr])
    y1=Y[:,te]
    data=np.concatenate([y1,y1-src.predict(X[te])],axis=0)
    for name in ('raw','squares','degree2','H3_add','Fourier','degree3','union'):
        Z,G=correction.design(X,name)
        for alpha in (.2,5000):
            pred=Ridge(alpha=alpha).fit(Z[te],data.T).coef_
            base=Ridge(alpha=alpha).fit(Z[tr],Y[0,tr]).coef_
            b1,b2=np.split(pred,2)
            for kind,b in [('gap',b1-base),('correction',b2)]:
                out[f'{kind}_{name}_R{alpha}']=np.sqrt((b*b)@G)
    return X,out,change
def run(seed):
    start=perf_counter()
    dest=Path('cache')/f'{seed}.csv'
    if dest.exists():return
    X,out,change=scores(seed)
    names=list(out)
    sc=np.stack(list(out.values()))
    assert sc.shape==(31,len(grid),20) and np.isfinite(sc).all()
    cut=np.sort(sc,axis=-1)[:,:,-3:]
    top=cut[:,:,0:1]
    credit=np.greater(sc,top)+(sc==top)*((3-(sc>top).sum(-1,keepdims=True))/(sc==top).sum(-1,keepdims=True))
    f1=credit[:,:,:3].mean(-1)
    avg_rank=rankdata(sc,axis=-1)
    auc=(avg_rank[:,:,:3].sum(-1)-6)/51
    ties=np.random.default_rng(seed+107).random(20)
    rank=np.lexsort((np.broadcast_to(ties,sc.shape),-sc),axis=-1)
    f1tie=(rank[:,:,:3]<3).mean(-1)
    rows=[(seed,c,r,name,f1tie[j,k],f1[j,k],auc[j,k],np.mean(change[k,500:]**2)) for j,name in enumerate(names) for k,(c,r) in enumerate(grid)]
    neg=all_scores(X,np.arange(3),seed)
    rows.extend((seed,'X_only_marker',0.,u['method'] if u['method']!='MMD' else 'MMD-LOCO',u['f1'],u['frac'],u['auc'],0.) for u in neg)
    temp=dest.with_suffix('.tmp')
    pd.DataFrame(rows,columns=['seed','case','snr','method','f1_at3','frac_at3','auc','realized_shift_mse']).to_csv(temp,index=False)
    temp.replace(dest)
    print(seed,round(perf_counter()-start,3),len(rows),flush=True)
def report():
    df=pd.concat([pd.read_csv(f'cache/{s}.csv') for s in SEEDS],ignore_index=True)
    assert df.shape==(30*(31*92+14),8) and not df.duplicated(['seed','case','snr','method']).any()
    assert np.isfinite(df.select_dtypes('number')).all().all()
    assert df[['f1_at3','frac_at3','auc']].min().min()>=-1e-12 and df[['f1_at3','frac_at3','auc']].max().max()<=1+1e-12
    df.to_csv('concept_seeds.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    summary=df.groupby(['case','snr','method']).agg(n_seeds=('seed','nunique'),f1_at3=('f1_at3','mean'),frac_at3=('frac_at3','mean'),auc=('auc','mean'),mcse=('f1_at3','sem'),empirical_energy=('realized_shift_mse','mean')).reset_index()
    assert summary.n_seeds.eq(30).all()
    summary.to_csv('concept_summary.csv',index=False)
    print('Complete',df.shape,summary.shape)
if __name__=='__main__':
    setup()
    for seed in SEEDS:run(seed)
    report()
