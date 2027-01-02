"""Exact blockwise backup for the large-grid BorutaPy lane only. Never a trial record."""
import numpy as np, sys,hashlib,os,types
from pathlib import Path
from tempfile import TemporaryDirectory
HERE=Path(__file__).resolve().parent
if (HERE.parents[1]/'fastlabel.py').exists():sys.path.insert(0,str(HERE.parents[1]))
from fastlabel import fast
def fit(X,seed,folder=HERE,step=25,interrupt=None):
    import quickpass as qp,cross
    assert X.dtype==np.float32 and X.flags.c_contiguous
    n,p=X.shape
    y=np.repeat([0,1],n//2)
    rf=qp.DenseRF(n_estimators=150,n_jobs=1,class_weight="balanced",max_features="sqrt",min_samples_leaf=max(1,round(np.sqrt(n)/2)),random_state=seed)
    model=cross.BorutaPy(rf,n_estimators='auto',max_iter=15,random_state=seed)
    h=hashlib.sha256(memoryview(X).cast('B'))
    h.update(str((n,p,int(seed),rf.min_samples_leaf)).encode())
    for f in [__file__,sys.modules['fastlabel'].__file__,sys.modules[cross.BorutaPy.__module__].__file__]:h.update(Path(f).read_bytes())
    sig=h.hexdigest();dst=folder/'boruta_partial.npz'
    saved={}
    if dst.exists():
        with np.load(dst,allow_pickle=False) as q:
            if str(q['signature'])==sig:saved={k:q[k] for k in q.files if k!='signature'}
    iteration=0
    def shadows(self,X,y,dec):
        nonlocal iteration
        iteration+=1
        ids=np.flatnonzero(dec>=0);width=len(ids);s=width
        while s<5:s*=2
        totalwidth=width+s;T=self.estimator.n_estimators;rng=self.random_state
        assert rng is self.estimator.random_state
        key='r'+str(iteration)
        total=np.zeros(totalwidth);done=used=0
        if key in saved:
            assert np.array_equal(saved[key+'_ids'],ids)
            done,used,budget=map(int,saved[key+'_state'])
            assert budget==T and 0<=used<=done<=T
            total=saved[key].copy()
            assert np.isfinite(total).all() and total.shape==(totalwidth,)
        A=np.empty((n,totalwidth),dtype='f') if done<T else None
        if A is not None:
            for j,i in enumerate(ids):A[:,j]=X[:,i]
        for j in range(s):
            v=X[:,ids[j%width]].copy();rng.shuffle(v)
            if A is not None:A[:,width+j]=v
        if done:rng.randint(np.iinfo(np.int32).max,size=done)
        while done<T:
            count=min(step,T-done)
            batch=fast(A,rng,count,labels=y,depth=rf.max_depth,minleaf=rf.min_samples_leaf)
            for tree in batch.estimators_:
                if tree.tree_.node_count>1:
                    total+=tree.tree_.compute_feature_importances()
                    used+=1
            del batch
            done+=count
            saved[key]=total;saved[key+'_ids']=ids;saved[key+'_state']=np.array([done,used,T])
            tmp=dst.with_suffix('.tmp')
            with tmp.open('wb') as f:np.savez_compressed(f,signature=sig,**saved)
            os.replace(tmp,dst)
            if folder==HERE:print('BorutaPy block',sig[:10],iteration,done,T,flush=True)
            if interrupt==(iteration,done):raise InterruptedError()
        if used:
            total=total/used;total=total/total.sum()
        real=np.full(p,np.nan);real[ids]=total[:width]
        return real,total[width:]
    model._add_shadows_get_imps=types.MethodType(shadows,model)
    model.fit(X,y)
    return model
def activate():
    import slower,large
    original=slower.one
    def one(lane,X,S,seed,tie):
        if lane=='boruta' and X.size>=1500000:
            rr=np.array(fit(X,seed).ranking_,float)
            return large.small_metrics({'BorutaPy':(rr.max()-rr+1)/rr.max()},S,tie)
        return original(lane,X,S,seed,tie)
    slower.one=one
def verify():
    import quickpass as qp,cross
    qp.switch(qp.DenseRF)
    with TemporaryDirectory() as td:
        for n,p,seed in [(72,119,2451),(82,4,10370),(128,510,18289)]:
            X=np.random.default_rng(seed).standard_normal((n,p),dtype='f');X[n//2:,:2]+=1.5
            ref=qp.DenseRF(n_estimators=150,n_jobs=1,class_weight='balanced',max_features='sqrt',min_samples_leaf=max(1,round(np.sqrt(n)/2)),random_state=seed)
            model=cross.BorutaPy(ref,n_estimators='auto',max_iter=15,random_state=seed)
            model.fit(X,np.repeat([0,1],n//2))
            for i in (1,6):
                try:fit(X,seed,Path(td),step=13,interrupt=(i,13))
                except InterruptedError:pass
                else:raise AssertionError()
            for _ in range(2):
                trial=fit(X,seed,Path(td))
                for field in ['importance_history_','ranking_','support_','support_weak_']:
                    np.testing.assert_array_equal(getattr(trial,field),getattr(model,field))
                np.testing.assert_array_equal(trial.random_state.get_state()[1],model.random_state.get_state()[1])
                assert trial.random_state.get_state()[2:]==model.random_state.get_state()[2:]
            print(n,p,seed,'full histories and RNG parity PASS',flush=True)
if __name__=='__main__':verify()
