"""Resumable exact RF-Shadow/RF-Boruta/RF-PIMP on the slow lane. Cache only, not trial results."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib, os, sys, numpy as np
HERE=Path(__file__).resolve().parent
if (HERE.parents[1]/'fastlabel.py').exists():
    sys.path.insert(0,str(HERE.parents[1]))
from fastlabel import fast

def scores(X,S,seed,directory=HERE,step=25,interrupt_after=None):
    assert X.dtype==np.float32 and X.flags.c_contiguous
    n,p=X.shape
    sig=hashlib.sha256(memoryview(X).cast('B'))
    sig.update(np.asarray(S,dtype='<i8').tobytes())
    sig.update((str((n,p,int(seed)))+'|300+5x100+100+10x100').encode())
    for path in (Path(__file__),Path(sys.modules['fastlabel'].__file__)):sig.update(path.read_bytes())
    ident=sig.hexdigest();dst=directory/'shadow_partial.npz'
    done=np.zeros(17,np.int32);use=np.zeros_like(done);acc=np.zeros((17,2*p))
    if dst.exists():
        with np.load(dst,allow_pickle=False) as z:
            if str(z['signature'])==ident:
                done[:]=z['trees'];use[:]=z['count'];acc[:]=z['total']
                assert np.isfinite(acc).all() and np.all((use>=0)&(use<=done))
    def save():
        tmp=dst.with_suffix('.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,signature=ident,trees=done,count=use,total=acc)
        tmp.replace(dst)
        completed=int(done.sum())
        if directory==HERE:print('shadow trees',ident[:10],completed,1900,flush=True)
        if completed==interrupt_after:raise InterruptedError()
    def fit(i,B,state,T,y=None):
        k=int(done[i]);assert 0<=k<=T
        rnd=np.random.RandomState(state)
        if k:rnd.randint(np.iinfo(np.int32).max,size=k)
        while k<T:
            nt=min(step,T-k)
            forest=fast(B,rnd,nt,labels=y)
            for z in forest.estimators_:
                if z.tree_.node_count>1:
                    acc[i,:B.shape[1]]+=z.tree_.compute_feature_importances()
                    use[i]+=1
            del forest
            k+=nt;done[i]=k;save()
        v=acc[i,:B.shape[1]]/max(1,int(use[i]))
        return v/v.sum() if use[i] else v
    out={}
    B=np.empty((n,2*p),np.float32);B[:,:p]=X
    for key,offset,reps,T,index in [('RF-Shadow',1,1,300,0),('RF-Boruta',3,5,100,1)]:
        rng=np.random.default_rng(seed+offset)
        wins=np.zeros(p);cum=np.zeros(p)
        for j in range(reps):
            for a in range(p):B[:,p+a]=rng.permutation(X[:,a])
            v=fit(index+j,B,seed+offset+j,T)
            diff=v[:p]-v[p:].max();wins+=diff>0;cum+=v[:p]
        out[key]=diff if reps==1 else wins+cum/(cum.max()+1e-12)*1e-3
    del B
    base=fit(6,X,seed+2,100);rng=np.random.default_rng(seed+9)
    y=np.repeat([0,1],n//2)
    null=np.array([fit(7+j,X,seed+13+j,100,rng.permutation(y)) for j in range(10)])
    out['RF-PIMP']=(base-null.mean(0))/(null.std(0)+1e-12)
    assert done.sum()==1900
    return out
def activate():
    import slower,large
    original=slower.one
    def one(lane,X,S,seed,tie):
        if lane=='shadow' and X.size>=1500000:
            return large.small_metrics(scores(X,S,seed),S,tie)
        return original(lane,X,S,seed,tie)
    slower.one=one

def verify():
    import cross
    with TemporaryDirectory() as td:
        for n,p,seed in [(64,123,2451),(52,367,10370)]:
            X=np.random.default_rng(seed).standard_normal((n,p),dtype='f')
            S=np.arange(5)
            a=cross.aux(X,S,seed,'shadow')
            for end in (75,425,1375):
                try:scores(X,S,seed,Path(td),25,end)
                except InterruptedError:pass
                else:raise AssertionError('interruption test did not run')
            b=scores(X,S,seed,Path(td),25)
            c=scores(X,S,seed,Path(td),25)
            assert a.keys()==b.keys()==c.keys()
            for k in a:
                np.testing.assert_array_equal(a[k],b[k])
                np.testing.assert_array_equal(a[k],c[k])
            print('shadow exact / three interruptions / cached reload PASS',n,p,seed,flush=True)
if __name__=='__main__':verify()
