"""Exact screening retention on the original large covariate grid, one thread."""
import os,sys,fcntl,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
for nm in ('NUMEXPR_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'): os.environ[nm]='1'
sys.path.insert(0,str(ROOT.parent/'wide'))
sys.dont_write_bytecode=True
import large as L
import numpy as np
KB=np.array([q[2] for q in L.PARAMS])
METHODS=L.METHODS['marginal']
CKPT=ROOT/'blocks'
CKPT.mkdir(exist_ok=True)
def parts(X,ids,sign):
    n=len(X)//2
    z=X[n:,ids].astype('d')
    # Every intervention changes only IDs in its support. Univariate scores on
    # unaffected columns need be evaluated only once per base draw. The local
    # four-neighbor mechanism differs across K only on the wraparound columns.
    kernels=[]; keys=[]; lookup=np.zeros((L.L,30),dtype=int)
    for kind in L.TYPES:
        kernels.append(L.plant(z,kind));keys.extend(range(30))
        if kind=='highly_complex':
            for k in L.K[:-1]:
                kernels.append(L.plant(z[:,:k],kind)[:,-4:]);keys.extend(range(k-4,k))
    kernels=np.column_stack(kernels);keys=np.array(keys); width=len(keys)
    for j,(h,kind,k) in enumerate(L.PARAMS):
        v=lookup[j];v[:k]=np.arange(k)+width*h+L.TYPES.index(kind)*30
        if kind=='highly_complex' and k<30:v[k-4:k]=np.arange(4)+90+width*h+((k//5)-1)*4
    val=np.ascontiguousarray(np.column_stack([z[:,keys]+np.sqrt(r)*kernels*sign[keys] for r in L.SN]),dtype='f')
    local=L.marg(np.ascontiguousarray(np.vstack((X[:n,ids[np.tile(keys,len(L.SN))]],val)),dtype='f'))
    return lookup,local

def audit(b,r,verify=False):
    X,ids,sgn,seed=L.base(b,r)
    n,p=len(X)//2,X.shape[1]
    tie=np.random.default_rng(seed+107).random(p);ts=tie[ids]
    m0=L.marg(X);lookup,local=parts(X,ids,sgn)
    # For the i-th highest planted variable to enter the full top d, it
    # must outrank the (d-i+1)-th highest nonplanted variable. Use the
    # original deterministic tie key in both sub-rankings.
    out=np.zeros((L.L,len(METHODS),3),dtype='u1')
    cols=np.arange(30);mask=cols[None,:]<KB[:,None]
    lengths=np.stack((KB,np.full_like(KB,int(np.ceil(.20*p))),np.full_like(KB,int(np.ceil(.5*p)))),axis=1)
    for m,nm in enumerate(METHODS):
        s=m0[nm];order=np.lexsort((tie,-s))
        scores=np.where(mask,local[nm][lookup],-np.inf)
        ix=np.lexsort((np.broadcast_to(ts,scores.shape),-scores),axis=1)
        vals=np.take_along_axis(scores,ix,axis=1)
        thresholds=np.zeros((L.L,3,30),dtype=int)
        null=np.ones(p,bool)
        for k in L.K:
            null[ids[:k]]=False
            sub=order[null[order]]
            q=KB==k
            thresholds[q]=sub[lengths[q,:,None]-cols[None,None,:]-1]
        ok=(vals[:,None,:]>s[thresholds])|((vals[:,None,:]==s[thresholds])&(ts[ix][:,None,:]<tie[thresholds]))
        out[:,m,:]=ok.sum(axis=2)
    assert np.all(np.diff(out.astype(int),axis=2)>=0) and np.all(out<=KB[:,None,None])
    if verify:
        pth=L.path('marginal',b,r,0)
        if pth.exists():
            with np.load(pth) as d:
                ref=d['values'][:,:,L.FIELDS.index('hits')]
                assert np.array_equal(ref,out[d['indices'],:,0]),(b,r,np.sum(ref!=out[d['indices'],:,0]))
        js=[0,1,13,16,52,83,85,101,124,125] if b else list(range(126))
        for j in js:
            S,val,_=L.intervene(X,ids,sgn,j);old=X[n:,S].copy();X[n:,S]=val
            direct=L.marg(X) if b else m0.copy()
            if not b:
                loc=L.marg(np.ascontiguousarray(np.vstack((X[:n,S],val)),dtype='f'))
                for nm in METHODS:
                    direct[nm]=direct[nm].copy();direct[nm][S]=loc[nm]
            X[n:,S]=old
            for m,nm in enumerate(METHODS):
                rank=np.lexsort((tie,-direct[nm])).argsort()[S]
                ref=(rank[:,None]<lengths[j]).sum(0)
                assert np.array_equal(ref,out[j,m]),(b,r,j,nm,ref,out[j,m])
    return out

def main():
    lock=(ROOT/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
    t=time.time()
    for b in sorted(range(len(L.BATCHES)),key=lambda i:np.prod(L.BATCHES[i])):
        path=CKPT/f'b{b:02d}.npz'
        if path.exists():continue
        tmp=path.with_suffix('.tmp')
        if tmp.exists():
            with np.load(tmp) as d:arr=list(d['hits'])
        else:arr=[]
        for r in range(len(arr),L.REPS):
            arr.append(audit(b,r,verify=(r==0 and b in (0,39))))
            if len(arr)%5==0:
                with tmp.with_suffix('.part').open('wb') as w:
                    np.savez_compressed(w,hits=np.array(arr),batch=b,methods=METHODS,seeds=2451+7919*np.arange(len(arr)))
                tmp.with_suffix('.part').replace(tmp)
            if r<2 or r==29:print(b,r,L.BATCHES[b],round(time.time()-t,2),flush=True)
        tmp.replace(path)
if __name__=='__main__':main()
