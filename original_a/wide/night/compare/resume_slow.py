"""Resume expensive original grid. Same HSIC statistic with column checkpoints."""
from pathlib import Path
import sys,hashlib
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]))
import large,slower,scoring
import numpy as np,ctypes as ct
from scipy.spatial.distance import pdist
old=large.hs
def chunk(X,folder=D,width=64):
    N,p=X.shape
    ident=hashlib.sha256(X.tobytes()+str(X.shape).encode()+(large.BASE/'hs.cpp').read_bytes()).hexdigest()
    dst=folder/(ident+'.npz')
    a=np.zeros(p);b=np.zeros(p);first=0
    if dst.exists():
        with np.load(dst,allow_pickle=False) as z:
            assert str(z['sha'])==ident
            first=int(z['end']);a[:first]=z['a'];b[:first]=z['b']
    fn=ct.CDLL(str(large.BASE/'hs.so')).hscore
    fn.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_double,ct.c_void_p,ct.c_void_p];fn.restype=None
    top=pdist(X,'sqeuclidean');d=np.empty_like(top)
    for i in range(1,N):
        j=i*(i-1)//2; ix=np.arange(i)
        d[j:j+i]=top[ix*N-ix*(ix+1)//2+i-ix-1]
    del top
    med=np.median(np.sqrt(d[d>0]),overwrite_input=True) if d.max()>0 else 1.
    assert all(v.dtype==np.float64 and v.shape==(p,) and v.flags.c_contiguous for v in (a,b))
    assert d.dtype==np.float64 and d.size==N*(N-1)//2 and d.flags.c_contiguous
    for j in range(first,p,width):
        h=min(p,j+width);x=np.ascontiguousarray(X[:,j:h].T,dtype='d')
        fn(N,h-j,x.ctypes.data,d.ctypes.data,1/(2*med**2+1e-12),a[j:h].ctypes.data,b[j:h].ctypes.data)
        tmp=dst.with_suffix('.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,sha=ident,end=h,a=a[:h],b=b[:h])
        tmp.replace(dst)
        if folder==D:print('HSIC partial',ident[:8],h,p,flush=True)
    return {'HSIC1':a.round(14),'HSICmed':b.round(14)}
def hs(X):return chunk(X) if X.size>=1500000 else old(X)
def test():
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as td:
        for sh in [(200,500),(96,173),(52,2500)]:
            X=np.random.default_rng(2451).standard_normal(sh,dtype='f')
            d=old(X);v=chunk(X,Path(td),37);y=chunk(X,Path(td))
            for k in d:assert np.array_equal(v[k],d[k]) and np.array_equal(v[k],y[k])
    print('HSIC chunk parity PASS',flush=True)
if __name__=='__main__':
    test()
    large.hs=hs
    import shadow_checkpoint
    shadow_checkpoint.activate()
    import boruta_checkpoint
    boruta_checkpoint.activate()
    slower.replay()
