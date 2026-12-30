import numpy as np
from mmd import fast_mmd
from VIMP_mmd_benchmark import MMD, compute_loco_mmd_batches
import warnings
from time import perf_counter
def check():
    rng = np.random.default_rng(2451)
    worst=0.
    count=0
    for n,m,p in [(6,5,1),(6,5,2),(6,6,5),(12,16,40),(20,20,97),(40,40,50)]:
        for kind in ['gaussian','location','sparse','duplicate','binary','constant']:
            x=rng.normal(size=(n+m,p))
            if kind=='location': x[n:,:min(p,5)]+=2
            if kind=='sparse': x[rng.random(x.shape)<0.90]=0.
            if kind=='duplicate': x[:3]=x[0]; x[3]=x[0];x[3,-1]+=3
            if kind=='binary': x=(x>0).astype(float)
            if kind=='constant': x.fill(0.)
            a=fast_mmd(x[:n],x[n:])
            # Reference np.median(empty) falls back to 1 on tied rows.
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',message='Mean of empty slice')
                warnings.filterwarnings('ignore',message='invalid value encountered in scalar divide')
                b,_=compute_loco_mmd_batches(x[:n],x[n:])
            np.testing.assert_allclose(a,b,atol=5e-13,rtol=0)
            worst=max(worst,np.abs(a-b).max())
            count+=1
    print(f'{count} checks, max absolute deviation = {worst:.3g}')
def wide():
    # At high p only compute selected exact deletions with original kernels.
    rng=np.random.default_rng(2451)
    for p in (1000,10000):
        n=15
        x=rng.normal(size=(n+n,p)); x[n:,:5]+=1.5
        score=fast_mmd(x[:n],x[n:])
        m=MMD()
        b=m(x[:n],x[n:])[0]
        truth=[]; ix=[0,4,33,101,p-1]
        for k in ix:
            y=np.delete(x,k,axis=1)
            truth.append(b-m(y[:n],y[n:])[0])
        np.testing.assert_allclose(score[ix],truth,atol=5e-13,rtol=0)
        print(f'p={p} (5 deletions), max absolute deviation = {np.max(np.abs(score[ix]-truth)):.3g}')
def speed():
    rng=np.random.default_rng(2451)
    for n in [50,100]:
        for kind in ['location','sparse']:
            x=rng.normal(size=(2*n,10000))
            if kind=='sparse': x[rng.random(x.shape)<0.995]=0.
            x[n:,:15]+=0.5
            t=perf_counter()
            score=fast_mmd(x[:n],x[n:])
            print(n,kind,perf_counter()-t,score.max(),flush=True)
if __name__=='__main__': check();wide();speed()
