"""Blind screen and independent single-confirmation test. Python 3.12, NumPy 2+."""
import sys,time,hashlib,csv,itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.base import BaseEstimator
from pair_api import dr_response
from cells import Cells
tr=np.array(list(itertools.combinations(range(20),3)))
a,b,c=tr.T
ix=lambda t: int(np.flatnonzero((tr==np.array(t)-1).all(1))[0])
target,clone,other=[ix(t) for t in [(3,11,17),(4,11,17),(6,9,14)]]
def name(j):return '-'.join(str(x+1) for x in tr[j])
N=2400
s=np.tile(np.repeat([-1,1],N),2)
dev=np.arange(4*N)<2*N
patterns=np.array(list(itertools.product([-1.,1.],repeat=3)))
u,v,w=patterns.T
walsh=np.array([np.ones(8),u,v,w,u*v,u*w,v*w,u*v*w])
def stats(X):
    # Reconstruct all 2x2x2 tables from Walsh sums. Bit one means a negative sign.
    bits=np.ascontiguousarray(np.pad(np.packbits(X.T<0,axis=1),((0,0),(0,4)))).view(np.uint64)
    sm=lambda x: N-2*np.bitwise_count(x).sum(-1,dtype=np.int32)
    m=sm(bits); cov=sm(bits[:,None,:]^bits[None,:,:])
    third=sm(bits[a]^bits[b]^bits[c])
    counts=np.stack([np.full(len(a),N),m[a],m[b],m[c],cov[a,b],cov[a,c],cov[b,c],third],axis=1)@walsh/8
    return counts,third/N
def test(x):
    p,l=stats(x[:N]);q,r=stats(x[N:])
    n=np.minimum(p.min(axis=1),q.min(axis=1))
    z=(r-l)/np.sqrt((2-r*r-l*l)/N)
    p=np.maximum(p,.5);q=np.maximum(q,.5)
    k=((np.log(q)-np.log(p))@walsh[-1])/np.sqrt((1/p+1/q).sum(axis=1))
    return z,np.where(n>0,k,0.),n
def data(rep,phase):
    rng=np.random.default_rng([270120627,phase,rep])
    x=rng.choice(np.array([-1,1],dtype=np.int8),size=(4*N,20))
    A=x[:,2];B=x[:,10]
    un,ua,ub,uc=rng.random((4,len(x)))
    sign=lambda f:(2*f.astype(np.int8)-1)
    def triple(d):return sign(un<(.5+.5*d*A*B))
    def mix(y,i,j,k):
        y[:,j]=sign(ua<(.5+.5*(.4+.2*s)*y[:,i]))
        y[:,k]=sign(ub<(.5+.15*s))
    for z in [0,.03,.05,.08,.20,.40]:
        y=x.copy();y[:,16]=triple(s*z)
        yield f'd{round(z*100):02d}',y
    y=x.copy();y[:,16]=triple(.4);yield 'stable',y
    y=x.copy();y[:,16]=sign(un<(.5+.2*s*A));yield 'pair',y
    y=x.copy();mix(y,2,10,16);yield 'collision',y
    y=x.copy();y[:,16]=triple(.08*s);mix(y,5,8,13);yield 'mixed',y
    y=x.copy();y[:,16]=triple(.08*s);y[:,3]=A*sign(uc>=.02);yield 'proxy',y

def po_paths(x,z,i,setting):
    t=(s>0).astype(int)
    memo={}
    def fit(j,g):
        key=(j,g)
        if key in memo:return memo[key]
        y=(x[:,j]>0).astype(float)
        Z=(x[:,g]>0).astype(float)
        r=dr_response(y,t,Z,dev,splits=3,seed=i,propensity=Cells(),outcome=Cells(),final=Cells())
        D,f=r['phi'],r['direction']
        loss=np.mean((D-f)**2)
        if len(g)<2: gain=0.
        else:
            # Saturated cell values from the frozen fit, weighted by development counts.
            lab=Z[:,0].astype(int)+2*Z[:,1].astype(int)
            n=np.bincount(lab[dev],minlength=4)
            assert n.min()>0 and np.unique(lab[~dev]).size==4
            full=np.array([f[lab[~dev]==k][0] for k in range(4)])
            basis=np.array([[1,0,0],[1,1,0],[1,0,1],[1,1,1]])
            coef=np.linalg.solve((basis.T*n)@basis,(basis.T*n)@full)
            red=(basis@coef)[lab[~dev]]
            gain=np.mean((D-red)**2)-loss
        memo[key]=[gain,r['gain_vs_zero'],loss,np.mean(D**2),np.mean(f**2),r['fraction_clipped']]
        return memo[key]
    for order,seq in [('forward',range(20)),('reverse',range(19,-1,-1))]:
        for mode in ['fixed','moving']:
            old=[]
            for j0 in seq:
                if mode=='fixed' and j0==16:continue
                if mode=='fixed':j=16;old.append(j0)
                else:j=j0
                # Fixed response also starts with the empty set.
                if mode=='fixed' and len(old)==1:
                    yield [i,setting,mode,order,0,17,'-',0,*fit(16,())]
                if len(old)<2:g=tuple(sorted(old))
                else:
                    ids=np.flatnonzero(np.isin(tr,old+[j]).all(1)&(tr==j).any(1))
                    k=ids[abs(z[ids]).argmax()]
                    g=tuple(v for v in tr[k] if v!=j)
                key=set(g)|{j}
                yield [i,setting,mode,order,len(old)+int(mode=='moving'),j+1,
                       '-'.join(str(v+1) for v in g) or '-',int(key=={2,10,16}),*fit(j,g)]
                if mode=='moving':old.append(j)
def one(args):
    i,phase=args
    out=[];path=[];cells=[]
    for setting,x in data(i,phase):
        v0,v1,n=test(x[dev]);w0,w1,m=test(x[~dev])
        row=[i,setting,int(n.min()),int(m.min())]
        for first,second in [(v0,w0),(v1,w1)]:
            k=abs(first).argmax()
            row.extend([name(k),first[k],second[k],int(abs(second[k])>=1.95996398454),int(k==target),int(k in [target,clone]),int(k==other),int(m[k])])
        out.append(row)
        if setting in ('d08','d40') and i<200:
            path.extend(po_paths(x,v1,i,setting))
            for aa,bb in itertools.product([-1,1],repeat=2):
                r=(~dev)&(x[:,2]==aa)&(x[:,10]==bb)
                cells.append([i,setting,aa,bb,*[f for group in [-1,1] for f in ((r&(s==group)).sum(),(r&(s==group)&(x[:,16]>0)).sum())]])
    return out,path,cells
if __name__=='__main__':
    phase={'smoke':0,'confirm':1}[sys.argv[1]]
    if phase:
        for line in Path('LOCK.sha256').read_text().splitlines():
            h,k=line.split('  ');assert hashlib.sha256(Path(k).read_bytes()).hexdigest()==h
    d=Path(sys.argv[2]);d.mkdir()
    heads=['rep setting min_discovery min_confirmation '+' '.join(k+'_'+col for k in ('raw','three') for col in 'id discovery_z held_z reject exact proxy distractor held_min'.split()),
           'rep setting mode order step response parents exact gain zero loss loss0 energy clip',
           'rep setting a b n0 pos0 n1 pos1']
    ff=[(d/(k+'.csv')).open('x',newline='') for k in ('trial','path','cells')]
    writers=list(map(csv.writer,ff))
    for f,h in zip(writers,heads):f.writerow(h.split())
    t0=time.perf_counter()
    with ProcessPoolExecutor(4) as pool:
        for i,res in enumerate(pool.map(one,[(i,phase) for i in range(500 if phase else 4)]),1):
            for f,rows in zip(writers,res):f.writerows(rows)
            if i%25==0 or i==4:
                for f in ff:f.flush()
                print(i,round(time.perf_counter()-t0,2),flush=True)
    for f in ff:f.close()
    print('elapsed',time.perf_counter()-t0)

