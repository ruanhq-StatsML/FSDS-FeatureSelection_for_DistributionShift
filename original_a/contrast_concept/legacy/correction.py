"""Direct residual correction. Rank the same 20 original variables for every basis."""
from argparse import ArgumentParser
from itertools import combinations
from time import perf_counter
import warnings
from joblib import Parallel, delayed
import numpy as np
from sklearn.linear_model import Lasso, Ridge
from design import ROOT, SEEDS, GRID, generate, fourier
from linear_fsds import node_matrix

BASES = ['raw', 'squares', 'degree2', 'H3_add', 'Fourier', 'degree3', 'union']
MODELS = ['Lasso', 'DB', 'Ridge0.2', 'Ridge5000']

def design(X,name):
    p = X.shape[1]
    eye = np.eye(p)
    x2 = (X**2-1)/np.sqrt(2)
    Z, groups = [X], [eye]
    if name not in ['raw','Fourier']:
        Z.append(x2)
        groups.append(eye)
    if name in ['degree2','degree3','union']:
        i,j = np.triu_indices(p,1)
        Z.append(X[:,i]*X[:,j])
        groups.append(eye[i]+eye[j])
    if name in ['H3_add','degree3','union']:
        Z.append((X**3-3*X)/np.sqrt(6))
        groups.append(eye)
    if name in ['degree3','union']:
        i,j = np.where(~np.eye(p,dtype=bool))
        a,b,c = np.array(list(combinations(range(p),3))).T
        Z.extend([x2[:,i]*X[:,j], X[:,a]*X[:,b]*X[:,c]])
        groups.extend([eye[i]+eye[j],eye[a]+eye[b]+eye[c]])
    if name in ['Fourier','union']:
        for freq in (1,3):
            Z.extend(fourier(X,freq))
            groups.extend([eye,eye])
    return np.column_stack(Z),np.vstack(groups)

def slopes(Z,Y):
    A,center = node_matrix(Z,np.ones(len(Z)),alpha=.1)
    lasso = Lasso(alpha=.2,max_iter=10000,tol=1e-6)
    F = np.asfortranarray(Z)
    B = np.stack([lasso.fit(F,y).coef_.copy() for y in Y])
    error = Y-Y.mean(1,keepdims=True)-B@(Z-center).T
    ridge = [Ridge(alpha=a).fit(Z,Y.T).coef_ for a in (.2,5000.)]
    return np.stack([B,B+error@A,*ridge])

def run(seed,name):
    start = perf_counter()
    out = ROOT/'scores'/f'{name}_{seed}.npz'
    if out.exists():return
    X,Y,W = generate(seed)
    source = Ridge(alpha=.2).fit(X[W==0],Y[0,W==0])
    residual = Y[:,W==1]-source.predict(X[W==1])
    Z,groups = design(X[W==1],name)
    with warnings.catch_warnings(record=True) as logs:
        warnings.simplefilter('always')
        beta = slopes(Z,residual)
    score = np.sqrt((beta**2)@groups)
    assert score.shape==(4,len(GRID),20) and np.isfinite(score).all()
    triplet = {}
    if name in ['degree3','union']:
        # The first distinct triple is (X1,X2,X3). Record its top-1 & top-5 credit.
        v = abs(beta[:,:,630:1770])
        higher = (v>v[:,:,:1]).sum(2)
        ties = (v==v[:,:,:1]).sum(2)
        triplet = dict(triple1=np.clip((1-higher)/ties,0,1),triple5=np.clip((5-higher)/ties,0,1))
    tmp = out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,seed=seed,score=score,n_columns=Z.shape[1],seconds=perf_counter()-start,
                        warnings=[str(w.message) for w in logs],**triplet)
    tmp.replace(out)
    print(name,seed,round(perf_counter()-start,3),len(logs),flush=True)

if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('-w',type=int,default=4)
    parser.add_argument('--bases',nargs='+',default=BASES,choices=BASES)
    parser.add_argument('--seeds',type=int,default=100)
    args = parser.parse_args()
    (ROOT/'scores').mkdir(exist_ok=True)
    Parallel(n_jobs=args.w,batch_size=1)(delayed(run)(s,b) for b in args.bases for s in SEEDS[:args.seeds])
