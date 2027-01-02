"""Exact Cartesian covariate experiment. Rows 0..n-1 are the reference.
Cells are the 5040 combinations specified on 30 December. Saved float64 metrics,
no dense matrices in checkpoints. Run from wide/ after setting native threads to 1.
"""
from engine import *
from itertools import product
import traceback,fcntl,gc
ROOT=BASE/'night'/'large'
SN=np.logspace(-5,1,7)
P=np.linspace(500,2500,5).astype(int)
N=np.linspace(100,1500,8).astype(int)
K=np.linspace(5,30,6).astype(int)
TYPES=('linear','nonlinear','highly_complex')
# The level, intervention and support-size order is recorded, not inferred from execution order.
PARAMS=list(product(range(7),TYPES,K.tolist()))
BATCHES=list(product(P.tolist(),N.tolist()))
L=len(PARAMS)
REPS=30
METHODS={
 'marginal':['Welch','KS','BF','VarGap','W1'],
 'forest':['RF-OOB','RF-MDI'],
 'other':['Ridge','L1logit','ExtraTrees','CorrMax'],
 'mmd':['MMD-LOCO'],
 'hsic':['HSIC1','HSICmed'],
 'shadow':['RF-Shadow','RF-Boruta','RF-PIMP'],
 'fsl':['FSL-Net-NP'],'boruta':['BorutaPy'],'datafix':['DataFix'],
 'holdout':['RF-perm','XGB-perm','MLP-perm','Logit-perm'],'loco':['RF-LOCO'],
 'fixed':['PermuCATE','LOCO-R','SGShift-spec','SGShift-mis','DeltaSHAP','GRF'],
 'index':['PermuCATE','LOCO-R','SGShift-spec','SGShift-mis','DeltaSHAP','GRF']}
FIELDS=['f1','auc','frac','hits','precision10','adjusted','zeros','split','all_split','domain_auc','empirical_power']
def manifest():
    with open(BASE/'large_grid.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['cell','SNR','n_features','n_samples_per_domain','total_rows','n_shifted_features','mechanism','reps'])
        for b,(p,n) in enumerate(BATCHES):
            for j,(h,kind,k) in enumerate(PARAMS):w.writerow([b*L+j,f'{SN[h]:.0e}',p,n,2*n,k,kind,REPS])
    print('cells',len(BATCHES)*L,'paired data draws',len(BATCHES)*L*REPS)
def base(b,rep):
    p,n=BATCHES[b];seed=2451+7919*rep
    # Independent design streams per width and batch size. The 126 variants share base draws.
    rng,s,t=np.random.SeedSequence([seed,p,n,630]).spawn(3)
    X=np.random.default_rng(rng).standard_normal((2*n,p),dtype='f')
    ids=np.random.default_rng(s).permutation(p)[:30]
    sign=np.random.default_rng(t).choice([-1.,1.],30)
    return X,ids,sign,seed
def plant(z,kind):
    if kind=='linear':return np.ones_like(z)
    if kind=='nonlinear':
        # E(sin Z)=0 and E(sin^2 Z)=(1-exp(-2))/2. Odd/even terms are orthogonal.
        return (np.sin(z)+.5*(z*z-1))/np.sqrt((1-np.exp(-2))/2+.5)
    if kind!='highly_complex':raise ValueError(kind)
    # Three pairwise-orthogonal variance-one components. Distinct neighbors even at k=5.
    a,b,c,d=[np.roll(z,-i,axis=1) for i in range(1,5)]
    g=(abs(c)>1.6448536269514722).astype(float)
    return (a*b+np.where(b*c*d>=0.,1.,-1.)+(g-.1)*d/.3)/np.sqrt(3.)
def intervene(X,ids,sign,j):
    n=len(X)//2;h,kind,k=PARAMS[j];S=ids[:k];z=X[n:,S].astype('d')
    val=np.ascontiguousarray(z+np.sqrt(SN[h])*plant(z,kind)*sign[:k],dtype='f')
    return S,val,float(((val-z)**2).mean())
def materialize(b,rep,j):
    X,ids,sign,seed=base(b,rep);S,val,power=intervene(X,ids,sign,j)
    X[len(X)//2:,S]=val
    return X,S,seed,power
def marg(X):
    n=len(X)//2;sd=np.maximum(X.std(0,dtype='d'),1e-9)
    v=marginal(X);v.update(BF=bf(X),VarGap=abs(X[:n].var(0,dtype='d')-X[n:].var(0,dtype='d'))/sd**2,
        W1=(abs(np.sort(X[:n],axis=0)-np.sort(X[n:],axis=0)).mean(0,dtype='d')/sd).round(10))
    return v
def small_metrics(sc,S,tie):
    # Evaluation uses the same random ties and midranks as scoring.measure.
    return {m:measure(y,S,tie) for m,y in sc.items()}
def fixed_y(X,seed):
    p=X.shape[1];b=np.random.default_rng(271823).choice([-1.,1.],p)/np.sqrt(p)
    return np.tanh(X@b)+.5*np.sin(X[:,0])+.5*np.random.default_rng(seed+222).normal(size=len(X))
def one(lane,X,S,seed,tie):
    if lane=='forest':
        _,info,v=forest(X,S,seed,(150,))[0]
        return {m:dict(**info,**measure(y,S,tie)) for m,y in v.items()}
    if lane=='other':v=extra(X,seed,True,False,True)
    elif lane=='mmd':v={'MMD-LOCO':fast_mmd(X[:len(X)//2],X[len(X)//2:]).round(14)}
    elif lane=='hsic':v=hs(X)
    elif lane in ['shadow','boruta','datafix','fsl']:
        from quickpass import switch,DenseRF,aux
        switch(DenseRF);v=aux(X,S,seed,lane)
    elif lane in ['holdout','loco']:
        from holdout import holdout
        v=holdout(X,seed,lane)
    elif lane in ['fixed','index']:
        from cross import targets
        v=targets(X,S,seed,fixed_y(X,seed) if lane=='fixed' else np.arange(len(X),dtype=float))
    else:raise ValueError(lane)
    return small_metrics(v,S,tie)
def path(lane,b,r,block):
    return ROOT/lane/f'{b:02d}_{r:02d}_{block:03d}.npz'
def partsize(lane):
    return {'marginal':126,'forest':3,'other':3,'shadow':1,'mmd':1,'hsic':1}.get(lane,1)
def order(b,r,lane):
    # Balanced across support, intensity and generator. Each mechanism is represented early.
    g=np.random.default_rng([98,b,r if lane=='marginal' else 0])
    u=np.arange(L).reshape(7,3,6).transpose(0,2,1).reshape(-1,3)
    return u[g.permutation(len(u))].ravel()
def emit(lane,b,r,block,js,arr,sec):
    f=path(lane,b,r,block);tmp=f.with_suffix(f'.{os.getpid()}.tmp')
    with open(tmp,'wb') as w:
        np.savez_compressed(w,indices=js.astype(np.int16),values=arr,seconds=sec)
    tmp.replace(f)
def run(item):
    lane,b,r,block=item;f=path(*item)
    if f.exists():return
    start=time.time()
    indices=order(b,r,lane);h=partsize(lane);js=indices[block*h:block*h+h]
    X,ids,sign,seed=base(b,r);n=len(X)//2;p=X.shape[1]
    tie=np.random.default_rng(seed+107).random(p)
    arr=np.full((len(js),len(METHODS[lane]),len(FIELDS)),np.nan,dtype='d')
    if lane=='marginal':v=marg(X)
    for ii,j in enumerate(js):
        S,val,power=intervene(X,ids,sign,j)
        if lane=='marginal':
            # Every score in this lane is univariate. Reuse exactly the scores of untouched columns.
            cols=np.ascontiguousarray(np.vstack((X[:n,S],val)),dtype='f')
            local=marg(cols);out={}
            for name,scores in v.items():
                whole=scores.copy();whole[S]=local[name];out[name]=measure(whole,S,tie)
        else:
            saved=X[n:,S].copy();X[n:,S]=val
            out=one(lane,X,S,seed,tie);X[n:,S]=saved
        for jj,name in enumerate(METHODS[lane]):
            result=out[name];result['empirical_power']=power
            arr[ii,jj]=[result.get(k,np.nan) for k in FIELDS]
    assert np.isfinite(arr[:,:,:7]).all()
    emit(lane,b,r,block,js,arr,time.time()-start)
    return len(js),b,time.time()-start
def trial(item):
    try:return run(item)
    except Exception:
        with open(ROOT/'errors.log','a') as w:w.write(repr(item)+' '+traceback.format_exc()+'\\n')
        return (0,item[1],0)
def batches():
    # Cover every dimension/n pair at each repetition, alternating small and large n.
    return [int(i)*8+j for j in [0,7,3,4,1,6,2,5] for i in [0,4,2,1,3]]
def schedule(lane):
    # Stagger starts and finish 30 seeds for the first third of each matrix before later thirds.
    sub=L//partsize(lane)
    if lane=='marginal':
        for r in range(REPS):
            for b in batches():yield lane,b,r,0
    elif lane=='forest':
        # Stratified 21-cell panels. The first round spans all n,p with all 3 mechanisms.
        for start in range(0,sub,7):
            for r in range(REPS):
                for b in batches():
                    for i in range(start,min(start+7,sub)):yield lane,b,r,i
    else:
        for i in range(sub):
            for r in range(REPS):
                for b in batches():yield lane,b,r,i
def execute(lane,jobs):
    ROOT.mkdir(parents=True,exist_ok=True)
    lock=(ROOT/(lane+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (ROOT/lane).mkdir(exist_ok=True)
    start=time.time();n=0
    with mp.Pool(jobs) as pool:
        for x in pool.imap_unordered(trial,(t for t in schedule(lane) if not path(*t).exists()),chunksize=1):
            if x is None:continue
            n+=x[0]
            if n%30==0 or n<=65 or lane=='marginal' and n%1260==0:
                print(lane,n,round(time.time()-start,2),x[1],round(x[2],3),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='manifest':manifest()
    else:execute(sys.argv[1],int(sys.argv[2]))
