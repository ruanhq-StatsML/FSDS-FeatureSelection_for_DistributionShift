from engine import *
from sources.weekly.multimodal import load,PANELS
def more():
    L=[]
    for name in PANELS:
        for kind in ['clean','shuffle50','shuffle100']:
            for k in [1,2]:L.append(('modal',name,kind,str(k)))
    for kind in ['nonlinear','local','tails','shape']:
        for k in [10,4000]:L.append(('stress','Gaussian',kind,str(k)))
    for v in [.1,.25,.5,1.,1.5]:L.append(('sensitivity','Model1','mean_variance',str(v)))
    return L
def generate_more(task,rep):
    part,name,kind,level=task
    seed=2451+7919*rep
    rng=np.random.default_rng(seed);r=np.random.default_rng(seed+133)
    n=100
    if part=='modal':
        A,g=load(name,True);u=np.unique(g)
        for attempt in range(40):
            c=np.isin(g,rng.permutation(u)[:len(u)//2])
            if min(c.sum(),(~c).sum())>=n:break
        a,b=[rng.choice(np.flatnonzero(h),size=n,replace=False) for h in (c,~c)]
        assert not set(g[a]).intersection(g[b])
        X=np.ascontiguousarray(A[np.r_[a,b]],dtype='f')
        S=r.permutation(3)[:int(level)];Y=X[n:];before=Y.copy()
        q={'clean':0,'shuffle50':n//2,'shuffle100':n}[kind]
        for j in S:
            ix=rng.permutation(n)[:q];Y[ix,j]=Y[rng.permutation(ix),j]
        assert np.array_equal(np.sort(Y,axis=0),np.sort(before,axis=0))
        return X,S,seed,int((Y!=before).any(0).sum())
    if part=='sensitivity':
        n=200;X=rng.normal(size=(2*n,20));S=np.arange(8);v=float(level)
        X[n:,S]=v+np.sqrt(1+v)*X[n:,S]
        return X,S,seed,len(S)
    k=int(level)
    X,S,seed=dense('null',k,10000,n,rep);Y=X[n:];z=Y[:,S].copy()
    if kind=='nonlinear':Y[:,S]+=.5*(.75*np.sin(z)+.35*z*z+.25*z*np.roll(z,-1,axis=1))
    if kind=='local':
        rows=np.random.default_rng(seed+5).permutation(n)[:20]
        Y[np.ix_(rows,S)]+=np.random.default_rng(seed+6).choice([-2.,2.],k)
    if kind=='tails':
        # Symmetric heavy-tail contamination with matching population second moment.
        scales=np.where(np.random.default_rng(seed+5).random((k,n)).T<.05,4.,np.sqrt(.2/.95))
        Y[:,S]*=scales
    if kind=='shape':
        # Bimodal with unchanged population mean and variance.
        Y[:,S]=np.random.default_rng(seed+7).choice([-.95,.95],(k,n)).T+np.sqrt(1-.95**2)*z
    return X,S,seed,len(S)
def work(item):
    task,rep=item
    part,name,kind,level=task
    path=BASE/'grid'/('_'.join(task)+f'_{rep:03}.json')
    if path.exists():return
    t=time.time();X,S,seed,kedit=generate_more(task,rep)
    X=np.ascontiguousarray(X,dtype='f');p=X.shape[1]
    res=all_scores(X,S,seed,trees=(150,),corr=True,hsic=p<=60,et=True)
    obj=dict(suite=part,panel=name,kind=kind,level=level,n=len(X)//2,p=p,k=len(S),rep=rep,seed=seed,edited_k=kedit,
       support=S.tolist(),x_sha=hashlib.sha256(X.tobytes()).hexdigest(),results=res,sec=time.time()-t)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,allow_nan=False));tmp.replace(path)
if __name__=='__main__':
    items=[(t,r) for t in more() for r in range(20 if t[0]=='modal' else 10)]
    start=time.time()
    with mp.Pool(int(sys.argv[1])) as pool:
        for i,_ in enumerate(pool.imap_unordered(work,items),1):
            if i%20==0 or i==len(items):print(i,len(items),round(time.time()-start,1),flush=True)
