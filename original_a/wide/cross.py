"""Paired census, X-only rankings and optional outcome-based diagnostic arms."""
from engine import *
from sources.weekly.multimodal import load,PANELS
from historical import getX
from fastlabel import fast as ft,mdi
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import warnings,traceback,functools
sys.path[:0]=[str(BASE.parent/'methods')]
import feature_bench as fb
from boruta import BorutaPy
import benchmark_ultrahigh_dim as u
u.N_JOBS=1
u.rf_reg.__defaults__=(100,1);u.rf_clf.__defaults__=(150,1,1000)
warnings.filterwarnings('ignore')
@lru_cache(None)
def array(source,key):
    if source=='modal':
        a=load(key)
        return ((a-a.mean(0))/np.maximum(a.std(0),1.e-8)).astype('f')
    if source=='sklearn':return getX(key)
    if source=='wide':
        if key=='RAGTruth':return rag()[0]
        if key=='Pick':return pick()
    if source=='synthetic':return np.random.default_rng(2201).normal(size=(300,int(key[1:]))).astype('f')
    return pools(source)[key]
def inventory():
    panels=[('wide','RAGTruth'),('wide','Pick'),('synthetic','p10000'),('synthetic','p20')]
    for f in ['pools','extra','extension','extension2','extension3','additional','additional_text','other']:
        if (BASE/'sources'/(f+'.npz')).exists():panels.extend((f,k) for k in pools(f))
    panels.extend(('modal',key) for key in PANELS)
    panels.extend(('sklearn',key) for key in ('digits40','breast30','diabetes10'))
    return panels
def make(pair,lev,rep=0):
    src,key=pair;A=array(src,key);p=A.shape[1]
    n=min(48,A.shape[0]//2)
    seed=2451+rep*7919;r=np.random.default_rng(seed);s=np.random.default_rng(seed+133)
    if src=='modal':
        _,g=load(key,True);u0=np.unique(g);mask=np.isin(g,r.permutation(u0)[:len(u0)//2])
        ids=np.concatenate([r.choice(np.flatnonzero(v),n,replace=False) for v in (mask,~mask)])
    else:ids=r.permutation(A.shape[0])[:2*n]
    X=A[ids]
    if hasattr(X,'toarray'):X=X.toarray()
    X=np.array(X,dtype='f',order='C',copy=True)
    assert np.isfinite(X).all() and n>=6 and p>1
    k=max(1,round(p*.05)) if lev=='sparse' else min(p-1,max(2,round(p*.4)))
    S=s.permutation(p)[:k];z=X[n:,S].copy()
    # Common nonlinear intervention, no outcome-dependent selection.
    delta=np.random.default_rng(seed+177).choice([-1.,1.],p)[S]
    if key=='RAGTruth':
        # Insert corpus values on zero entries at probability .15, including rare terms.
        c=rag()[1]
        for j in S:
            col=X[n:,j];v=c.data[c.indptr[j]:c.indptr[j+1]]
            ix=(col==0)&(r.random(n)<.15)
            if len(v):col[ix]=r.choice(v,size=ix.sum())
    else:X[n:,S]+=.35*delta+.5*(.75*np.sin(z)+.35*z*z+.25*z*np.roll(z,-1,axis=1))
    # Equal, prespecified conditional regression function on both sides. The random
    # signs use a stream independent of S and of the injection.
    v=np.random.default_rng(271823);beta=v.choice([-1.,1.],p)/np.sqrt(p)
    Y=np.tanh(X@beta)+.5*np.sin(X[:,0])+.5*np.random.default_rng(seed+222).normal(size=2*n)
    return X,S,seed,Y,int(np.sum(np.any(X[n:,S]!=z,axis=0)))
def aux(X,S,seed,mode):
    n=len(X)//2;p=X.shape[1];w=np.repeat([0,1],n);m={}
    if mode=='shadow':
        for key,offset,count,T in [('RF-Shadow',1,1,300),('RF-Boruta',3,5,100)]:
            rng=np.random.default_rng(seed+offset);wins=np.zeros(p);cum=np.zeros(p)
            for it in range(count):
                shadow=np.apply_along_axis(rng.permutation,0,X)
                v=mdi(ft(np.ascontiguousarray(np.hstack((X,shadow))),seed+offset+it,T).estimators_)
                diff=v[:p]-v[p:].max();wins+=diff>0;cum+=v[:p]
            m[key]=diff if count==1 else wins+cum/(cum.max()+1e-12)*1e-3
        base=mdi(ft(X,seed+2,100).estimators_);rng=np.random.default_rng(seed+9)
        null=np.array([mdi(ft(X,seed+13+j,100,labels=rng.permutation(w)).estimators_) for j in range(10)])
        m['RF-PIMP']=(base-null.mean(0))/(null.std(0)+1e-12)
    if mode=='boruta':
        rf=RandomForestClassifier(n_estimators=150,n_jobs=1,class_weight="balanced",max_features="sqrt",min_samples_leaf=max(1,round(np.sqrt(len(X))/2)),random_state=seed)
        sel=BorutaPy(rf,n_estimators='auto',max_iter=15,random_state=seed);sel.fit(X,w)
        rr=np.array(sel.ranking_,float);m['BorutaPy']=(rr.max()-rr+1)/rr.max()
    if mode=='datafix':
        m['DataFix']=fb.datafix_locate(X[:n],X[n:],seed+11,trees=75,folds=3)[0]
    if mode=='fsl':
        import fsl_cpu
        fsl_cpu.enable()
        from fsl_port import predict
        m['FSL-Net-NP']=np.concatenate([predict(X[:n,idx],X[n:,idx]) for idx in np.array_split(np.arange(p),int(np.ceil(p/5000)))])
    return m
def targets(X,S,seed,Y):
    w=np.repeat([0,1],len(X)//2);m={};n=len(X)//2
    fit=u.permucate_fit(X,Y,w,seed,40)
    m['PermuCATE']=u.permucate_vimp(fit,seed+5,10,min(10,X.shape[1]-1))[0]
    m['LOCO-R']=u.loco_r_risk(X,Y,w,seed+6,40)
    m['SGShift-spec'],m['SGShift-mis']=u.sgshift_l1(X[:n],Y[:n],X[n:],Y[n:],seed+4)
    m['DeltaSHAP']=u.delta_shap(X[:n],Y[:n],X[n:],Y[n:],seed+7)
    m['GRF']=u.causal_forest_vimp(X,Y,w,seed+9,40)
    return m
def outfile(pair,lev,rep,mode):
    src,key=pair
    return BASE/'cross'/(src+'_'+key.replace('/','-')+'_'+lev+f'_{rep}_{mode}.json')
def run(item):
    pair,lev,rep,mode=item;path=outfile(*item)
    if path.exists():return
    t=time.time()
    try:
        X,S,seed,Y,edited=make(pair,lev,rep)
        n=len(X)//2;p=X.shape[1]
        tie=np.random.default_rng(seed+107).random(p)
        if mode=='base':
            res=all_scores(X,S,seed,trees=(150,),corr=True,hsic=True,et=True)
        else:
            if mode in ('fixed','index'):
                m=targets(X,S,seed,Y if mode=='fixed' else np.arange(len(X),dtype=float))
            elif mode in ('holdout','loco'):
                from holdout import holdout
                m=holdout(X,seed,mode)
            else:m=aux(X,S,seed,mode)
            res=[]
            for name,v in m.items():
                assert len(v)==p and np.isfinite(v).all(),(name,v)
                res.append(dict(method=name,trees=0,**measure(v,S,tie)))
        assert len(res)
        o=dict(source=pair[0],panel=pair[1],density=lev,n=n,p=p,k=len(S),edited=edited,rep=rep,seed=seed,
            sha=hashlib.sha256(X.tobytes()).hexdigest(),support=S.tolist(),mode=mode,results=res,sec=time.time()-t)
        tmp=path.with_suffix('.'+str(os.getpid())+'.tmp');tmp.write_text(json.dumps(o,allow_nan=False));tmp.replace(path)
        print('OK',path.stem,round(time.time()-t,2),flush=True)
    except Exception:print('FAILED',item,traceback.format_exc(),flush=True)
def items(modes,reps=1):
    return [(pair,lev,rep,mode) for rep in range(reps) for pair in inventory() for lev in ('sparse','dense') if lev=='sparse' or array(*pair).shape[1]>2 for mode in modes]
if __name__=='__main__':
    modes=sys.argv[1].split(',');jobs=int(sys.argv[2]);L=items(modes,int(sys.argv[3]) if len(sys.argv)>3 else 1)
    L=[x for x in L if not outfile(*x).exists()]
    print('Pending',len(L),flush=True)
    if os.environ.get('REVERSE'):L=L[::-1]
    if 'fixed' in modes or 'index' in modes:
        import shap
        from econml.dml import CausalForestDML
    with mp.Pool(jobs) as pool:
        for _ in pool.imap_unordered(run,L):pass
