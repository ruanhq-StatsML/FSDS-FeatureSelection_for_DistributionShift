"""One common benchmark for past input laws. No Y is supplied to a selector."""
import numpy as np
from sources import extra_ab,CFPerm_AB_DGP as ab
from sources.plant import plant,_ci_site
from rfperm_dgp import legacy,generate
from rfperm_dgp.generate_dependence_shift import generate as higher
from sklearn.datasets import load_digits,load_diabetes,load_breast_cancer
from functools import lru_cache
SUP={'cs_only':[0,4],'cs_linear':4,'cs_quadratic':4,'cs_sparse_mean':2,'cs_dense_mean':14,
     'cs_scale':6,'cs_correlation':10,'cs_warp':6,'cs_combined':15}
def hist_tasks():
    tasks=[]
    def add(key,method,levels):
        for lev in levels:tasks.append(('week',key,method,str(lev)))
    for c in range(1,7):
        levels=ab.delta_grid if c<=3 else ab.v_grid
        add('B'+str(c),'native',levels)
        if c in [3,6]:add('B'+str(c),'plus20',levels)
    for kind in SUP:add('Registry',kind,[.35,1])
    for key in ('active','nuisance','balanced'):add('PairCorr',key,[.3,.6])
    for p in [20,100,1000]:add('Direction','AR'+str(p),['mu0.2_v1','mu0_v2','mu0.2_v2'])
    add('TimeSeries','lag1-6-24',[.8])
    for m in ('linear','nonlinear'):add('Legacy',m,[.5])
    add('MixedOrder','step-sine-tail',[.8])
    add('Switch','variance1.6',[20,500])
    add('FSDS10','single',[.663,.78,.897,-.78,4])
    add('DRcontrol','two',[1.25])
    for key in ['AR03','AR07','digits40','breast30','diabetes10']:
        for kind in ['cs_linear','cs_nonlinear']:add(key,kind,[.35,1.5])
    add('Sites','pooled_corr',['six','first','other'])
    return tasks
@lru_cache(None)
def getX(key):
    d={'digits40':(load_digits,40),'breast30':(load_breast_cancer,30),'diabetes10':(load_diabetes,10)}
    func,p=d[key];raw=func().data;raw=raw[:,raw.std(0)>1e-8][:,:p]
    return (raw-raw.mean(0))/(raw.std(0)+1e-8)
def hist_draw(task,rep):
    part,key,m,v=task
    seed=2451+7919*rep
    rng=np.random.default_rng(seed);n=200
    if key in ab.cases:
        X,_,_=ab.dgp(key,delta=float(v),v=float(v),seed=seed)
        if key in ('B3','B6'):
            S=np.arange(20)
            if m=='plus20':
                X=np.column_stack([X,np.random.default_rng(seed+9011).normal(size=X.shape)])
        else:S=np.array([0 if key in ('B1','B4') else 5])
    elif key=='Registry':
        (A,_),(B,_)=generate(m,n=n,seed=seed,gamma=float(v)).split();X=np.vstack([A,B])
        S=np.array(SUP[m]) if isinstance(SUP[m],list) else np.arange(SUP[m])
    elif key=='PairCorr':
        x,y,arms=extra_ab.make('corr',seed,2*n,n);X=np.vstack([x[:n],arms[m+'_r'+v][0]])
        S=np.arange(4,20) if m=='nuisance' else np.arange(4)
    elif key=='Direction':
        p=int(m[2:]);x,_,arms=extra_ab._direction(rng,2*n,n,p=p)
        X=np.vstack([x[:n],arms['no_cd_'+v+'_d0'][0]]);S=np.arange(8)
    elif key=='TimeSeries':
        x,_,arms=extra_ab.make('ts',seed,1200,200)
        X=np.vstack([x[-400:-200],arms['X_mean'][0]]);S=np.arange(3,6)
    elif key=='Legacy':
        if m=='linear':X=legacy.generate_covariate_shift_dgp(n=n*2,gamma=float(v),rho=.1,seed=seed)[0]
        else:X=legacy.generate_nonlinear_covariate_shift_dgp(float(v),.3,n_per_domain=n,seed=seed)[0]
        S=np.arange(4)
    elif key=='MixedOrder':
        a,b,truth=higher(n=n,seed=seed);X=np.vstack([a,b]);S=np.arange(7)
    elif key=='Switch':
        X=rng.normal(size=(2*n,int(v)));S=np.arange(5,9);X[n:,S]*=np.sqrt(1.6)
    elif key=='FSDS10':
        X=rng.normal(size=(2*n,10));X[:,6]=.8*X[:,1]+.6*X[:,6];X[n:,0]+=float(v);S=np.array([0])
    elif key=='DRcontrol':
        X=rng.normal(size=(2*n,6));S=np.arange(2);X[n:,S]+=float(v)
    elif key=='Sites':
        sites=[_ci_site(seed,i,'correlation',n//2) for i in range(6)]
        use=sites if v=='six' else [sites[0 if v=='first' else 3]]
        X=np.vstack([np.vstack([s[j] for s in use]) for j in (0,1)])
        S=np.arange(2 if v=='other' else 4)
    else:
        if key.startswith('AR'):
            rho=.3 if key=='AR03' else .7;X=rng.normal(size=(2*n,40))
            for j in range(1,40):X[:,j]=rho*X[:,j-1]+np.sqrt(1-rho*rho)*X[:,j]
        else:
            z=getX(key);X=z[rng.permutation(len(z))[:2*n]].copy()
        p=X.shape[1];S=rng.permutation(p)[:min(8,max(3,p//5))]
        a,_,b,_=plant(m,X[:n],np.zeros(n),X[n:],np.zeros(n),S,float(v),rng)
        X=np.vstack([a,b])
    return np.ascontiguousarray(X,dtype='f'),S,seed
