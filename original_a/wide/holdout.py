"""Domain holdout Brier importances. Model settings from FSDS python/domain_classifier.py.
The branch labeled 'condperm' in that source shuffles held-out values without conditioning.
"""
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from fastlabel import fast
from scipy.special import expit
import numpy as np
def holdout(X,seed,mode):
    p=X.shape[1];W=np.repeat([0,1],len(X)//2)
    a,b,w,y=train_test_split(X,W,stratify=W,random_state=seed,test_size=.3)
    def trees(a,w,T,s):
        return [z.tree_ for z in fast(a,s,T,labels=w).estimators_]
    def probs(t,b):
        return t.predict(b)[:,1]
    def risk(h):
        return ((h-y)**2).mean()
    if mode=='loco':
        T=100 if p<=60 else (40 if p<=1000 else 12)
        def rf(a,b,s):
            ts=trees(a,w,T,s)
            return risk(np.mean([probs(t,b) for t in ts],axis=0))
        base=rf(a,b,seed)
        out=np.zeros(p);ac=a[:,1:].copy();bc=b[:,1:].copy()
        for j in range(p):
            if j:
                ac[:,j-1]=a[:,j-1];bc[:,j-1]=b[:,j-1]
            out[j]=rf(ac,bc,seed+j)-base
        return {'RF-LOCO':out}
    import xgboost as xgb
    ans={};n=len(y);R=10
    g=np.random.default_rng(seed)
    idx=g.random((p,R,n)).argsort(axis=2)
    def values(j):return b[idx[j],j]
    ts=trees(a,w,150,seed)
    pre=np.stack([probs(t,b) for t in ts]);full=pre.mean(0);base=risk(full)
    use={}
    for q,t in enumerate(ts):
        for j in set(t.feature[t.feature>=0]):use.setdefault(int(j),[]).append(q)
    out=np.zeros(p);Z=np.tile(b,(R,1))
    for j,ids in use.items():
        Z[:,j]=values(j).ravel()
        v=sum(probs(ts[q],Z) for q in ids).reshape(R,n)
        out[j]=risk(full+(v-pre[ids].sum(0))/len(ts))-base
        Z[:,j]=np.tile(b[:,j],R)
    ans['RF-perm']=out
    params=dict(max_depth=5,gamma=.075,eta=.075,objective='binary:logistic',nthread=1,eval_metric='logloss',seed=int(seed)%1024)
    booster=xgb.train(params,xgb.DMatrix(a,label=w),num_boost_round=150)
    out=np.zeros(p);base=risk(booster.inplace_predict(b))
    for var in booster.get_score(importance_type='weight'):
        j=int(var[1:]);Z[:,j]=values(j).ravel()
        out[j]=risk(booster.inplace_predict(Z).reshape(R,n))-base
        Z[:,j]=np.tile(b[:,j],R)
    ans['XGB-perm']=out
    norm=StandardScaler().fit(a.astype(float))
    a=norm.transform(a.astype(float));b=norm.transform(b.astype(float))
    net=MLPClassifier(hidden_layer_sizes=(7,),max_iter=500,alpha=1e-5,early_stopping=True,random_state=seed).fit(a,w)
    lin=LogisticRegression(max_iter=500,random_state=seed).fit(a,w)
    x=b@net.coefs_[0]+net.intercepts_[0];l=lin.decision_function(b)
    def readout(h):return expit((np.maximum(h,0.)@net.coefs_[1]).squeeze(-1)+net.intercepts_[1][0])
    init=risk(readout(x));init_l=risk(expit(l));o=np.zeros(p);q=np.zeros(p)
    for j in range(0,p,256):
        k=min(j+256,p);d=b[idx[j:k],np.arange(j,k)[:,None,None]]-b[:,j:k].T[:,None,:]
        o[j:k]=((readout(x+d[...,None]*net.coefs_[0][j:k,None,None,:])-y)**2).mean((1,2))-init
        q[j:k]=((expit(l+d*lin.coef_[0,j:k,None,None])-y)**2).mean((1,2))-init_l
    ans['MLP-perm']=o;ans['Logit-perm']=q
    return ans
