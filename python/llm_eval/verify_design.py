"""Tiny exact finite-pool checks; run with python verify_design.py."""
import numpy as np
from active_path import probabilities, audit_path
from estimator_ablation import lure_from_log, lure_design_variance

f=np.array([.1,.7,.4,.8]); y=np.array([0.,1.,1.,0.]); r=y-f; w=np.array([.1,.3,.5,.2]); N=len(y)
expect=0.; actual_var=0.; predicted_var=0.
for i,p in enumerate(probabilities(w)):
    z1=f.mean()+r[i]/(N*p); R=np.delete(np.arange(N),i)
    for j,q in zip(R,probabilities(w[R])):
        z2=f.mean()+(r[i]+r[j]/q)/N; mass=p*q; est=(z1+z2)/2
        expect+=mass*est; actual_var+=mass*(est-y.mean())**2
        v1=(np.sum(r*r/probabilities(w))-r.sum()**2)/N**2
        v2=(np.sum(r[R]**2/probabilities(w[R]))-r[R].sum()**2)/N**2
        predicted_var+=mass*(v1+v2)/4
assert np.isclose(expect,y.mean()) and np.isclose(actual_var,predicted_var)
print('Exact bias and martingale variance checks passed.')
for _ in range(25):
    weights=np.random.default_rng(_).uniform(size=25)**8; p=probabilities(weights)
    assert np.isclose(p.sum(),1) and np.all(p>=.25/len(p)-1e-12)
a=audit_path(f,w,lambda i:y[i],4,np.random.default_rng(7))
b=audit_path(f,w,lambda i:y[i],4,np.random.default_rng(7),offline_gold=y)
assert np.array_equal(a['index'],b['index']) and np.allclose(a['estimate'],b['estimate'])
assert len(set(a['index']))==4 and (b['local_gap']>=0).all()
print('Exploration floor, unique draws and offline-diagnostic isolation passed.')

Lmean=Lvar=0.
for i,p in enumerate(probabilities(w)):
    R=np.delete(np.arange(N),i)
    for j,q in zip(R,probabilities(w[R])):
        L=lure_from_log(f.mean(),r[[i,j]],[p,q],N)[-1]
        Lmean+=p*q*L;Lvar+=p*q*(L-y.mean())**2
v1=(np.sum(r*r/probabilities(w))-r.sum()**2)/N**2
assert np.isclose(Lmean,y.mean()) and np.isclose(Lvar,lure_design_variance([v1,actual_var],N)[-1])
uniform=np.arange(N,0,-1,dtype=float);assert np.allclose(lure_from_log(f.mean(),r,1/uniform,N),f.mean()+np.cumsum(r)/np.arange(1,N+1))
assert np.isclose(lure_from_log(f.mean(),r,1/uniform,N)[-1],y.mean())
print('LURE identity, variance, uniform reduction and census endpoint passed.')

from fsds_scores import domain_scores, historical_po_score, pseudo_outcome, po_risk, _witness_loco
rng=np.random.default_rng(11); A=rng.normal(size=(30,1));B=rng.normal(2,size=(30,1));Z=np.vstack([A,B]);A0=A.copy();B0=B.copy()
w,l,v,mmd=_witness_loco(A,B,Z)
assert np.isclose(w[len(A):].mean()-w[:len(A)].mean(),mmd)
assert np.isclose(v[0],mmd) and np.allclose(l,w) and np.array_equal(A,A0) and np.array_equal(B,B0)
d=domain_scores(A,B,seed=11,ntree=10,max_n=20)
assert all(d[k].shape==(len(B),) and np.isfinite(d[k]).all() for k in ['rf','mmd','mmd_loco'])
assert np.all((d['rf']>=0)&(d['rf']<=1)) and np.isclose(d['rf_vimp'].sum(),1)
T=np.array([0,1,0,1]);Y=np.array([.1,.8,.2,.6]);mu0=np.full(4,.2);mu1=np.full(4,.7);e=np.full(4,.5)
old=mu1-mu0+(Y-np.where(T==1,mu1,mu0))*(T-e)/(e*(1-e))
assert np.allclose(pseudo_outcome(Y,T,mu0,mu1,e),old) and np.isclose(po_risk(np.zeros(4),Y,T,mu0,mu1,e),np.mean(old**2))
po=historical_po_score(A,np.zeros(len(A)),B,np.ones(len(B)),Z,ntree=10)
assert np.allclose(po['po'],1.) and po['po_available']==1.
no=historical_po_score(A,np.zeros(len(A)),None,None,Z,ntree=10)
assert no['po_available']==0 and np.all(no['po']==0)
print('FSDS score shapes, MMD/witness identity, input immutability, PO identity and missing history passed.')
