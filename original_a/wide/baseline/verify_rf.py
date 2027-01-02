from rf import *
from rf_source import _brier_risk
from scipy.stats import ks_2samp
def test():
    errors=[]
    for seed,n,p,sparse in [(29,39,8,False),(99,75,13,True),(337,50,6,False)]:
        gen=np.random.default_rng(seed)
        X=gen.standard_normal((2*n,p)).astype('f')
        X[n:,0]+=.8
        if sparse: X[X<1]=0
        y=np.repeat([0.,1.],n)
        model=ModelVIMPRegistry(ntree=150).make_rf_classifier().fit(X,y,seed)
        perms=np.column_stack([gen.permutation(2*n) for _ in range(4)]).astype('i')
        v,pred=calc(X,y,model,perms)
        mask=[np.flatnonzero(np.bincount(ix,minlength=2*n)==0) for ix in model.estimators_samples_]
        def manual(Z):
            prob=np.zeros((2*n,2));c=np.zeros(2*n)
            for tr,ix in zip(model.estimators_,mask):
                prob[ix]+=tr.predict_proba(Z[ix]);c[ix]+=1
            return prob/c[:,None]
        base=manual(X);risk=_brier_risk(y,base,2)
        assert np.allclose(base[:,1],pred,atol=1e-13,rtol=0)
        assert np.allclose(marginal(X)['KS'],[ks_2samp(a,b,method='asymp').statistic for a,b in zip(X[:n].T,X[n:].T)])
        for j in range(p):
            delta=[]
            for donor in perms.T:
                Z=X.copy();Z[:,j]=X[donor,j]
                delta.append(_brier_risk(y,manual(Z),2)-risk)
            errors.append(abs(v[j]-np.mean(delta)))
    print('RF strict OOB, compared',len(errors),'features. Max difference',max(errors))
    assert max(errors)<1e-12
if __name__=='__main__':
    test()
