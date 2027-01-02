"""Use sklearn 1.8 tree builders without the repeated Python estimator checks.
For finite dense float32 inputs, a balanced binary stack and the FSDS defaults only.
"""
import numpy as np
from sklearn.tree import _criterion,_splitter,_tree
from types import SimpleNamespace
def fast(X,seed,T,et=False):
    n,p=X.shape
    assert X.dtype==np.float32 and X.flags.c_contiguous and n%2==0 and np.isfinite(X).all()
    w=np.repeat([0.,1.],n//2).reshape(-1,1)
    leaf=max(1,round(np.sqrt(n)/2));mtry=max(1,int(np.sqrt(p)))
    indices=[];tree_list=[]
    K=np.array([2],dtype=np.intp)
    rnd=np.random.RandomState(seed)
    A=_splitter.RandomSplitter if et else _splitter.BestSplitter
    r=np.random.RandomState(1)
    for val in rnd.randint(np.iinfo(np.int32).max,size=T):
        if not et:
            r.seed(int(val))
            ix=r.randint(n,size=n,dtype=np.int32)
            wt=np.bincount(ix,minlength=n).astype('d')
            indices.append(ix)
        else:wt=None
        r.seed(int(val))
        splitter=A(_criterion.Gini(1,K),mtry,leaf,0.,r,None)
        tr=_tree.Tree(p,K,1)
        builder=_tree.DepthFirstTreeBuilder(splitter,2*leaf,leaf,0.,2147483647,0.)
        builder.build(tr,X,w,wt,None)
        tree_list.append(SimpleNamespace(tree_=tr))
    return SimpleNamespace(estimators_=tree_list,estimators_samples_=indices)
def mdi(trees):
    a=[z.tree_.compute_feature_importances() for z in trees if z.tree_.node_count>1]
    if not a:return np.zeros(trees[0].tree_.n_features)
    v=np.mean(a,axis=0);return v/v.sum()
if __name__=='__main__':
    from engine import *
    import time
    for task in [task_list('bridge')[0],task_list('pools')[0],task_list('pools')[-1],task_list('pools')[80],task_list('uhd')[0]]:
        X,S,seed,*rest=data(task,0)
        for et in (False,True):
            N=len(X);T=40
            m=ExtraTreesClassifier(n_estimators=T,min_samples_leaf=round(np.sqrt(N)/2),random_state=seed) if et else None
            y=np.repeat([0.,1.],N//2)
            t=time.time()
            d=m.fit(X,y) if et else ModelVIMPRegistry(ntree=T,nthread=1).make_rf_classifier().fit(X,y,seed)
            a=time.time()-t
            t=time.time();f=fast(X,seed,T,et);b=time.time()-t
            err=max(abs(d.feature_importances_-mdi(f.estimators_)))
            for l,u in zip(d.estimators_,f.estimators_):
                for name in ['feature','threshold','value','n_node_samples']:
                    assert np.array_equal(getattr(l.tree_,name),getattr(u.tree_,name))
            assert err<1e-12
            print(task[:2],et,round(a,3),round(b,3),err,flush=True)
