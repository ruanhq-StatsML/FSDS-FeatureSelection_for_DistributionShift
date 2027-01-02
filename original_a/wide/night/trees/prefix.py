# Copied from wide/fastforest.py. Yield identical forests at the requested prefix sizes.
"""Use sklearn 1.8 tree builders without the repeated Python estimator checks.
For finite dense float32 inputs, a balanced binary stack and the FSDS defaults only.
"""
import numpy as np
from sklearn.tree import _criterion,_splitter,_tree
from types import SimpleNamespace
def prefixes(X,seed,budgets,et=False):
    T=max(budgets)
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
        if len(tree_list) in budgets:
            yield len(tree_list),SimpleNamespace(estimators_=tree_list.copy(),estimators_samples_=indices.copy())
