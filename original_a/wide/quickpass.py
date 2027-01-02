"""Bypass repeated estimator wrappers, preserving sklearn bootstrap, trees and probabilities."""
from cross import *
class DenseRF(RandomForestClassifier):
    def fit(self,X,y,sample_weight=None):
        assert sample_weight is None
        if self.class_weight is not None:assert self.class_weight=='balanced' and np.mean(y)==.5
        arr=np.ascontiguousarray(X,'f')
        self.estimators_=ft(arr,self.random_state,self.n_estimators,labels=y,depth=self.max_depth,minleaf=self.min_samples_leaf).estimators_
        self.classes_=np.array([0,1]);self.n_features_in_=arr.shape[1];self.n_classes_=2
        self.s=mdi(self.estimators_)
        return self
    def predict_proba(self,X):
        b=np.ascontiguousarray(X,'f')
        return np.mean([z.tree_.predict(b) for z in self.estimators_],axis=0)
    def predict(self,X):return self.predict_proba(X).argmax(1)
    @property
    def feature_importances_(self):return self.s
def switch(f):
    import cross
    cross.RandomForestClassifier=fb.RandomForestClassifier=f
if __name__=='__main__':
    if 'test' in sys.argv:
        for pair in [('pools','Pancreas'),('pools','Ail'),('pools','ACS_CO_AZ')]:
            X,S,seed,_,_=make(pair,'sparse')
            for mode in ['boruta','datafix']:
                switch(RandomForestClassifier);a=aux(X,S,seed,mode)
                switch(DenseRF);b=aux(X,S,seed,mode)
                for key in a:
                    print(pair,mode,max(abs(a[key]-b[key])),flush=True)
                    np.testing.assert_allclose(a[key],b[key],rtol=1e-10,atol=1e-10)
    else:
        switch(DenseRF)
        L=items(sys.argv[1].split(','));L=[x for x in L if not outfile(*x).exists()]
        if 'small' in sys.argv:L=sorted(L,key=lambda x:array(*x[0]).shape[1])
        if 'reverse' in sys.argv:L=L[::-1]
        print('Pending',len(L),flush=True)
        with mp.Pool(int(sys.argv[2])) as pool:
            for _ in pool.imap_unordered(run,L):pass
