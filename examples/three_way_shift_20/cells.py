import numpy as np
from sklearn.base import BaseEstimator
class Cells(BaseEstimator):
    """Saturated lookup for binary features. Empty groups use the global training mean."""
    def keys(self,X):
        return (X @ self.weights).astype(int)
    def fit(self,X,y):
        self.weights = 2.**np.arange(X.shape[1])
        k = self.keys(X)
        n = np.bincount(k,minlength=2**X.shape[1])
        self.val = np.divide(np.bincount(k,y,minlength=len(n)),n,out=np.full(len(n),y.mean()),where=n>0)
        return self
    def predict(self,X):
        return self.val[self.keys(X)]
    def predict_proba(self,X):
        p=self.predict(X)
        return np.column_stack([1-p,p])

