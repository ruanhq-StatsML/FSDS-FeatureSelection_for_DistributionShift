"""Verbatim selected definitions from ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift,
python/domain_classifier.py (Git blob e92bc106401a234b85db7a17e4a107edaf9ce2bb).
Only the binary RF adapter and its dependencies are imported. Unused adapters omitted.
"""
from dataclasses import dataclass
from typing import Callable,Any
import numpy as np
from sklearn.ensemble import RandomForestClassifier
#Model Registry Class:
FitFn = Callable[..., Any]
PredictFn = Callable[..., np.ndarray]

#The model adapter class:
@dataclass(frozen = True)
class ModelAdapter:
    """ 
    The model adapter contract aligned with: name, fit, predict,
    For the entire model factory, return {'name', 'fit', 'predict'} enhanced together here.
    """
    name: str
    fit: FitFn
    predict: PredictFn


def _as_2d_float(X):
    X = np.asarray(X, dtype = np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return X


class ModelVIMPRegistry:
    """
    A factory class that registers and instantiates various classification models.
    Currently supports:
        - Random Forest (binary / multi-class)
        - XGBoost (binary / multi-class)
        - Logistic Regression (binary)
        - MLP Classifier (sklearn)
        - Custom domain classifier (PyTorch-based simple NN)
    All models are wrapped with a ModelAdapter to unify the fit/predict interface.
    """
    def __init__(
        self,
        ntree=150,                     # Number of trees for RF / XGBoost
        ridge_alpha=0.25,              # (Reserved, currently unused)
        nthread=1,                     # Number of threads for parallel computing
        maxit=200,                     # Max iterations for logistic regression
        max_depth=5,                   # Max depth for XGBoost trees
        gamma=0.05,                    # Minimum loss reduction for XGBoost leaf split
        eta=0.1,                       # XGBoost learning rate
        mlp_hidden_size=7,             # Number of neurons in the MLP hidden layer
        mlp_decay=1e-5,                # MLP regularization parameter (alpha)
        mlp_max_iter=500,              # MLP maximum number of iterations
        mlp_trace=False,               # (Reserved, currently unused)
        mlp_max_coef_reg=10000,        # (Reserved, currently unused)
        mlp_max_coef_clf=10000,        # (Reserved, currently unused)
        warn_xgb_labels=True,          # (Reserved, currently unused)
        positive_class=1,              # The positive class label for binary classification
        activation='relu'):            # Activation function for MLP):
        # Store parameters as instance attributes with proper type casting
        self.ntree = int(ntree)
        self.positive_class = positive_class
        self.ridge_alpha = float(ridge_alpha)
        self.nthread = int(nthread)
        self.maxit = int(maxit)
        self.max_depth = int(max_depth)
        self.gamma = float(gamma)
        self.eta = float(eta)
        self.mlp_hidden_size = int(mlp_hidden_size)
        self.mlp_decay = float(mlp_decay)
        self.mlp_max_iter = int(mlp_max_iter)
        self.warn_xgb_labels = bool(warn_xgb_labels)
        self.ridge_alpha = float(ridge_alpha) # Redundant assignment, kept for compatibility
        self.activation = activation
        self.mlp_max_coef_reg = float(mlp_max_coef_reg)
        self.mlp_max_coef_clf = float(mlp_max_coef_clf)
    def make_rf_classifier(self):
        def fit(X, Y, seed):
            Xa = np.asarray(X, dtype = float)
            Ya = np.asarray(Y, dtype = int).ravel()
            n, p = Xa.shape
            return RandomForestClassifier(
                n_estimators = int(self.ntree),
                max_features = 'sqrt',
                min_samples_leaf = round(np.sqrt(n)/2),
                random_state = seed,
                n_jobs = (self.nthread if self.nthread > 1 else None)
            ).fit(Xa, Ya)
        def predict(fit_obj, X_new):
            probs = np.asarray(
                fit_obj.predict_proba(_as_2d_float(X_new)),
                dtype = float
            )
            return probs
        return ModelAdapter(name = 'rf_classifier',
            fit = fit, predict = predict)
    # ---------- Random Forest Multi-class Classifier ----------
def _brier_risk(Y_true, probs, n_classes):
    Y_true = np.asarray(Y_true, dtype=int).ravel()
    probs = np.asarray(probs, dtype=float)
    if probs.ndim == 1:
        probs = probs.reshape(-1, 1)
    n = len(Y_true)
    onehot = np.zeros((n, n_classes), dtype=np.float64)
    onehot[np.arange(n), Y_true] = 1.0
    if probs.shape[1] == 1 and n_classes == 2:
        probs = np.column_stack([1.0 - probs[:, 0], probs[:, 0]])
    return float(np.mean((probs - onehot) ** 2))
