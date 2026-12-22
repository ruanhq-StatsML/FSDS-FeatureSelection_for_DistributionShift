#CFPerm VIMP:
import numpy as np
import pandas as pd
import shap
from dataclasses import dataclass
from sklearn.datasets import make_classification, make_regression
from sklearn.preprocessing import StandardScaler, FunctionTransformer, PolynomialFeatures
from sklearn.utils import check_random_state
from sklearn.model_selection import KFold
from sklearn.metrics import log_loss, roc_auc_score, mean_squared_error, mean_absolute_error
from sklearn.linear_model import LassoCV
from scipy.special import expit
from sklearn.utils import resample
from copy import deepcopy
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
import statsmodels.api as sm
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.kernel_approximation import RBFSampler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neural_network import MLPRegressor
from model_registry_class import ModelRegistry
from permuCATE_vimp import *
from LOCO_vimp_r_risk import *
from grf_vimp_causalForest import *
from utils import _as_1d

@dataclass
class CFPermResult:
    feature_names: list
    imp_observed: pd.Series
    p_values: pd.Series
    q1_upper: pd.Series
    threshold: float
    rejected_feature_indice: list
    perm_imp: np.ndarray
    method: str

'''
model_factory = ModelRegistry(
ntree = 150, ridge_alpha = 0.25,
nthread = 1, maxit = 500,
max_depth = 5, gamma = 0.25,
eta = 0.15, mlp_hidden_size = 4,
mlp_decay = 1e-4, mlp_max_iter = 500
)
model_registry = model_factory.as_r_style_dict()
'''

'''
Hypothesis Testing for Distribution Shift via Variable Importance:
- X:               Covariates array - (n_exist + n_new, p)
- Y:               Responses - (n_exist + n_new, )
- W:               Treatment(Batch) Assignment - (n_exist + n_new, )
- seed:            Random State Seeds
- n_perm:          Number of permutations in the variable importance
- n_perm_cate:     Number of permutations for the conditional permutation variable importance
- n_split:         Number of splits for the cross-fitting procedure
- clip_e:          Clipping value for the propensity score
- alpha:           Significance Level for the test
- model_m(str):    Outcome Model
- model_e(str):    Propensity Score Model
- model_tau(str):  Model for treatment effect
- model_nu(str):   Model for the fitting covariates in X
Returns the cross-fitted value (m_hat, e_hat) evaluated on the whole data
as well as the fitted outcome model and propensity score models.
'''

'''
#Testing 
rng = np.random.default_rng(2023)
n = 400
p = 16
X = rng.normal(size = (n, p))
Y = 10.0 * X[:, 0] + 2.0 * X[:, 1] + 1.0 * X[:, 2] + rng.normal(scale = 1.0, size = n)
W = rng.binomial(1, 0.5, size = n)
cfperm_feature_pvals(X, Y, W, n_perm = 30, 
    level_feature = 1.0, level_across_feature = 1.0, vimp = 'grf')
cfperm_feature_pvals(X, Y, W, n_perm = 30, 
    level_feature = 1.0, level_across_feature = 1.0, vimp = 'loco')
cfperm_feature_pvals(X, Y, W, n_perm = 2, 
    level_feature = 1.0, level_across_feature = 1.0, vimp = 'permucate')

#cfperm_feature_pvals(X, Y, W, n_perm = 30, vimp = 'grf')
#cfperm_feature_pvals(X, Y, W, level_feature = 0.99, level_across_feature = 0.95, vimp = 'loco')
#cfperm_feature_pvals(X, Y, W, level_feature = 0.99, level_across_feature = 0.95, vimp = 'permucate', n_perm_cate = 25)
#cfperm_feature_pvals(X, Y, W, level_feature = 1.0, level_across_feature = 0.95, vimp = 'permucate', n_perm_cate = 25)
'''



'''
Alternative procedure for the CFPerm:
Leveraging the Convex Hull of the individual dimensional VIMP for the next round of the iteration
vec: the weights, by defaults np.ones(p) the weights for the 
'''

def cfperm_feature_pvals_with_alter(
    X: np.ndarray,
    Y: np.ndarray,
    W: np.ndarray, 
    vec: np.ndarray,
    vimp: str = 'loco',
    seed: int = 0,
    n_perm: int = 200,
    n_perm_cate: int = 50,
    n_splits: int = 5,
    top_k: int = 1,
    level_feature: float = 0.95,
    level_across_feature: float = 0.99,
    clip_e: float = 0.01,
    clip_wtilde: float = 1e-3,
    nominal_level: float = 0.05,
    model_m: str = 'rf_regressor',
    model_e: str = 'rf_classifier',
    model_tau: str = 'rf_regressor',
    model_nu: str = 'rf_regressor',
    model_nu_binaryclassifier: str = 'logistic_classifier',
    model_nu_multiclassifier: str = 'multinomial_classifier',
    n_estimators: int = 120
):
    rng = np.random.default_rng(seed)
    X = np.asarray(X)
    Y = _as_1d(Y)
    W = _as_1d(W).astype(int)
    n, p = X.shape        
    if vimp == 'permucate':
        imp = permuCATE_vimp(X, Y, W, MODEL_REGISTRY, model_m, model_e, model_tau, model_nu, n_perm = n_perm_cate)
    elif vimp == 'loco':
        imp = vimp_loco_r_risk(X, Y, W, MODEL_REGISTRY, model_m, model_e)
    elif vimp == 'grf':
        imp = cf_variable_importance(X, Y, W, model_psm = 'logistic', model_outcome = 'rf',
            n_estimators = n_estimators)
    else:
        raise ValueError("Wrong Value, please return the appropriate version here!")
    #Permute the refit the variable importance:
    perm_imp = np.zeros((p, n_perm), dtype = float)
    for b in range(n_perm):
        W_b = rng.permutation(W)
        if vimp == 'permucate':
            perm_imp[:, b] = permuCATE_vimp(X, Y, W, MODEL_REGISTRY, model_m, model_e, model_tau, model_nu, n_perm = n_perm_cate)
        elif vimp == 'loco':
            perm_imp[:, b] = vimp_loco_r_risk(X, Y, W, MODEL_REGISTRY, model_m, model_e)
        elif vimp == 'grf':
            perm_imp[:, b] = cf_variable_importance(X, Y, W, model_psm = 'logistic', model_outcome = 'rf',
                n_estimators = n_estimators)
        else:
            raise ValueError('Wrong Value, Please Return the Appropriate Version Here!')
    feature_specific_pval = (1 + np.sum(perm_imp >= imp[:, None], axis = 1))/(1 + n_perm)
    q1_upper = np.quantile(perm_imp, q = level_feature, axis = 1)
    threshold = float(np.quantile(q1_upper, q = level_across_feature))
    rejected_feature = [j for j in range(p) if imp[j] > threshold]
    rejected = int(len(rejected_feature) >= top_k)
    perm_sum = np.abs(perm_imp).sum(axis = 0)
    obs_sum = np.abs(imp).sum()
    p_sum = (1 + np.sum(perm_sum >= obs_sum))/(n_perm + 1)
    rej_sum = int(p_sum < nominal_level)
    perm_max = np.abs(perm_imp).max(axis = 0)
    obs_max = np.max(imp)
    p_max = (1 + np.sum(perm_max >= obs_max))/(n_perm + 1)
    rej_sum = (p_sum <= nominal_level)
    rej_max = (p_max <= nominal_level)
    rej_alter = min(p_sum, p_max) <=  nominal_level
    rej_whole = (rej_alter and rejected)
    return {
      'rejected': rejected,
      'rejected_feature': rejected_feature,
      'feature_specific_pval': feature_specific_pval,
      'threshold': threshold,
      'imp': imp,
      'perm_imp': perm_imp,
      'rej_sum': rej_sum,
      'rej_max': rej_max,
      'rej_alter': rej_alter,
      'rej_whole': rej_whole
    }

'''
Large Grid for the combinations:

'''








