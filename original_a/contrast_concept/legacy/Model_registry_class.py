"""Component models for the meta-learner. Entries expose name, fit and predict."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import brentq, minimize
from scipy.special import expit, logsumexp, softmax
from scipy.stats import norm
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import (Lasso, LassoCV, LinearRegression, LogisticRegression,
                                  LogisticRegressionCV, PoissonRegressor, Ridge)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import OneHotEncoder


def _rng_seed(seed):
    return None if seed is None else int(seed)

def _as_1d(y):
    return np.asarray(y, dtype = float).ravel()

def _as_1d_float(y):
    return _as_1d(y)

def _as_2d(X):
    Xa = np.asarray(X, dtype = float)
    if Xa.ndim == 1:
        return Xa.reshape(-1, 1) #(n, ) -> (n, 1)
    return Xa

def infer_feature_type(X):
    frame = pd.DataFrame(X)
    kinds = []
    for dtype, levels in zip(frame.dtypes, frame.nunique()):
        if levels == 2:
            kinds.append('binary')
        elif levels <= 5 or not pd.api.types.is_numeric_dtype(dtype):
            kinds.append('categorical')
        else:
            kinds.append('continuous')
    return kinds


def _as_2d_float(X):
    return _as_2d(X)

def _standardize_cols(X):
    cen = np.mean(X, axis = 0)
    sc = np.std(X, axis = 0, ddof = 0)
    sc = np.where(sc <= 1e-12, 1.0, sc)
    return (X - cen)/sc, cen, sc

FitFn = Callable[..., Any]
PredictFn = Callable[..., np.ndarray]

@dataclass(frozen = True)
class ModelAdapter:
    """
    The model adapter contract aligned with: name, fit, predict.
    """
    name: str
    fit: FitFn
    predict: PredictFn


@dataclass
class _DebiasedLassoFit:
    intercept_: float
    coef_: np.ndarray
    lasso_coef_: np.ndarray
    se_: np.ndarray
    t_stat_: np.ndarray
    p_value_: np.ndarray
    sigma_hat_: float
    transformer_: Any
    feature_names_: np.ndarray
    lasso_intercept_: float
    input_names_: Any

    def conf_int(self, level = 0.95):
        """Pointwise normal intervals for the encoded slopes."""
        if not 0 < level < 1:
            raise ValueError('level must lie between 0 and 1.')
        half = norm.ppf((1 + level)/2) * self.se_
        return np.column_stack([self.coef_ - half, self.coef_ + half])


def _encode(X):
    """Fit the training encoder once and keep the encoded column order."""
    frame = pd.DataFrame(X)
    if frame.columns.has_duplicates or frame.isna().any().any():
        raise ValueError('Use distinct columns and complete training data.')
    names = np.asarray(frame.columns, dtype = str)
    kinds = infer_feature_type(frame)
    cols = [j for j, kind in enumerate(kinds) if kind != 'continuous']
    if not cols:
        return _as_2d(X), None, names
    encoder = OneHotEncoder(drop = 'first', handle_unknown = 'ignore', sparse_output = False)
    ct = make_column_transformer((encoder, cols), remainder = 'passthrough',
                                 verbose_feature_names_out = False)
    values = ct.fit_transform(frame.to_numpy())
    if values.shape[1] == 0:
        raise ValueError('At least one feature must vary.')
    return _as_2d(values), ct, ct.get_feature_names_out(names)


def _linear_predictor(fit_obj, X_new, *, debiased = True):
    if fit_obj.input_names_ is not None and isinstance(X_new, pd.DataFrame):
        X_new = X_new.loc[:, fit_obj.input_names_]
    X = np.asarray(X_new)
    if X.ndim == 1:
        X = X[:, None]
    if fit_obj.transformer_ is not None:
        X = fit_obj.transformer_.transform(X)
    X = _as_2d(X)
    if debiased:
        return fit_obj.intercept_ + X @ fit_obj.coef_
    return fit_obj.lasso_intercept_ + X @ fit_obj.lasso_coef_


def _poisson_pilot(X, y, alpha, penalty, max_iter):
    """Use native Poisson L1 when available. Keep L2 as an explicit comparison."""
    if penalty not in ('l1', 'l2'):
        raise ValueError("poisson_penalty must be 'l1' or 'l2'.")
    model = PoissonRegressor(alpha = alpha, max_iter = max_iter, tol = 1e-7)
    if penalty == 'l2' or 'l1_ratio' in model.get_params():
        if penalty == 'l1':
            model.set_params(l1_ratio = 1.)
        model.fit(X, y)
        return model.intercept_, model.coef_

    # sklearn < 1.10. Profile out the intercept and write beta = b_pos - b_neg.
    def loss(b):
        pos, neg = np.split(b, 2)
        eta = X @ (pos - neg)
        value = y.mean() * logsumexp(eta) - y @ eta / len(y) + alpha * b.sum()
        grad = X.T @ (y.sum() * softmax(eta) - y) / len(y)
        return value, np.r_[grad, -grad] + alpha

    b0 = np.zeros(2 * X.shape[1])
    opt = minimize(loss, b0, method = 'L-BFGS-B', jac = True, bounds = [(0, None)] * len(b0),
                   options = dict(maxiter = max_iter, ftol = 1e-12, gtol = 1e-7))
    if not opt.success:
        raise RuntimeError(opt.message)
    beta = np.subtract(*np.split(opt.x, 2))
    return np.log(y.sum()) - logsumexp(X @ beta), beta


class ModelRegistry:
    """Register component models with a common fit(X, y, seed) and predict(fit_obj, X_new).

    Debiased adapters return corrected predictions by default. Pass debiased = False
    to predict with the original fit. The intervals describe encoded slopes only.
    """
    def __init__(
        self, *,
        ntree = 150,
        ridge_alpha = 0.2,
        logistic_C = 1.0,
        lasso_alpha = 0.2,
        nthread = 1,
        maxit = 200,
        max_depth = 5,
        gamma = 0.25,
        eta = 0.15,
        n_alphas = np.logspace(-2, 2, 21),
        mlp_hidden_size = 7,
        mlp_decay = 1e-5,
        mlp_max_iter = 500,
        mlp_trace = False,
        mlp_max_coef_reg = 10000,
        mlp_max_coef_clf = 10000,
        warn_xgb_labels = True,
        positive_class = 1,
        nodewise_alpha = 0.1,
        poisson_penalty = 'l1',
        activation = 'relu',
        device = 'cpu'
    ):
        self.ntree = int(ntree)
        self.positive_class = positive_class
        self.ridge_alpha = float(ridge_alpha)
        self.logistic_C = float(logistic_C)
        self.nthread = int(nthread)
        self.maxit = int(maxit)
        self.max_depth = int(max_depth)
        self.gamma = float(gamma)
        self.lasso_alpha = None if lasso_alpha is None else float(lasso_alpha)
        if self.lasso_alpha is not None and not 0 < self.lasso_alpha < np.inf:
            raise ValueError('lasso_alpha must be positive or None.')
        self.eta = float(eta)
        self.mlp_hidden_size = int(mlp_hidden_size)
        self.mlp_decay = float(mlp_decay)
        self.mlp_max_iter = int(mlp_max_iter)
        self.mlp_trace = bool(mlp_trace)
        self.warn_xgb_labels = bool(warn_xgb_labels)
        self.activation = activation
        self.mlp_max_coef_reg = float(mlp_max_coef_reg)
        self.mlp_max_coef_clf = float(mlp_max_coef_clf)
        self.device = device
        self.nodewise_alpha = None if nodewise_alpha is None else float(nodewise_alpha)
        self.n_alphas = n_alphas
        self.poisson_penalty = poisson_penalty

    def make_tabPFN_regression(self):
        def fit(X, Y, seed = None):
            from tabpfn import TabPFNRegressor
            Xa = np.asarray(X, dtype = float)
            Ya = np.asarray(Y, dtype = float).ravel()
            return TabPFNRegressor(device = self.device, random_state = seed).fit(Xa, Ya)
        def predict(fit_obj, X_new):
            prediction = np.asarray(fit_obj.predict(np.asarray(X_new, dtype=float))).ravel()
            return prediction
        return ModelAdapter(name = 'tabpfn_regressor', fit = fit, predict = predict)

    def make_tabPFN_classifier(self):
        def fit(X, Y, seed = None):
            from tabpfn import TabPFNClassifier
            Xa = np.asarray(X, dtype = float)
            Ya = np.asarray(Y, dtype = float).ravel()
            return TabPFNClassifier(device = self.device, random_state = seed).fit(Xa, Ya)
        def predict(fit_obj, X_new):
            prediction = np.asarray(fit_obj.predict_proba(np.asarray(X_new, dtype=float))[:, 1]).ravel()
            return prediction
        return ModelAdapter(name = 'tabpfn_classifier', fit = fit, predict = predict)

    def make_tabdpt_classifier(self):
        def fit(X, Y, seed=None):
            from tabdpt import TabDPTClassifier
            Xa = np.asarray(X, dtype=float)
            Ya = np.asarray(Y, dtype=float).ravel()
            model = TabDPTClassifier(device=self.device)
            return {'model': model, 'X_ctx': Xa, 'Y_ctx': Ya}
        def predict(fit_obj, X_new):
            X_new_a = np.asarray(X_new, dtype=float)
            prediction = fit_obj['model'].predict_proba(
                x_context=fit_obj['X_ctx'],
                y_context=fit_obj['Y_ctx'],
                x_test=X_new_a
            )[:, 1]
            return np.asarray(prediction, dtype=float).ravel()
        return ModelAdapter(name='tabdpt_classifier', fit=fit, predict=predict)

    def make_carte_classifier(self):
        def fit(X, Y, seed=None):
            from carte.carte import CARTEModel
            Xa = np.asarray(X, dtype=float)
            Ya = np.asarray(Y, dtype=float).ravel()
            model = CARTEModel(pretrained_lm='roberta-base', device=self.device, freeze_lm=True)
            prompts = [", ".join([f"feat_{i}: {v}" for i, v in enumerate(row)]) for row in Xa]
            embeddings = model.get_embeddings(prompts)
            probe = LogisticRegression(random_state=seed, max_iter=1000).fit(embeddings, Ya)
            return {'model': model, 'probe': probe}
        def predict(fit_obj, X_new):
            X_new_a = np.asarray(X_new, dtype=float)
            prompts_new = [", ".join([f"feat_{i}: {v}" for i, v in enumerate(row)]) for row in X_new_a]
            embeddings_new = fit_obj['model'].get_embeddings(prompts_new)
            prediction = fit_obj['probe'].predict_proba(embeddings_new)[:, 1]
            return np.asarray(prediction, dtype=float).ravel()
        return ModelAdapter(name='carte_classifier', fit=fit, predict=predict)

    def make_rf_regression(self):
        def fit(X, Y, seed = None):
            s = _rng_seed(seed)
            Xa = np.asarray(X, dtype = float)
            Ya = np.asarray(Y, dtype = float).ravel()
            n, p = Xa.shape
            return RandomForestRegressor(
                n_estimators = int(self.ntree),
                max_features = max(1, round(p/3)),
                min_samples_leaf = round(np.sqrt(n)/2),
                random_state = s,
                n_jobs = (self.nthread if self.nthread > 1 else None)
            ).fit(Xa, Ya)
        def predict(fit_obj, X_new):
            prediction = np.asarray(fit_obj.predict(np.asarray(X_new, dtype = float)), dtype = float).ravel()
            return prediction
        return ModelAdapter(name = 'rf_regressor', fit = fit, predict = predict)

    def make_rf_classification(self):
        def fit(X, Y, seed = None):
            s = _rng_seed(seed)
            Xa = np.asarray(X, dtype = float)
            Ya = np.asarray(Y, dtype = float).ravel()
            n, p = Xa.shape
            return RandomForestClassifier(
                n_estimators = int(self.ntree),
                max_features = max(1, int(np.sqrt(p))), # 修正：原代码 min(1, ...) 会导致 max_features 永远为 1
                min_samples_leaf = round(np.sqrt(n)/2),
                random_state = s,
                n_jobs = (self.nthread if self.nthread > 1 else None)
            ).fit(Xa, Ya)
        def predict(fit_obj, X_new):
            probs = np.asarray(fit_obj.predict_proba(_as_2d_float(X_new)), dtype = float)
            classes = np.asarray(fit_obj.classes_)
            col = np.where(classes == self.positive_class)[0]
            return probs[:, col].ravel()
        return ModelAdapter(name = 'rf_classifier', fit = fit, predict = predict)

    def make_xgboost_regressor(self):
        n_rounds = int(self.ntree)
        def fit(X, y, seed):
            import xgboost as xgb
            s = _rng_seed(seed)
            dtrain = xgb.DMatrix(_as_2d_float(X), label = _as_1d_float(y))
            params = dict(
                max_depth = int(self.max_depth), gamma = float(self.gamma), eta = float(self.eta),
                objective = 'reg:squarederror', nthread = int(self.nthread)
            )
            if s is not None: params['seed'] = int(s) % (2 ** 32)
            return xgb.train(params, dtrain, num_boost_round = int(n_rounds))
        def predict(fit_obj, X_new):
            import xgboost as xgb
            d = xgb.DMatrix(_as_2d_float(X_new))
            return np.asarray(fit_obj.predict(d), dtype = float).ravel()
        return ModelAdapter(name = 'xgb_regressor', fit = fit, predict = predict)

    def make_xgb_multiclassifier(self):
        n_rounds = int(self.ntree)
        def fit(X, y, seed):
            import xgboost as xgb
            s = _rng_seed(seed)
            classes, y_enc = np.unique(np.asarray(y).ravel(), return_inverse = True)
            dtrain = xgb.DMatrix(_as_2d_float(X), label = y_enc.astype(int))
            params = dict(
                max_depth = int(self.max_depth), gamma = float(self.gamma), eta = float(self.eta),
                objective = 'multi:softprob', nthread = int(self.nthread), eval_metric = 'mlogloss'
            )
            if s is not None: params['seed'] = int(s) % (2 ** 32)
            booster = xgb.train(params, dtrain, num_boost_round = int(n_rounds))
            return {'booster': booster, 'classes': classes} # 【修正】包装为字典返回
        def predict(fit_obj, X_new):
            import xgboost as xgb
            booster = fit_obj['booster']
            d = xgb.DMatrix(_as_2d_float(X_new))
            out = np.asarray(booster.predict(d), dtype = float)
            return out
        return ModelAdapter(name = 'xgb_multiclassifier', fit = fit, predict = predict)

    def make_xgb_classifier(self):
        def fit(X, y, seed):
            import xgboost as xgb
            y01 = np.asarray(y, dtype = int).ravel()
            labels = np.unique(y01)
            dtrain = xgb.DMatrix(_as_2d_float(X), label = (y01 == self.positive_class).astype(float))
            params = dict(
                max_depth = int(self.max_depth), gamma = float(self.gamma), eta = float(self.eta),
                objective = 'binary:logistic', nthread = int(self.nthread), eval_metric = 'logloss'
            )
            if seed is not None: params['seed'] = int(seed) % (2 ** 32)
            booster = xgb.train(params, dtrain, num_boost_round = int(self.ntree))
            return {'booster': booster, 'labels': labels}
        def predict(fit_obj: Any, X_new):
            import xgboost as xgb
            booster = fit_obj['booster']
            d = xgb.DMatrix(_as_2d_float(X_new))
            p_pos = np.asarray(booster.predict(d), dtype = float).ravel()
            return p_pos
        return ModelAdapter(name = 'xgb_classifier', fit = fit, predict = predict)

    def make_ridge_regression(self):
        def fit(X, y, seed):
            return Ridge(alpha = float(self.ridge_alpha), random_state = _rng_seed(seed)).fit(_as_2d_float(X), _as_1d_float(y))
        def predict(fit_obj: Ridge, X_new):
            return np.asarray(fit_obj.predict(_as_2d_float(X_new)), dtype = float).ravel()
        return ModelAdapter(name = 'ridge_regressor', fit = fit, predict = predict)

    def _debias(self, X, y, pilot, mu, w, sigma, ct, names, columns, seed):
        """Profile the intercept and compute each correction without a p by p matrix."""
        intercept, beta = pilot
        n, p = X.shape
        alpha = self.nodewise_alpha
        if alpha is None:
            alpha = min(0.25, 0.5 * np.sqrt(np.log(max(p, 2)) / n))
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError('nodewise_alpha must be positive or None.')
        center = np.average(X, axis = 0, weights = w)
        Z = (X - center) * np.sqrt(w)[:, None]
        score = (y - mu) / np.sqrt(w)

        def fit_node(j):
            r = Z[:, j]
            if p > 1:
                other = np.delete(Z, j, axis = 1)
                node = Lasso(alpha = alpha, fit_intercept = False, max_iter = self.maxit,
                             tol = 1e-7, random_state = None if seed is None else (int(seed)+j) % 2**32)
                r = r - node.fit(other, r).predict(other)
            denom = r @ Z[:, j]
            if denom <= 0 or not np.isfinite(denom):
                raise ValueError(f'Unidentified coefficient for {names[j]}.')
            return r @ score / denom, sigma * np.linalg.norm(r) / denom

        nodes = Parallel(n_jobs = self.nthread, prefer = 'threads')(
            delayed(fit_node)(j) for j in range(p))
        delta, se = np.asarray(nodes).T
        coef = beta + delta
        b0 = intercept + (y - mu).sum() / w.sum() - center @ delta
        z = np.divide(coef, se, out = np.full(p, np.nan), where = se > 0)
        return _DebiasedLassoFit(
            intercept_ = float(b0), coef_ = coef, lasso_coef_ = beta, se_ = se,
            t_stat_ = z, p_value_ = 2 * norm.sf(abs(z)), sigma_hat_ = sigma,
            transformer_ = ct, feature_names_ = names, lasso_intercept_ = float(intercept),
            input_names_ = columns
        )

    def make_debiased_lasso_regressor(self):
        """Gaussian response. Set lasso_alpha = None for five-fold LassoCV."""
        def fit(X, y, seed = None):
            A, ct, names = _encode(X)
            y = _as_1d(y)
            args = dict(max_iter = self.maxit, tol = 1e-6, random_state = _rng_seed(seed))
            if self.lasso_alpha is None:
                model = LassoCV(cv = 5, n_jobs = self.nthread, **args)
            else:
                model = Lasso(alpha = self.lasso_alpha, **args)
            model.fit(A, y)
            mu = model.predict(A)
            df = len(y) - np.count_nonzero(abs(model.coef_) > 1e-10) - 1
            if df <= 0:
                raise ValueError('No residual degrees of freedom for variance estimation.')
            sigma = np.linalg.norm(y - mu) / np.sqrt(df)
            pilot = model.intercept_, model.coef_
            return self._debias(A, y, pilot, mu, np.ones(len(y)), sigma, ct, names,
                                getattr(X, 'columns', None), seed)

        return ModelAdapter(name = 'debiased_lasso_regressor', fit = fit, predict = _linear_predictor)

    make_debiased_lasso = make_debiased_lasso_regressor

    def make_debiased_lasso_classifier(self):
        """Binary response. Return probabilities for positive_class."""
        def fit(X, y, seed = None):
            A, ct, names = _encode(X)
            labels = np.asarray(y).ravel()
            if pd.isna(labels).any():
                raise ValueError('Missing class labels.')
            y = (labels == self.positive_class).astype(float)
            if len(np.unique(labels)) != 2 or y.sum() == 0:
                raise ValueError('Expected two classes including positive_class.')
            args = dict(solver = 'saga', max_iter = self.maxit, tol = 1e-6,
                        random_state = _rng_seed(seed))
            if self.lasso_alpha is None:
                args.update(cv = 5, n_jobs = self.nthread, scoring = 'neg_log_loss')
                if LogisticRegressionCV().get_params().get('use_legacy_attributes') == 'warn':
                    args.update(use_legacy_attributes = False)
                model = LogisticRegressionCV(l1_ratios = [1.], **args)
            else:
                # Keep the original inverse regularization C = 1 / lasso_alpha.
                if 'alpha' in LogisticRegression().get_params():
                    args.update(alpha = self.lasso_alpha)
                else:
                    args.update(C = 1.0 / self.lasso_alpha)
                model = LogisticRegression(l1_ratio = 1., **args)
            beta = model.fit(A, y).coef_.ravel()
            eta = A @ beta
            # SAGA can stop early when all slopes vanish. Solve the intercept score.
            b0 = brentq(lambda b: expit(b + eta).mean() - y.mean(), -40-eta.max(), 40-eta.min())
            mu = expit(b0 + eta)
            w = np.clip(mu * (1 - mu), 1e-4, 0.25)
            return self._debias(A, y, (b0, beta), mu, w, 1., ct, names,
                                getattr(X, 'columns', None), seed)

        def predict(fit_obj, X_new, *, debiased = True):
            return expit(_linear_predictor(fit_obj, X_new, debiased = debiased))

        return ModelAdapter(name = 'debiased_lasso_classifier', fit = fit, predict = predict)

    def make_debiased_lasso_poisson_regressor(self):
        """Count response. Set poisson_penalty = 'l2' for the original pilot."""
        def fit(X, y, seed = None):
            A, ct, names = _encode(X)
            y = _as_1d(y)
            if len(y) != len(A) or not np.isfinite(y).all() or y.min() < 0 or y.sum() <= 0:
                raise ValueError('Use nonnegative responses with positive total and one value per row.')
            alpha = self.lasso_alpha
            if alpha is None:
                alpha = 0.05 * np.sqrt(np.log(max(A.shape[1], 2)) / len(y))
            b0, beta = _poisson_pilot(A, y, alpha, self.poisson_penalty, self.maxit)
            mu = np.exp(np.clip(b0 + A @ beta, -20., 20.))
            return self._debias(A, y, (b0, beta), mu, np.clip(mu, 1e-4, 1e6), 1., ct, names,
                                getattr(X, 'columns', None), seed)

        def predict(fit_obj, X_new, *, debiased = True):
            eta = _linear_predictor(fit_obj, X_new, debiased = debiased)
            return np.exp(np.clip(eta, -20., 20.))

        return ModelAdapter(name = 'debiased_lasso_poisson_regressor', fit = fit, predict = predict)

    def make_ridge_classification(self):
        pc = self.positive_class
        def fit(X, y, seed = None):
            s = _rng_seed(seed)
            alpha = self.ridge_alpha if self.ridge_alpha > 0 else 1e-12
            strength = dict(alpha = alpha) if 'alpha' in LogisticRegression().get_params() else dict(C = 1/alpha)
            return LogisticRegression(solver = 'lbfgs', max_iter = self.maxit,
                                      random_state = s, **strength).fit(_as_2d_float(X), np.asarray(y).ravel())
        def predict(fit_obj, X_new):
            probs = np.asarray(fit_obj.predict_proba(_as_2d_float(X_new)), dtype = float)
            classes = np.asarray(fit_obj.classes_)
            col = int(np.where(classes == pc)[0][0])
            return probs[:, col].ravel()
        return ModelAdapter(name = 'ridge_classifier', fit = fit, predict = predict)

    def make_lasso_cv(self):
        def fit(X, y, seed = None):
            s = _rng_seed(seed)
            return LassoCV(alphas = self.n_alphas,
                cv = 5, fit_intercept = True,
                max_iter = 2500, tol = 1e-6,
                n_jobs = self.nthread, random_state = s).fit(_as_2d_float(X), np.asarray(y).ravel())
        def predict(fit_obj,  X_new):
            preds = np.asarray(fit_obj.predict(_as_2d_float(X_new)), dtype = float)
            return preds.ravel()
        return ModelAdapter(name = 'lasso_regressor', fit = fit, predict = predict)

    def make_logistic_classification(self):
        positive_class = self.positive_class
        maxit = self.maxit
        def fit(X, y, seed = None):
            s = _rng_seed(seed)
            return LogisticRegression(C = self.logistic_C, l1_ratio = 0., solver = 'lbfgs',
                                      max_iter = maxit, random_state = s).fit(_as_2d_float(X), np.asarray(y).ravel())
        def predict(fit_obj, X_new):
            probs = np.asarray(fit_obj.predict_proba(_as_2d_float(X_new)), dtype = float)
            classes = np.asarray(fit_obj.classes_)
            col = np.where(classes == positive_class)[0]
            return probs[:, int(col[0])].ravel()
        return ModelAdapter(name = 'logistic_classifier', fit = fit, predict = predict)

    def make_multinomial_classifier(self):
        max_iter = self.maxit
        def fit(X, y, seed = None):
            s = _rng_seed(seed)
            return LogisticRegression(solver = 'lbfgs', max_iter = max_iter).fit(_as_2d_float(X), np.asarray(y).ravel())
        def predict(fit_obj, X_new):
            probs = np.asarray(fit_obj.predict_proba(_as_2d_float(X_new)), dtype = float)
            classes_outputs = fit_obj.classes_[np.argmax(probs, axis = 1)].ravel()
            return classes_outputs
        return ModelAdapter(name = 'multinomial_classifier', fit = fit, predict = predict)

    def make_lm_regression(self):
        def fit(X, y, seed):
            return LinearRegression().fit(np.asarray(X, dtype = float), _as_1d_float(y))
        def predict(fit_obj, X_new):
            return np.asarray(fit_obj.predict(_as_2d_float(X_new)), dtype = float).ravel()
        return ModelAdapter(name = 'linear_regressor', fit = fit, predict = predict)

    def make_mlp_regression(self):
        def fit(X: Any, y: Any, seed):
            s = _rng_seed(seed)
            Xs, center, scale = _standardize_cols(_as_2d_float(X))
            m = MLPRegressor(
                hidden_layer_sizes = (int(self.mlp_hidden_size), ), activation = self.activation,
                alpha = float(self.mlp_decay), max_iter = int(self.maxit), random_state = s,
                early_stopping = True, verbose = int(self.mlp_trace)
            ).fit(Xs, _as_1d_float(y))
            return {'model': m, 'center': center, 'scale': scale}
        def predict(fit_bundle, X_new):
            m = fit_bundle['model']
            cen = np.asarray(fit_bundle['center'], dtype = float)
            sc = np.asarray(fit_bundle['scale'], dtype = float)
            Xn = (_as_2d_float(X_new) - cen)/sc
            return np.asarray(m.predict(Xn), dtype = float).ravel()
        return ModelAdapter(name = 'mlp_regressor', fit = fit, predict = predict)

    def make_mlp_classifier(self):
        def fit(X, y, seed):
            s = _rng_seed(seed)
            y_raw = np.asarray(y).ravel()
            classes = np.unique(y_raw)
            if classes.size != 2:
                raise ValueError("MLP Classifier Currently Support Binary Labels only.")
            Xs, center, scale = _standardize_cols(_as_2d_float(X))
            bin_idx = (y_raw == self.positive_class).astype(int)
            m = MLPClassifier(
                hidden_layer_sizes = (int(self.mlp_hidden_size), ), activation = 'relu',
                alpha = float(self.mlp_decay), max_iter = int(self.mlp_max_iter), random_state = s,
                early_stopping = True, verbose = bool(self.mlp_trace)
            ).fit(Xs, bin_idx)
            return {'model': m, 'center': center, 'scale': scale}
        def predict(fit_obj, X_new):
            m = fit_obj['model']
            center = np.asarray(fit_obj['center'], dtype = float)
            sc = np.asarray(fit_obj['scale'], dtype = float)
            Xn = (_as_2d_float(X_new) - center)/sc
            probs = np.asarray(m.predict_proba(Xn), dtype = float)
            return probs[:, 1].ravel()
        return ModelAdapter(name = 'mlp_classifier', fit = fit, predict = predict)

    def make_mlp_multi_classifier(self):
        def fit(X, y, seed = 2026):
            s = _rng_seed(seed)
            classes, y_enc = np.unique(np.asarray(y).ravel(), return_inverse = True)
            Xs, center, scale = _standardize_cols(_as_2d_float(X))
            m = MLPClassifier(
                hidden_layer_sizes = (int(self.mlp_hidden_size), ), activation = 'relu',
                alpha = float(self.mlp_decay), max_iter = int(self.mlp_max_iter), random_state = s,
                early_stopping = True, verbose = bool(self.mlp_trace)
            ).fit(Xs, y_enc.astype(int))
            return {'model': m, 'center': center, 'scale': scale, 'classes': classes}
        def predict(fit_obj, X_new):
            m = fit_obj['model']
            center = np.asarray(fit_obj['center'], dtype = float)
            sc = np.asarray(fit_obj['scale'], dtype = float)
            Xn = (_as_2d_float(X_new) - center)/sc
            probs = np.asarray(m.predict_proba(Xn), dtype = float)
            return probs
        return ModelAdapter(name = 'mlp_multi_classifier', fit = fit, predict = predict)

    def adapters(self):
        return {
            'rf_regressor': self.make_rf_regression(),
            'rf_classifier': self.make_rf_classification(),
            'lm_regressor': self.make_lm_regression(),
            'logistic_classifier': self.make_logistic_classification(),
            'multinomial_classifier': self.make_multinomial_classifier(),
            'xgb_regressor': self.make_xgboost_regressor(),
            'xgb_classifier': self.make_xgb_classifier(),
            'xgb_multiclassifier': self.make_xgb_multiclassifier(),
            'ridge_regressor': self.make_ridge_regression(),
            'lasso_regressor': self.make_lasso_cv(),
            'debiased_lasso_regressor': self.make_debiased_lasso_regressor(),
            'debiased_lasso_classifier': self.make_debiased_lasso_classifier(),
            'debiased_lasso_poisson_regressor': self.make_debiased_lasso_poisson_regressor(),
            'ridge_classifier': self.make_ridge_classification(),
            'mlp_regressor': self.make_mlp_regression(),
            'mlp_classifier': self.make_mlp_classifier(),
            'mlp_multi_classifier': self.make_mlp_multi_classifier(),
            'tabpfn_classifier': self.make_tabPFN_classifier(),
            'tabpfn_regressor': self.make_tabPFN_regression(),
            'tabdpt_classifier': self.make_tabdpt_classifier(),
            'carte_classifier': self.make_carte_classifier()
        }

    def as_r_style_dict(self):
        return {k: {'name': v.name, 'fit': v.fit, 'predict': v.predict}
                for k, v in self.adapters().items()}


def default_model_registry(**registry_kwargs):
    mr = ModelRegistry(**registry_kwargs)
    return mr.as_r_style_dict()
