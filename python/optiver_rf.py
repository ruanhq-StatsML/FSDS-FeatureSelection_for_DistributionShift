"""Small reference RF. Fit only on the training fold, then call predict(X)."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

RF_PARAMS = dict(n_estimators=96, max_depth=8, min_samples_leaf=14,
                 max_features=0.5, max_samples=0.65, n_jobs=4)


def _flatten(X):
    a = np.asarray(X, dtype=np.float32)
    if a.ndim not in (2, 3):
        raise ValueError("Expected [N, T, F] or [N, P]")
    return a.reshape(len(a), -1)


def fit_rf(X, y, *, loss="rmspe", seed=20270101, **params):
    """Return a fitted sklearn pipeline. Impute each slot from training rows.

    X has shape [N, 10, 21] in the reference run. Both losses fit the same
    forest settings. Weights depend only on the provided training targets.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or len(y) != len(X) or not np.isfinite(y).all():
        raise ValueError("One finite target per window required")
    if loss == "mse":
        weights = None
    elif loss == "rmspe":
        if (y <= 0).any():
            raise ValueError("RMSPE requires positive targets")
        weights = (np.median(y) / y) ** 2
    else:
        raise ValueError("loss must be 'mse' or 'rmspe'")
    model = make_pipeline(
        FunctionTransformer(_flatten),
        SimpleImputer(strategy="median", keep_empty_features=True),
        RandomForestRegressor(random_state=seed, **(RF_PARAMS | params)),
    )
    return model.fit(X, y, randomforestregressor__sample_weight=weights)
