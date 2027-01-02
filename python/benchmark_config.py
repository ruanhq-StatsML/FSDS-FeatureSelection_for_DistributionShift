import numpy as np

if __package__:
    from .model_registry_class import ModelRegistry
else:
    from model_registry_class import ModelRegistry


MODEL_REGISTRY = ModelRegistry().as_r_style_dict()

# Optional parameters for the 96-tree comparison.
RF_CONFIG = dict(
    n_estimators = 96, max_depth = 8, min_samples_leaf = 14,
    max_features = 0.5, max_samples = 0.65, n_jobs = 4
)


def train(model0, X_train, Y_train, X_test, *, weighted = False, seed = 20270101, **params):
    if weighted:
        y = np.asarray(Y_train, dtype = float).ravel()
        if not np.isfinite(y).all() or np.any(y <= 0):
            raise ValueError("RMSPE requires positive, finite targets")
        if "sample_weight" in params:
            raise ValueError("Choose either weighted=True or explicit sample_weight")
        params["sample_weight"] = (np.median(y) / y)**2

    fit_obj = model0["fit"](X_train, Y_train, seed = seed, **params)
    Y_pred = model0["predict"](fit_obj, X_test)
    return fit_obj, Y_pred
