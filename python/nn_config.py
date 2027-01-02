"""Select an adapter with NN_MODEL_REGISTRY[family][name]."""
from collections.abc import Mapping

if __package__:
    from .timeseries_config import TS_MODEL_REGISTRY, train as train_ts
    from .posttraining_config import (
        POST_TRAIN_REGISTRY, REWARD_REGISTRY, PREFERENCE_REGISTRY,
        ADVANTAGE_REGISTRY, RISK_REGISTRY, PostTrainer, train as post_train,
    )
else:
    from timeseries_config import TS_MODEL_REGISTRY, train as train_ts
    from posttraining_config import (
        POST_TRAIN_REGISTRY, REWARD_REGISTRY, PREFERENCE_REGISTRY,
        ADVANTAGE_REGISTRY, RISK_REGISTRY, PostTrainer, train as post_train,
    )

NN_MODEL_REGISTRY = {
    "ts_forecast": TS_MODEL_REGISTRY,
    "post_train": POST_TRAIN_REGISTRY,
}


def _api(model0):
    """Resolve an entry by its callbacks, including user-registered methods."""
    if isinstance(model0, Mapping):
        ts = all(callable(model0.get(k)) for k in ("fit", "predict"))
        post = all(callable(model0.get(k)) for k in ("model_config", "model_fit", "inference"))
        if ts != post:
            return (train_ts, model0["predict"]) if ts else (post_train, model0["inference"])
    raise TypeError("Pass one adapter from NN_MODEL_REGISTRY[family][name] with exactly one supported API")


def train(model0, *args, **kwargs):
    """Return fit_obj, or (fit_obj, Y_pred) when X_test is supplied."""
    fit, _ = _api(model0)
    return fit(model0, *args, **kwargs)


def predict(model0, fit_obj, X_new, **kwargs):
    """Run the fitted adapter on new inputs without another optimizer step."""
    _, infer = _api(model0)
    return infer(fit_obj, X_new, **kwargs)


__all__ = [
    "NN_MODEL_REGISTRY", "train", "predict",
    "TS_MODEL_REGISTRY", "POST_TRAIN_REGISTRY", "train_ts", "post_train",
    "REWARD_REGISTRY", "PREFERENCE_REGISTRY", "ADVANTAGE_REGISTRY", "RISK_REGISTRY", "PostTrainer",
]
