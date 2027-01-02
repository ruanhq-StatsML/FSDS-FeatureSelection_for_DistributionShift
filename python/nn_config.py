"""Public NN entry points. Select a method by key or by its ModelRegistry entry."""
from collections.abc import Mapping

if __package__:
    from . import timeseries_config as ts, posttraining_config as post
else:
    import timeseries_config as ts
    import posttraining_config as post

ModelRegistry = ts.ModelRegistry
TS_MODEL_REGISTRY, POST_TRAIN_REGISTRY = ts.TS_MODEL_REGISTRY, post.POST_TRAIN_REGISTRY
NN_MODEL_REGISTRY = {"ts_forecast": TS_MODEL_REGISTRY, "post_train": POST_TRAIN_REGISTRY}
REWARD_REGISTRY, PREFERENCE_REGISTRY = post.REWARD_REGISTRY, post.PREFERENCE_REGISTRY
ADVANTAGE_REGISTRY, RISK_REGISTRY = post.ADVANTAGE_REGISTRY, post.RISK_REGISTRY
PostTrainer = post.PostTrainer
train_ts, post_train = ts.train, post.train
train_epoch = ts.train_epoch


def _entry(method):
    if isinstance(method, str):
        matches = [group[method] for group in NN_MODEL_REGISTRY.values() if method in group]
        if len(matches) != 1:
            raise KeyError(f"Unknown or ambiguous method {method!r}. Pass the registry entry directly.")
        method = matches[0]
    if isinstance(method, Mapping):
        forecast = all(callable(method.get(k)) for k in ("fit", "predict"))
        policy = all(callable(method.get(k)) for k in ("model_config", "model_fit", "inference"))
        if forecast != policy:
            return method, forecast
    raise TypeError("Pass one method from NN_MODEL_REGISTRY[family][name]")


def train(method=None, *args, n_epoch=None, optimizer=None, lr_scheduler=None, config=None, **kwargs):
    """Train on (X, y) or on prepared policy batches. X_test requests immediate predictions."""
    if method is None:
        method = kwargs.pop("model0", None)
    entry, forecast = _entry(method)
    if not args and not ("X_train" in kwargs or "train_data" in kwargs):
        raise TypeError("Supply training data for the selected NN_MODEL_REGISTRY method")
    if n_epoch is not None:
        kwargs["n_epoch"] = n_epoch
    fit = train_ts if forecast else post_train
    return fit(entry, *args, optimizer=optimizer, lr_scheduler=lr_scheduler, config=config, **kwargs)


def inference(fit_obj, X_new, **kwargs):
    """Predict from a built-in fit without looking up its registry entry again."""
    infer = ts.inference if "shape" in fit_obj else post.inference
    return infer(fit_obj, X_new, **kwargs)


def predict(model0, fit_obj, X_new, **kwargs):
    """Explicit dispatch for external adapters and the original three-argument API."""
    entry, forecast = _entry(model0)
    return entry["predict" if forecast else "inference"](fit_obj, X_new, **kwargs)


__all__ = [
    "NN_MODEL_REGISTRY", "ModelRegistry", "train", "train_epoch", "inference", "predict",
    "TS_MODEL_REGISTRY", "POST_TRAIN_REGISTRY", "train_ts", "post_train",
    "REWARD_REGISTRY", "PREFERENCE_REGISTRY", "ADVANTAGE_REGISTRY", "RISK_REGISTRY", "PostTrainer",
]
