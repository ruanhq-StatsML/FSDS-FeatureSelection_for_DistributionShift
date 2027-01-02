"""Two independent NN dictionaries. Select a method by its key."""
if __package__:
    from .timeseries_config import TS_MODEL_REGISTRY, train as train_ts
    from .posttraining_config import POST_TRAIN_REGISTRY, train as post_train
else:
    from timeseries_config import TS_MODEL_REGISTRY, train as train_ts
    from posttraining_config import POST_TRAIN_REGISTRY, train as post_train

__all__ = ["TS_MODEL_REGISTRY", "POST_TRAIN_REGISTRY", "train_ts", "post_train"]
