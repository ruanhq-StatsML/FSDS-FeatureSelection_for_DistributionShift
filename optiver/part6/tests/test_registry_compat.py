"""Registry integration tests using an independent sklearn adapter fixture."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor

torch = pytest.importorskip("torch")
from timeseries_config import ModelRegistry, TS_MODEL_REGISTRY, train


class Original:
    def __init__(self, ntree=4):
        def fit(X, Y, seed=None):
            assert X.ndim == 2
            return RandomForestRegressor(n_estimators=ntree, random_state=seed).fit(X, Y)

        self.models = {
            "rf_regressor": dict(name="rf_regressor", fit=fit, predict=lambda m, x: m.predict(x)),
            "legacy_detector": dict(name="legacy_detector", fit=lambda x,y,seed=None: y,
                                    predict=lambda fitted,x: fitted),
        }

    def as_r_style_dict(self):
        return self.models


def test_original_model_and_custom_parameters(monkeypatch):
    monkeypatch.setitem(sys.modules, "model_registry_class", SimpleNamespace(ModelRegistry=Original))
    models = ModelRegistry(ntree=7).as_r_style_dict()
    x = np.arange(120).reshape(40, 3)
    y = np.arange(40.)
    model = models["rf_regressor"]
    fit, p = train(model, x[:35], y[:35], x[35:], seed=13)
    assert fit.n_estimators == 7 and fit.random_state == 13
    other = train("rf_regressor", x[:35], y[:35], registry=models, seed=13)
    np.testing.assert_array_equal(p, model["predict"](other, x[35:]))


def test_no_mutation():
    src = Original()
    factory = ModelRegistry(src)
    merged = factory.as_r_style_dict()
    assert len(merged) == len(src.models)+6
    assert merged["rf_regressor"] is src.models["rf_regressor"]
    assert merged["legacy_detector"] is src.models["legacy_detector"]
    assert merged["ts_rf_regressor"]["name"] == "ts_rf_regressor"
    assert "ts_rf_regressor" not in src.models
    assert "ts_rf_regressor" not in TS_MODEL_REGISTRY
    assert factory.as_r_style_dict() == ModelRegistry(src.models).as_r_style_dict()
    with pytest.raises(KeyError):
        ModelRegistry({"gru": object()}).as_r_style_dict()


@pytest.mark.parametrize("key", ["ts_rf_regressor", "gru", "lstm", "transformer",
                                 "itransformer", "transformer_itransformer"])
def test_time_models(key):
    torch.set_num_threads(2)
    x = np.random.default_rng(8).normal(size=(40,10,3)).astype("float32")
    y = np.exp(x[:,0,0]*.2)
    models = ModelRegistry(Original()).as_r_style_dict()
    kwargs = dict(seed=12, epochs=1, ntree=4, width=8, heads=2, loss="rmspe")
    obj, pred = train(models[key], x[:32], y[:32], x[32:], **kwargs)
    assert pred.shape == (8,) and np.isfinite(pred).all()
    np.testing.assert_allclose(pred, models[key]["predict"](obj, x[32:]))
    _, from_string = train(key, x[:32], y[:32], x[32:], registry=models, **kwargs)
    prior_key = "rf_regressor" if key == "ts_rf_regressor" else key
    _, from_prior = train(prior_key, x[:32], y[:32], x[32:], **kwargs)
    np.testing.assert_allclose(pred, from_string)
    np.testing.assert_allclose(pred, from_prior)
