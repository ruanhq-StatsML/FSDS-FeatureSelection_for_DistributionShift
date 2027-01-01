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
    assert len(merged) == len(src.models)+12
    assert merged["rf_regressor"] is src.models["rf_regressor"]
    assert merged["legacy_detector"] is src.models["legacy_detector"]
    assert merged["ts_rf_regressor"]["name"] == "ts_rf_regressor"
    assert "ts_rf_regressor" not in src.models
    assert "ts_rf_regressor" not in TS_MODEL_REGISTRY
    assert factory.as_r_style_dict() == ModelRegistry(src.models).as_r_style_dict()
    with pytest.raises(KeyError):
        ModelRegistry({"gru": object()}).as_r_style_dict()


@pytest.mark.parametrize("key", ["naive", "seasonal_naive", "ts_ridge", "ts_rf_regressor",
                                 "dlinear", "tcn", "gru", "lstm", "transformer", "patchtst",
                                 "itransformer", "transformer_itransformer"])
def test_time_models(key):
    torch.set_num_threads(2)
    x = np.random.default_rng(8).normal(size=(40,10,3)).astype("float32")
    y = np.exp(x[:,0,0]*.2)
    models = ModelRegistry(Original()).as_r_style_dict()
    kwargs = dict(seed=12, epochs=1, ntree=4, width=8, heads=2, loss="rmspe")
    if key in ("naive", "seasonal_naive"):
        kwargs.update(target_channel=2, period=3)
    obj, pred = train(models[key], x[:32], y[:32], x[32:], **kwargs)
    assert pred.shape == (8,) and np.isfinite(pred).all()
    np.testing.assert_allclose(pred, models[key]["predict"](obj, x[32:]))
    _, from_string = train(key, x[:32], y[:32], x[32:], registry=models, **kwargs)
    prior_key = "rf_regressor" if key == "ts_rf_regressor" else key
    _, from_prior = train(prior_key, x[:32], y[:32], x[32:], **kwargs)
    np.testing.assert_allclose(pred, from_string)
    np.testing.assert_allclose(pred, from_prior)


def test_patch_tail_and_singleton_prediction():
    x = np.arange(16*11*2, dtype=np.float32).reshape(16,11,2)
    state, p = train("patchtst", x, np.arange(16.), x[:1], width=8,
                     heads=2, epochs=1, patch_len=4, stride=2)
    patches = state["model"].patches(torch.from_numpy(x[:1]))
    assert patches.shape == (1,2,5,4)
    np.testing.assert_array_equal(patches[0,1,-1], x[0,[8,9,10,10],1])
    assert p.shape == (1,) and np.isfinite(p).all()
    with pytest.raises(ValueError, match="stride"):
        train("patchtst",x,np.arange(16.),patch_len=4,stride=5)
    with pytest.raises(ValueError, match="history"):
        train("patchtst",x,np.arange(16.),patch_len=12,stride=1)


def test_patch_channel_independence_and_short_history():
    x = np.arange(16*2*3, dtype=np.float32).reshape(16,2,3)
    fit = train("patchtst", x, np.arange(16.), epochs=1, width=8, heads=2)
    assert fit["patch_len"] == 2 and fit["stride"] == 1
    enc = fit["model"]
    assert enc.patches(torch.from_numpy(x)).shape == (16,3,1,2)
    identity = {}
    handle = enc.channel_head.register_forward_hook(
        lambda m, inputs, out: identity.update(last=out.detach().clone().view(16,3)))
    u = torch.from_numpy(x.copy())
    enc(u)
    before = identity["last"]
    u[:, :, 2] *= -1
    enc(u)
    handle.remove()
    torch.testing.assert_close(before[:, :2], identity["last"][:, :2])


def test_persistence_needs_target_history():
    x = np.arange(10*7*3).reshape(10,7,3)
    y = np.arange(10.)
    with pytest.raises(ValueError, match="target_channel"):
        train("naive",x,y)
    with pytest.raises(ValueError, match="period"):
        train("seasonal_naive",x,y,target_channel=1,period=8)
    _, naive = train("naive",x,y,x,target_channel=2)
    _, seasonal = train("seasonal_naive",x,y,x,target_channel=1,period=3)
    np.testing.assert_array_equal(naive,x[:,-1,2])
    np.testing.assert_array_equal(seasonal,x[:,-3,1])


def test_file_bridge_preserves_all_native_keys(tmp_path):
    f = tmp_path / "local registry (2).py"
    f.write_text("""
class ModelRegistry:
    def as_r_style_dict(self):
        names = ['patchtst', 'dlinear_forecaster', 'patchtst_forecaster', 'legacy_detector']
        return {k: dict(name=k, fit=lambda x,y,seed=None: seed, predict=lambda m,x: m)
                for k in names}
""")
    models = ModelRegistry.from_file(f).as_r_style_dict()
    assert len(models)==16 and "scalar_patchtst" in models
    for key in ["patchtst", "patchtst_forecaster", "dlinear_forecaster", "legacy_detector"]:
        assert train(models[key], [], [], [], seed=7) == (7, 7)


def test_dlinear_and_causal_tcn():
    a = np.random.default_rng(9).normal(size=(16,10,2))
    with pytest.raises(ValueError,match="odd"):
        train("dlinear",a,np.arange(16.),kernel=4)
    state = train("tcn",a,np.arange(16.),epochs=1,width=8)
    net = state["model"]
    z = torch.from_numpy(a).float().transpose(1,2)
    before = net.blocks(net.input(z))
    z[:,:,6:] += 1000
    after = net.blocks(net.input(z))
    torch.testing.assert_close(before[:,:,:6],after[:,:,:6])
