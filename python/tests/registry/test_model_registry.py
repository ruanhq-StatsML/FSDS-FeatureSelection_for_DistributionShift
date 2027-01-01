"""Local registration, original factory, held-out reporting and scalar adapters."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from timeseries_config import ModelRegistry, TS_MODEL_REGISTRY, train, correlation_report


def test_native_integration():
    pytest.importorskip("model_registry_class")
    reg = ModelRegistry(ntree=5)
    assert "ridge_regressor" in reg["modeling"]
    rng = np.random.default_rng(123)
    x = rng.normal(size=(40, 6))
    y = x[:, -1]
    model, yhat = reg.train("modeling", "rf_regressor", x[:35], y[:35], x[35:], seed=7)
    assert model.n_estimators == 5 and yhat.shape == (5,)
    state, _ = reg.train("TS_forecast", "rf_regressor", x[:35], y[:35], x[35:], ntree=3)
    assert state["model"].n_estimators == 3
    assert reg.as_r_style_dict()["ts_rf_regressor"]["fit"] is reg["ts_forecast"]["rf_regressor"]["fit"]


def test_post_training_bridge():
    calls = []

    def configure(seed, learning_rate):
        calls.append("config")
        return SimpleNamespace(seed=seed, lr=learning_rate)

    def update(config, train_data, *, model, optimizer=None):
        calls.append("fit")
        assert config.seed == 8 and config.lr == .01 and optimizer is opt
        opt.zero_grad()
        loss = (model(train_data) - 1).square().mean()
        loss.backward()
        opt.step()
        return dict(model=model, config=config, history=[loss.item()], optimizer=opt)

    def inference(fit_obj, X_new, *, tokenizer):
        calls.append("inference")
        with torch.no_grad():
            return tokenizer(fit_obj["model"](X_new))

    # Exercise the native three-call contract without downloading an LLM.
    adapter = SimpleNamespace(model_config=configure, model_fit=update, inference=inference)
    r = ModelRegistry({}, post_train={"policy": adapter})
    policy = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(policy.weight)
    opt = torch.optim.SGD(policy.parameters(), lr=.01)
    fit, pred = r.train("post_train", "policy", torch.ones(2, 1), X_test=torch.ones(1, 1),
                        model=policy, optimizer=opt, learning_rate=.01, seed=8,
                        inference_kwargs={"tokenizer": lambda t: t.item()})
    assert pred == pytest.approx(.02) and fit["history"] == [1.]
    assert calls == ["config", "fit", "inference"]
    assert "policy" not in r.as_r_style_dict() and "policy" in r.as_r_style_dict("post_train")
    with pytest.raises(TypeError, match="callable"):
        r.register("post_train", "fake", model_config=configure)


def test_register_boundaries():
    r = ModelRegistry({})
    x, y = np.arange(6), np.arange(6)
    methods = dict(fit=lambda x, y, seed: y.mean(), predict=lambda f, x: x*0+f)
    r.register("modeling", "constant", **methods)
    fitted, p = r.train("modeling", "constant", x, y, x)
    assert fitted == 2.5 and (p == 2.5).all()
    assert "constant" not in ModelRegistry({})["modeling"]
    with pytest.raises(KeyError):
        r.register("modeling", "constant", **methods)
    with pytest.raises(KeyError):
        r.register("ts_forecast", "patchtst", **methods)
    assert "constant" not in TS_MODEL_REGISTRY


def test_register_torch():
    class Linear(nn.Module):
        def __init__(self, shape, *, bias, **kw):
            super().__init__()
            self.fc = nn.Linear(shape[-1], 1, bias=bias)

        def forward(self, x):
            return self.fc(x[:, -1]).squeeze(-1)

    r = ModelRegistry({}).register_torch("last_step", Linear)
    x = np.random.default_rng(3).normal(size=(21, 9, 3))
    y = x[:, -1, 0]
    fit, p = r.train("ts_forecast", "last_step", x[:15], y[:15], x[18:],
                     model_kwargs={"bias": False}, epochs=2, val=(x[15:18], y[15:18]))
    np.testing.assert_allclose(fit["mean"], x[:15].mean((0, 1)), atol=1e-7)
    assert p.shape == (3,) and fit["model"].fc.bias is None
    assert "last_step" not in TS_MODEL_REGISTRY
    r.register_torch("broadcast_bug", lambda shape, **kw: nn.Linear(shape[-1], 1))
    with pytest.raises(ValueError, match="one scalar"):
        r.train("ts_forecast", "broadcast_bug", x, y, epochs=1)


def test_report():
    y = np.array([1, 2, 3, 4, 4, 6])
    p = np.array([3, 2, 1, 4, 4, 6])
    keys = pd.DataFrame({"cohort": ["z"]*3 + ["q"]*3, "stage": [1]*6})
    r = correlation_report(y, p, by=keys, metrics={"bias": lambda a, b: (b-a).mean()})
    np.testing.assert_allclose(r.pearson.values, [-1, 1])
    np.testing.assert_allclose(r.spearman.values, [-1, 1])
    assert r.loc[("q", 1), "n"] == 3 and r.bias.sum() == 0.
    assert np.isnan(correlation_report(y, np.ones_like(y)).pearson.iloc[0])
    assert np.isnan(correlation_report(y, p, by=np.arange(6)).spearman).all()
    with pytest.raises(ValueError, match="indexes"):
        correlation_report(pd.Series(y), pd.Series(p)[::-1])
    with pytest.raises(ValueError, match="lengths"):
        correlation_report(y[:-1], p)


@pytest.mark.parametrize("name", ["tstruct", "ctlite", "cpformer", "kgo"])
def test_no_eval_leakage(name):
    rng = np.random.default_rng(6)
    x = rng.normal(size=(18, 11, 3))
    x[2, 0, 0] = np.nan
    y = x[:, -1, 1]
    params = dict(width=8, heads=2, val=(x[12:15], y[12:15]), epochs=1, adapter_size=[3, 4])
    a, p = train(name, x[:12], y[:12], x[15:], **params)
    b, q = train(name, x[:12], y[:12], x[15:]+10, **params)
    assert a["search_results"] == b["search_results"]
    np.testing.assert_allclose(a["mean"], np.nanmean(x[:12], (0, 1)), atol=1e-7)
    assert np.isfinite(p).all() and np.isfinite(q).all()


def test_ctlite_irregular_missingness():
    x = np.random.default_rng(87).normal(size=(12, 5, 3))
    x[:, :, 1] = [0, .24, .37, .41, .85]
    x[0, :, 0] = np.nan
    x[1, 2, 2] = np.nan
    state, p = train("ctlite", x[:9], x[:9, -1, 2], x[9:], time_channel=1, epochs=1)
    assert np.isfinite(p).all()
    from timeseries_config import _transform
    a = torch.from_numpy(_transform(state, x))
    assert torch.isnan(a[0, :, 0]).all()
    enc = state["model"].core
    v = a[..., [0, 2]]
    z = enc.encode(v, a[..., 1], torch.isfinite(v))
    assert z["count"][:2].tolist() == [[0, 5], [5, 4]]
    assert z["origin"][0].item() == pytest.approx(.85)
    x[0, -1, 1] = 1.01
    with pytest.raises(ValueError, match="time_channel"):
        TS_MODEL_REGISTRY["ctlite"]["predict"](state, x)


def test_tstruct_scales():
    x = np.random.default_rng(4).normal(size=(12, 11, 3))
    fit = train("tstruct", x, x[:, -1, 0], patch_len=3, width=7,
                n_layers=2, rank=2, k_structure=5, epochs=1)
    model = fit["model"]
    assert model.left == 1 and model.encoder[0].ts_structure.shape == (5, 4, 4)
    assert model.head.lr_A.shape == (5, 28, 2) and model.head.lr_B.abs().sum() > 0


def test_pretrain_rejects_unsupported():
    x = np.ones((2, 5, 1))
    with pytest.raises(ValueError, match="olio"):
        train("ts_ridge", x, np.arange(2.), pretrain_method="olio")
