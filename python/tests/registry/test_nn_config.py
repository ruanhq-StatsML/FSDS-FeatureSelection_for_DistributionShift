"""Run both dictionaries through the existing fit APIs and verify actual updates."""
import math
from copy import deepcopy

import numpy as np
import pytest
import torch
from torch import nn

from nn_config import TS_MODEL_REGISTRY, POST_TRAIN_REGISTRY, train_ts, post_train
from nn_config import NN_MODEL_REGISTRY, train as train_nn, predict
from timeseries_config import ModelRegistry, TS_MODEL_REGISTRY as original, train


def test_shared_registry(monkeypatch):
    assert set(NN_MODEL_REGISTRY) == {"ts_forecast", "post_train"}
    assert NN_MODEL_REGISTRY["ts_forecast"] is TS_MODEL_REGISTRY
    assert NN_MODEL_REGISTRY["post_train"] is POST_TRAIN_REGISTRY
    entry = dict(name="constant", fit=lambda X, y, seed: np.mean(y),
                 predict=lambda fit, X: np.full(len(X), fit))
    monkeypatch.setitem(TS_MODEL_REGISTRY, "constant", entry)
    model0 = NN_MODEL_REGISTRY["ts_forecast"]["constant"]
    fitted = train_nn(model0, X_train=np.ones((2, 3, 1)), y_train=[1, 3])
    np.testing.assert_equal(predict(model0, fitted, np.ones((1, 3, 1))), [2.])


def test_unified_time_series():
    model0 = NN_MODEL_REGISTRY["ts_forecast"]["itransformer"]
    X = np.random.default_rng(8).normal(size=(16, 10, 4))
    Y = X[:12, -1, 0]
    params = dict(epochs=1, n_layers=2, width=8, heads=2, seed=42)
    fitted, pred = train_nn(model0, X[:12], Y, X_test=X[12:], **params)
    _, expected = train_ts(model0, X[:12], Y, X[12:], **params)
    np.testing.assert_allclose(pred, expected)
    np.testing.assert_allclose(predict(model0, fitted, X[12:]), pred)


@pytest.mark.parametrize("bad", [None, "sft", TS_MODEL_REGISTRY,
                                dict(fit=None, predict=print),
                                {**TS_MODEL_REGISTRY["patchtst"], **POST_TRAIN_REGISTRY["sft"]}])
def test_invalid_entry(bad):
    with pytest.raises(TypeError, match="NN_MODEL_REGISTRY"):
        train_nn(bad)


def test_time_series_entry():
    assert TS_MODEL_REGISTRY is original and train_ts is train
    assert len(TS_MODEL_REGISTRY) == 18
    model0 = TS_MODEL_REGISTRY["patchtst"]
    assert set(model0) == {"name", "fit", "predict"}
    X = np.random.default_rng(7).normal(size=(16, 10, 4))
    Y = X[:, -1, 0]
    fitted, pred = train_ts(model0, X[:12], Y[:12], X[12:], epochs=1, n_layers=2,
                            width=8, heads=2, adapter_size=4, activation="gelu")
    np.testing.assert_allclose(pred, model0["predict"](fitted, X[12:]))
    assert pred.shape == (4,)


def examples(name):
    X = torch.eye(4)
    Y = torch.tensor([0, 1, 1, 0])
    if name in ("dpo", "simpo"):
        chosen = dict(X=X, Y=Y)
        rejected = dict(X=X, Y=1-Y)
        if name == "dpo":
            chosen.update(ref_logp=torch.full((4,), -math.log(2)))
            rejected.update(ref_logp=torch.full((4,), -math.log(2)))
        return dict(chosen=chosen, rejected=rejected)
    batch = dict(X=X, Y=Y)
    if name in ("grpo", "gspo", "rloo"):
        batch["rewards"] = torch.tensor([[2., 1.], [1., 4.]])
    if name in ("grpo", "gspo", "ppo"):
        batch["old_logp"] = torch.full((4,), -math.log(2))
    if name == "ppo":
        batch["advantages"] = torch.tensor([1., -1., 2., -2.])
    return batch


@pytest.mark.parametrize("name", ["sft", "dpo", "simpo", "ppo", "grpo", "gspo", "rloo"])
def test_direct_and_registry_match(name):
    entry = POST_TRAIN_REGISTRY[name]
    assert set(entry) == {"name", "model_config", "model_fit", "inference"}
    policy = nn.Linear(4, 2, bias=False)
    nn.init.zeros_(policy.weight)
    other = deepcopy(policy)
    third = deepcopy(policy)
    batch = examples(name)
    X = torch.eye(4)
    optimizer = torch.optim.SGD(policy.parameters(), lr=.1)
    fit, pred = post_train(entry, batch, X, model=policy, optimizer=optimizer, seed=7)
    assert fit["optimizer"] is optimizer and fit["model"] is policy
    assert fit["config"]["seed"] == 7 and fit["config"]["name"] == name
    assert len(fit["history"]) == 1 and np.isfinite(fit["history"]).all()
    assert pred.shape == (4, 2) and not pred.requires_grad
    assert pred.abs().sum() > 0
    reg = ModelRegistry(base={}, post_train=POST_TRAIN_REGISTRY)
    assert name in reg.as_r_style_dict("post_train")
    assert name not in reg.as_r_style_dict()
    _, out = reg.train("post_train", name, batch, model=other, seed=7, X_test=X,
                       optimizer=torch.optim.SGD(other.parameters(), lr=.1))
    torch.testing.assert_close(out, pred)
    model0 = NN_MODEL_REGISTRY["post_train"][name]
    fitted, result = train_nn(model0, batch, X_test=X, model=third, seed=7,
                              optimizer=torch.optim.SGD(third.parameters(), lr=.1))
    torch.testing.assert_close(result, pred)
    torch.testing.assert_close(predict(model0, fitted, X), pred)
    torch.testing.assert_close(third.weight, policy.weight)
    assert len(fitted["history"]) == 1
    if name == "rloo":
        # At uniform policy the per-row advantage is reward minus its partner's.
        expected = torch.tensor([1., -1., -3., 3.]) * .1 / 8
        torch.testing.assert_close(policy.weight[batch["Y"], torch.arange(4)], expected)
    if name in ("dpo", "sft"):
        assert fit["history"][0] == pytest.approx(math.log(2))
    if name == "simpo":
        assert fit["history"][0] == pytest.approx(math.log1p(math.exp(.5)))


@pytest.mark.parametrize("name", ["grpo", "gspo", "ppo"])
def test_token_mask_and_clip(name):
    # Two matched sequences with advantages 1 and -1. First sequence has
    # ratios 1.6 and .4, second has .5 with a masked prefix.
    X = torch.zeros((2, 2, 2))
    Y = torch.tensor([[0, 1], [-100, 0]])
    ratio = torch.tensor([[1.6, .4], [1., .5]])
    old = -math.log(2)-ratio.log()
    old[1,0] = float("nan")
    batch = dict(X=X, Y=Y, old_logp=old, rewards=[[1.,0.]], advantages=[1.,-1.])
    p = nn.Linear(2, 2, bias=False)
    fit = post_train(POST_TRAIN_REGISTRY[name], batch, model=p)
    # Geometric mean in GSPO and token-wise clipping both give .8 here.
    assert fit["history"][0] == pytest.approx(0., abs=1e-6)
    old[0,1] = -math.log(2) - math.log(.9)
    fit = post_train(POST_TRAIN_REGISTRY[name], batch, model=p)
    expected = -.2 if name == "gspo" else -.125
    assert fit["history"][0] == pytest.approx(expected, abs=1e-6)


def test_model_fit_and_inference():
    class Policy(nn.Linear):
        def generate(self, x, *, k):
            return self(x).topk(k).indices

    policy = Policy(4, 2)
    entry = POST_TRAIN_REGISTRY["sft"]
    config = entry["model_config"](lr=.01)
    fitted = entry["model_fit"](config, [examples("sft"), examples("sft")], model=policy)
    assert len(fitted["history"]) == 2
    out = entry["inference"](fitted, torch.eye(4), generate=True, k=1)
    assert out.shape == (4, 1)
    torch.testing.assert_close(predict(entry, fitted, torch.eye(4), generate=True, k=1), out)
    custom = ModelRegistry(base={}, post_train=POST_TRAIN_REGISTRY)
    custom["post_train"]["sft"]["name"] = "other"
    assert entry["name"] == "sft"


def test_bad_group_and_invalid_labels():
    model = nn.Linear(4,2)
    batch = examples("rloo")
    batch["rewards"] = torch.arange(4).reshape(4,1)
    with pytest.raises(ValueError, match="rewards"):
        post_train(POST_TRAIN_REGISTRY["rloo"], batch, model=model)
    batch["Y"][0] = -100
    with pytest.raises(ValueError, match="unmasked"):
        post_train(POST_TRAIN_REGISTRY["sft"], batch, model=model)
    with pytest.raises(ValueError, match="batch"):
        post_train(POST_TRAIN_REGISTRY["sft"], [], model=model)
