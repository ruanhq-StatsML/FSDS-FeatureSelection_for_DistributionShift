"""One entry point, with the same training result through the factory and the dict."""
from functools import partial

import numpy as np
import pytest
import torch
from torch import nn
from torch.optim.lr_scheduler import StepLR

import timeseries_config as ts
from nn_config import POST_TRAIN_REGISTRY, ModelRegistry, train, train_epoch, inference


def panel():
    X = torch.randn(24, 10, 4, generator=torch.Generator().manual_seed(19))
    return X, X[:, -1, 0] - .4 * X[:, -2, 1]


@pytest.mark.parametrize("name", ["patchtst", "itransformer", "transformer"])
def test_public_train_and_inference(name):
    X, y = panel()
    config = dict(width=8, heads=2, n_layers=2, lr=.004, batch_size=5, seed=42)
    args = dict(n_epoch=3, optimizer=torch.optim.AdamW,
                lr_scheduler=partial(StepLR, step_size=1, gamma=.5), config=config)
    fit = train(method=name, X_train=X[:20], y_train=y[:20], **args)
    pred = inference(fit, X[20:])
    assert fit["lr_history"] == pytest.approx([.004, .002, .001])
    assert len(fit["history"]) == 3 and np.isfinite(fit["history"]).all()
    assert fit["shape"] == (10,4) and pred.shape == (4,)
    assert config["lr"] == .004 and "n_epoch" not in config
    reg = ModelRegistry(base={})
    other = reg.train("ts_forecast", name, X[:20], y[:20], **args)
    np.testing.assert_allclose(pred, reg.inference("ts_forecast", name, other, X[20:]))
    np.testing.assert_allclose(fit["mean"], X[:20].double().mean((0,1)).numpy())


def test_train_epoch_in_isolation():
    X, y = panel()
    model = nn.Sequential(nn.Flatten(), nn.Linear(40, 1), nn.Flatten(0))
    before = model[1].weight.detach().clone()
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    error = train_epoch(model, X, y[:,None], opt, batch_size=7)
    assert 0 < error < float("inf")
    assert not torch.equal(before, model[1].weight)
    with pytest.raises(ValueError, match="N,T,D"):
        train_epoch(model, X[:,:,0], y, opt)


def test_custom_registry_epoch_and_grid():
    X, y = panel()
    reg = ModelRegistry(base={})
    reg.register_torch("custom", lambda shape, **kw: nn.Sequential(
        nn.Flatten(), nn.Linear(shape[0]*shape[1], 1), nn.Flatten(0)))
    options = dict(n_epoch=2, lr=.02, batch_size=8, optimizer=torch.optim.SGD,
                   lr_scheduler=lambda opt: StepLR(opt, 1, gamma=.1))
    fitted = train(reg["ts_forecast"]["custom"], X, y, **options)
    assert inference(fitted, X).shape == (24,)
    assert fitted["lr_history"] == pytest.approx([.02, .002])
    cfg = dict(n_layers=[1,2], width=8, heads=2, val=(X[18:],y[18:]))
    fit = ts.train("itransformer", X[:18], y[:18], config=cfg, **options)
    assert fit["best_epoch"] in (1,2) and len(fit["search_results"]) == 2
    assert fit["lr_history"] == pytest.approx([.02, .002])


def test_backwards_compatible_keywords():
    X, y = panel()
    original = ts.train(model="gru", X_train=X, y_train=y, epochs=2)
    other = train("gru", X, y, n_epoch=2)
    np.testing.assert_allclose(inference(other,X), ts.inference(original,X))
    with pytest.raises(ValueError, match="n_epoch"):
        train("gru", X, y, n_epoch=0)
    with pytest.raises(ValueError, match="only one"):
        train("gru", X, y, n_epoch=2, epochs=3)
    with pytest.raises(TypeError, match="factory"):
        train("gru", X, y, optimizer=torch.optim.SGD(nn.Linear(1,1).parameters(), lr=.01))


def test_both_post_paths_with_fresh_batches():
    def batches(epoch, policy):
        return dict(X=torch.eye(4), Y=[0,1,0,1], rewards=[[1.,0.],[0.,1.]])
    args = dict(n_epoch=2, optimizer=torch.optim.SGD, config=dict(lr=.1),
                lr_scheduler=partial(StepLR, step_size=1, gamma=.5))
    fit = train("rloo", batches, model=nn.Linear(4,2), **args)
    assert inference(fit, torch.eye(4)).shape == (4,2)
    reg = ModelRegistry(base={}, post_train=POST_TRAIN_REGISTRY)
    state = reg.train("post_train","rloo",batches,model=nn.Linear(4,2),**args)
    for obj in (fit,state):
        assert len(obj["history"]) == 2
        assert obj["optimizer"].param_groups[0]["lr"] == pytest.approx(.025)
