"""Functional training keeps optimizer state and never silently replays rollouts."""
from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR

from posttraining_config import POST_TRAIN_REGISTRY, inference, train, train_epoch


def test_epochs_match_manual_loop_and_legacy_signature():
    batch = dict(X=torch.eye(2), Y=[0, 1])
    model = nn.Linear(2, 2)
    other = deepcopy(model)
    config = POST_TRAIN_REGISTRY["sft"]["model_config"](lr=.2, seed=31)
    fit, out = train(method="sft", train_data=[batch, batch], model=model, n_epoch=3,
                     optimizer=SGD, lr_scheduler=lambda opt: StepLR(opt, 1, gamma=.5),
                     config=config, X_test=batch["X"])
    assert fit["optimizer"].param_groups[0]["lr"] == pytest.approx(.025)
    assert fit["lr_scheduler"].optimizer is fit["optimizer"]
    assert config["seed"] == 31 and len(fit["history"]) == 6
    opt = SGD(other.parameters(), lr=.2)
    scheduler = StepLR(opt, 1, gamma=.5)
    for epoch in range(3):
        partial = train_epoch("sft", [batch, batch], model=other, optimizer=opt,
                              lr_scheduler=scheduler, seed=31 + epoch)
    torch.testing.assert_close(out, inference(partial, batch["X"]))
    torch.testing.assert_close(out, inference(fit, batch["X"]))
    legacy = train(model0=POST_TRAIN_REGISTRY["sft"], train_data=batch, model=model)
    assert len(legacy["history"]) == 1


def test_offline_preference_reuse():
    model = nn.Linear(2, 2)
    side = dict(X=torch.eye(2), ref_logp=[-.7, -.7])
    pairs = dict(chosen=dict(side, Y=[0, 1]), rejected=dict(side, Y=[1, 0]))
    fit = train("dpo", pairs, model=model, n_epoch=2, config=dict(beta=.5))
    assert len(fit["history"]) == 2
    assert all(state["step"].item() == 2 for state in fit["optimizer"].state.values())


def test_rollout_factory_sees_updated_policy_and_epoch():
    model = nn.Linear(2, 2)
    calls = []

    def sample(epoch, policy):
        assert policy is model
        calls.append((epoch, policy.weight.detach().clone()))
        return dict(X=torch.eye(2), Y=[0, 1], rewards=[[1., 0.]])

    fit = train("rloo", sample, model=model, n_epoch=2, lr=.01)
    assert [i for i, _ in calls] == [0, 1] and len(fit["history"]) == 2
    assert not torch.equal(calls[0][1], calls[1][1])


def test_fail_before_first_update():
    model = nn.Linear(2, 2)
    before = model.weight.detach().clone()
    batch = dict(X=torch.eye(2), Y=[0, 1])
    with pytest.raises(ValueError, match="fresh rollouts"):
        train("rloo", batch, model=model, n_epoch=2)
    with pytest.raises(ValueError, match="one-shot"):
        train("sft", iter([batch]), model=model, n_epoch=2)
    with pytest.raises(ValueError, match="n_epoch"):
        train("sft", batch, model=model, n_epoch=0)
    opt = SGD(model.parameters(), lr=.1)
    with pytest.raises(ValueError, match="same optimizer"):
        train("sft", batch, model=model, optimizer=SGD, lr_scheduler=StepLR(opt, 1))
    torch.testing.assert_close(before, model.weight)
