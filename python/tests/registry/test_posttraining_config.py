"""Analytical and optimizer checks for post-training via the unified interface."""
import math

import pytest
import torch
from torch import nn

from nn_config import NN_MODEL_REGISTRY, train
from posttraining_config import (
    POST_TRAIN_REGISTRY, _clipped_loss, _group_advantage, _prefix_advantage,
    _sae_contrast, mpg_select_pair,
)


def _preference_batch():
    # Uniform policy and frozen references yield rewards (.4,-.6), (.2,-.2).
    X = torch.eye(2)
    return dict(
        chosen = dict(X=X, Y=[0, 0], ref_logp=-math.log(2) - torch.tensor([.4, -.6])),
        rejected = dict(X=X, Y=[1, 1], ref_logp=-math.log(2) - torch.tensor([.2, -.2])),
        weights = torch.tensor([.2, .8], requires_grad=True),
        verifier_margin = [.3, -.3], pair_scale = [2., .5], selected = [True, False],
    )


def _nll(gap):
    return math.log1p(math.exp(-gap))


_base = (_nll(.2) + _nll(-.4)) / 2


@pytest.mark.parametrize("name,params,expected", [
    ("te_dpo", dict(entropy_target=.3, entropy_weight=.2), _base + .2*(math.log(2)-.3)**2),
    ("h_dpo", {}, (_nll(.1) + _nll(-.8)) / 2),
    ("lcpo", dict(gamma=.5, penalty=2.), _base + .2),
    ("cpw", dict(verifier_coef=1.), (.2*_nll(.5) + .8*_nll(-.7))/2),
    ("mpg_dpo", {}, _nll(.2)),
])
def test_preference_objectives(name, params, expected):
    batch = _preference_batch()
    model = nn.Linear(2, 2, bias=False)
    nn.init.zeros_(model.weight)
    fit, pred = train(POST_TRAIN_REGISTRY[name], batch, torch.eye(2),
                      model=model, beta=1., lr=.01, **params)
    assert fit["history"] == pytest.approx([expected])
    assert pred.abs().sum() > 0 and batch["weights"].grad is None
    if name == "mpg_dpo":
        assert pred[1].abs().sum() == 0


def test_entropy_averaged_over_valid_preferred_tokens_per_response():
    X = torch.tensor([[[0., 0.], [10., -10.]], [[1., -1.], [0., 0.]]])
    model = nn.Linear(2, 2, bias=False)
    nn.init.eye_(model.weight)
    data = dict(X=X, Y=[[0, -100], [0, 0]], ref_logp=[-1., -1.])
    fit = train(POST_TRAIN_REGISTRY["te_dpo"], dict(chosen=data, rejected=data),
                model=model, entropy_target=0., entropy_weight=1.)
    h1 = math.log(2)
    h2 = math.log1p(math.exp(-2)) + 2 / (1 + math.exp(2))
    assert fit["history"][0] == pytest.approx(h1 + (h1**2 + ((h1+h2)/2)**2)/2)


@pytest.mark.parametrize("name,field,value", [
    ("h_dpo", "pair_scale", [0., 1.]),
    ("cpw", "weights", [-.1, 1.]),
    ("cpw", "verifier_margin", [1.]),
    ("mpg_dpo", "selected", [False, False]),
])
def test_bad_pair_metadata(name, field, value):
    batch = _preference_batch()
    batch[field] = value
    with pytest.raises(ValueError, match=field):
        train(POST_TRAIN_REGISTRY[name], batch, model=nn.Linear(2, 2))


def test_mpg_selector():
    # First two candidates disagree, both dominate the third.
    scores = torch.tensor([[1., 3.], [3., 1.], [0., 0.]])
    diff = scores[:, None] - scores[None]
    assert set(mpg_select_pair(diff - .1, diff + .1)) == {0, 1}
    with pytest.raises(ValueError, match="Resample"):
        mpg_select_pair(diff[:, :, :1], diff[:, :, :1])


def test_prefix_counts():
    mask = torch.ones(4, 3, dtype = torch.bool)
    mask[:, 0] = False
    n = [[4, 3, 1]] * 3 + [[4, 1, 1]]
    adv = _prefix_advantage([[1, 1, 1, 0]], n, mask)
    torch.testing.assert_close(adv, torch.tensor([[0., .75, .25]] * 3 + [[0., -.75, -.75]]))
    with pytest.raises(ValueError, match = "descendant_count"):
        _prefix_advantage([[1, 1, 1, 0]], n, ~mask)


def test_sae_contrast():
    phi = torch.tensor([[[1., 0.]]] * 2 + [[[0., 1.]]] * 2, requires_grad = True)
    r = torch.tensor([[1., 1., 0., 0.]])
    mask = torch.ones(4, 1, dtype = torch.bool)
    scores = _sae_contrast(phi, r, mask, .05)
    torch.testing.assert_close(scores, torch.tensor([[1.], [1.], [-1.], [-1.]]))
    assert not scores.requires_grad
    # After excluding the current rollout, a pair has no two-sided contrast.
    assert not _sae_contrast(phi, r.reshape(2, 2), mask, .05).any()


@pytest.mark.parametrize("name", ["saepo", "rlpgr", "prefix_credit"])
def test_credit_update(name):
    batch = dict(X = torch.eye(8).reshape(4, 2, 8),
                 Y = torch.tensor([[0, 0], [0, -100], [1, 1], [1, -100]]),
                 rewards = [[1., 1., 0., 0.]])
    if name == "prefix_credit":
        batch["descendant_count"] = [[2, 1]] * 4
    else:
        batch["old_logp"] = torch.full((4, 2), -math.log(2))
        if name == "saepo":
            batch["sae_features"] = torch.eye(2).repeat_interleave(2, 0)[:, None].expand(4, 2, 2)
        else:
            batch["pdg_delta"] = [[.5, -.5], [0., 0.], [1., -.5], [.5, 0.]]
    policy = nn.Linear(8, 2, bias = False)
    nn.init.zeros_(policy.weight)
    opt = torch.optim.SGD(policy.parameters(), lr = .1)
    fit = train(POST_TRAIN_REGISTRY[name], batch, model = policy, optimizer = opt)
    assert fit["history"][0] == pytest.approx(.2 / 6 if name == "rlpgr" else 0., abs = 1e-6)
    # At uniform logits and ratio 1, the gradient of log p(class=0) is 1/2.
    expected = {"saepo": 3. / 8, "rlpgr": 1.1 / 6, "prefix_credit": .75 / 4}
    assert policy.weight[0, 0].item() == pytest.approx(.05 * expected[name])
    assert not policy.weight[:, [3, 7]].any()


def test_existing_and_new_methods():
    expected = {
        "sft", "dpo", "simpo", "ppo", "rloo", "grpo", "gspo",
        "te_dpo", "h_dpo", "lcpo", "cpw", "mpg_dpo",
        "napo", "mcpo", "saepo", "rlpgr", "prefix_credit",
        "dapo", "napo_mcpo", "fsds_rloo_napo",
    }
    assert expected <= POST_TRAIN_REGISTRY.keys()
    assert NN_MODEL_REGISTRY["post_train"] is POST_TRAIN_REGISTRY
    for name in expected:
        entry = POST_TRAIN_REGISTRY[name]
        assert entry["model_config"]()["name"] == name
        assert all(callable(entry[k]) for k in ("model_config", "model_fit", "inference"))
    with pytest.raises(TypeError, match="lam"):
        POST_TRAIN_REGISTRY["napo"]["model_config"](lam=2.)


def test_post_registry_extension(monkeypatch):
    from timeseries_config import ModelRegistry
    reg = ModelRegistry(base={})
    reg.register("post_train", "local_sft", POST_TRAIN_REGISTRY["sft"])
    post = NN_MODEL_REGISTRY["post_train"]
    monkeypatch.setitem(post, "local_sft", reg.as_r_style_dict("post_train")["local_sft"])
    batch = dict(X=torch.eye(2), Y=[0, 1])
    fit = train(post["local_sft"], batch, model=nn.Linear(2, 2))
    assert len(fit["history"]) == 1


def test_mixed_all_negative_and_positive_prompts():
    r = torch.tensor([[1., 0., 0., 0.], [0.] * 4, [1.] * 4])
    mask = torch.tensor([[False, True, True]] * 12)
    # For 2 valid tokens, driver d = 2*ppl_1 / (ppl_1 + ppl_2).
    entropy = torch.zeros(12, 3)
    entropy[:, 0] = torch.nan
    d = torch.tensor([1., 1.2, 1.4, 1.8])
    entropy[4:8, 1] = (d / (2 - d)).log()
    batch = dict(entropy=entropy, po_risk=[math.log(2), -1., 0.])
    cfg = POST_TRAIN_REGISTRY["fsds_rloo_napo"]["model_config"](eta=.5)
    adv = _group_advantage(cfg, r, mask, batch).view_as(r)
    expected = torch.tensor([[.5, -1/6, -1/6, -1/6], [0., -.125, -.25, -.5], [0.] * 4])
    torch.testing.assert_close(adv, expected)
    cfg = POST_TRAIN_REGISTRY["napo"]["model_config"]()
    adv = _group_advantage(cfg, r, mask, batch).view_as(r)
    torch.testing.assert_close(adv[0], torch.tensor([3., -1., -1., -1.]) / math.sqrt(3))
    torch.testing.assert_close(adv[1], 2 * expected[1])
    assert not adv[2].any()
    batch["entropy"].zero_()
    assert not _group_advantage(cfg, r, mask, batch).view_as(r)[1].any()


def test_mcpo_preserves_per_response_mean_and_ignores_padding():
    config = POST_TRAIN_REGISTRY["mcpo"]["model_config"]()
    r = torch.tensor([[1., 0.]])
    mask = torch.tensor([[True, True, False]] * 2)
    adv = _group_advantage(config, r, mask, dict(margin=[[.3, .9, math.nan]] * 2))
    torch.testing.assert_close(adv, torch.tensor([[1.6, .4, 0.], [-.4, -1.6, 0.]]))
    torch.testing.assert_close(adv.sum(1)/2, torch.tensor([1., -1.]))


def test_dapo_token_clipping():
    cfg = POST_TRAIN_REGISTRY["dapo"]["model_config"]()
    mask = torch.tensor([[True, True], [True, False]])
    lp = torch.full((2, 2), -2.)
    old = lp - torch.tensor([[2., 1.], [.4, math.nan]]).log()
    loss = _clipped_loss(cfg, lp, mask, torch.tensor([[1.], [-1.]]), dict(old_logp=old))
    assert loss.item() == pytest.approx(-(1.28 + 1 - .8)/3)
    with pytest.raises(ValueError, match="Resample"):
        _group_advantage(cfg, torch.ones((1, 2)), mask, {})


@pytest.mark.parametrize("name", ["dapo", "napo", "mcpo", "napo_mcpo", "fsds_rloo_napo"])
def test_rollout_optimizer_step(name):
    entry = NN_MODEL_REGISTRY["post_train"][name]
    policy = nn.Linear(8, 2, bias=False)
    nn.init.zeros_(policy.weight)
    X = torch.eye(8).reshape(4, 2, 8)
    batch = dict(X=X, Y=torch.zeros((4, 2), dtype=torch.long),
                 rewards=[[1., 0.], [0., 1.] if name == "dapo" else [0., 0.]],
                 old_logp=torch.full((4, 2), -math.log(2), requires_grad=True),
                 entropy=[[0., 0.]] * 3 + [[.6, 0.]], margin=[[.3, .9]] * 4)
    params = {}
    if name == "fsds_rloo_napo":
        table = {"p0": math.log(2), "p1": 0.}
        batch["prompt_id"] = list(table)
        params["risk_fn"] = lambda ids: [table[key] for key in ids]
    fit, out = train(entry, batch, X_test=X, model=policy,
                     optimizer=torch.optim.SGD(policy.parameters(), lr=.1), **params)
    assert out.shape == (4, 2, 2) and not out.requires_grad
    assert batch["old_logp"].grad is None and math.isfinite(fit["history"][0])
    assert policy.weight[0, 0] > 0 and policy.weight[0, 2] < 0
    if "napo" in name:
        assert policy.weight[0, 6] < 0
    if name == "fsds_rloo_napo":
        assert policy.weight[0, 0].item() == pytest.approx(.1 * .5 * .5 / 8)
        with pytest.raises(ValueError, match="only one"):
            train(entry, dict(batch, po_risk=[0., 0.]), model=policy, **params)
