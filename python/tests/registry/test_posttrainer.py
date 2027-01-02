"""State continuity and compatibility of PostTrainer with prepared batches."""
import math
from copy import deepcopy

import pytest
import torch
from torch import nn

from posttraining_config import POST_TRAIN_REGISTRY, PostTrainer, train


def test_continuous_adamw_with_dropout():
    X = torch.arange(32, dtype=torch.float32).reshape(8, 4) / 32
    first = dict(X=X, Y=torch.arange(8) % 2)
    second = dict(X=X.flip(0), Y=first["Y"].roll(1))
    policy = nn.Sequential(nn.Dropout(.4), nn.Linear(4, 2))
    split = PostTrainer(policy, method="sft", lr=.01, seed=42)
    whole = PostTrainer(deepcopy(policy), method="sft", lr=.01, seed=42)

    assert split.fit(first) is split
    opt = split.optimizer
    before = split.inference(X)
    assert not before.requires_grad and before.shape == (8, 2)
    torch.testing.assert_close(before, split.inference(X))
    assert split.step == 1

    split.fit(second)
    whole.fit(iter([first, second]))
    assert split.step == whole.step == len(split.history) == 2
    assert split.history == pytest.approx(whole.history)
    assert split.fit_obj["optimizer"] is split.optimizer is opt
    assert all(state["step"].item() == 2 for state in opt.state.values())
    torch.testing.assert_close(split.inference(X), whole.inference(X))
    for left, right in zip(policy.parameters(), whole.fit_obj["model"].parameters()):
        torch.testing.assert_close(left, right)


@pytest.mark.parametrize("name", ["sft", "dpo", "rloo", "napo", "fsds_rloo_napo"])
def test_legacy_train_agreement(name):
    X = torch.eye(8).reshape(4, 2, 8)
    Y = torch.tensor([[0, 1], [1, -100], [1, 0], [0, 1]])
    batch = dict(X=X, Y=Y)
    options = {}
    if name == "dpo":
        ref = -math.log(2) * Y.ne(-100).sum(1)
        batch = dict(chosen=dict(X=X, Y=Y, ref_logp=ref),
                     rejected=dict(X=X, Y=torch.where(Y == -100, Y, 1-Y), ref_logp=ref))
    elif name != "sft":
        batch["rewards"] = [[1., 0.], [0., 0.]]
        if name != "rloo":
            batch.update(old_logp=torch.full((4, 2), -math.log(2)),
                         entropy=[[.5, .5], [.5, 0.], [.2, .6], [.6, .2]])
        if name == "fsds_rloo_napo":
            batch["prompt_id"] = [102, 101]
            risk = {101: math.log(2), 102: .2}
            options = dict(risk_fn=lambda ids: [risk[i] for i in ids], eta=.5)

    policy = nn.Linear(8, 2, bias=False)
    nn.init.zeros_(policy.weight)
    baseline = deepcopy(policy)
    opt = torch.optim.SGD(policy.parameters(), lr=.1, momentum=.9)
    trainer = PostTrainer(policy, method=name, seed=23, optimizer=opt, **options)
    trainer.fit(batch)
    reference, logits = train(POST_TRAIN_REGISTRY[name], batch, X_test=X, model=baseline,
                              optimizer=torch.optim.SGD(baseline.parameters(), lr=.1, momentum=.9),
                              seed=23, **options)
    assert trainer.fit_obj["model"] is policy and trainer.optimizer is opt
    assert trainer.history == pytest.approx(reference["history"])
    torch.testing.assert_close(policy.weight, baseline.weight)
    torch.testing.assert_close(trainer.inference(X), logits)
    assert policy.weight.abs().sum() > 0
    if name == "rloo":
        assert not policy.weight[:, 4:].any()
    if name in ("napo", "fsds_rloo_napo"):
        assert policy.weight[0, 6] < 0
    with pytest.raises(TypeError, match="generate"):
        trainer.inference(X, max_new_tokens=2)
    assert len(trainer.history) == trainer.step == 1


def test_components_and_risk_order(monkeypatch):
    from nn_config import REWARD_REGISTRY, RISK_REGISTRY, ADVANTAGE_REGISTRY, PostTrainer
    from posttraining_config import my_fsds_risk_function

    table = {"b": math.log(2), "a": math.log(4)}
    monkeypatch.setitem(RISK_REGISTRY, "frozen", lambda ids: my_fsds_risk_function(ids, risk_table=table))
    monkeypatch.setitem(REWARD_REGISTRY, "judge", lambda ys, refs: REWARD_REGISTRY["exact_match"](ys, refs))
    monkeypatch.setitem(ADVANTAGE_REGISTRY, "twice", lambda r, **kw: 2 * ADVANTAGE_REGISTRY["rloo"](r))

    batch = dict(X=torch.eye(4), Y=[0, 1, 0, 1], prompt_id=["a", "b"],
                 responses=[["ok", "no"], ["no", "ok"]], references=["ok", "ok"])
    policy = nn.Linear(4, 2)
    trainer = PostTrainer(policy, reward="judge", advantage="twice", risk="frozen")
    expected = torch.tensor([[.5, -.5], [-1., 1.]])
    torch.testing.assert_close(trainer.advantages(batch), expected)
    trainer.fit(batch)
    assert "rewards" not in batch
    assert trainer.step == 1
    for options in [dict(risk_table=table), dict(risk="po_risk", risk_table=table)]:
        other = PostTrainer(policy, reward="judge", advantage="twice", **options)
        torch.testing.assert_close(other.advantages(batch), expected)
    pre = PostTrainer(policy, reward="judge", risk="po_risk")
    torch.testing.assert_close(pre.advantages(dict(batch, po_risk=[math.log(4), math.log(2)])), expected / 2)
    with pytest.raises(ValueError, match="only one"):
        trainer.fit(dict(batch, rewards=torch.ones(2, 2)))
    with pytest.raises(KeyError):
        trainer.fit(dict(batch, prompt_id=["a", "unknown"]))
    assert trainer.step == 1


def test_preference_pair_construction_and_risk():
    from posttraining_config import PREFERENCE_REGISTRY, _prepare_batch
    scores = [[3., 3., 3.], [2., 0., 1.], [1., 2., 3.]]
    indices = PREFERENCE_REGISTRY["hard_negative"](scores)
    assert indices["group_id"].tolist() == [1, 2]
    assert indices["chosen"].tolist() == [0, 2]
    assert indices["rejected"].tolist() == [2, 1]

    X = torch.eye(9)
    policy = nn.Linear(9, 2, bias=False)
    nn.init.zeros_(policy.weight)
    trainer = PostTrainer(policy, method="dpo", preference="best_worst",
                          risk_table={101:math.log(2), 102:0.})
    batch = dict(X=X, Y=torch.zeros(9, dtype=torch.long), ref_logp=[-math.log(2)]*9,
                 rewards=scores, prompt_id=torch.tensor([100, 101, 102]))
    data = _prepare_batch(trainer.config, dict(batch, X=dict(input_ids=X)))
    assert data["prompt_id"] == [101, 102]
    torch.testing.assert_close(data["chosen"]["X"]["input_ids"], X[[3, 8]])
    torch.testing.assert_close(data["rejected"]["X"]["input_ids"], X[[4, 6]])
    trainer.fit(batch)
    assert trainer.history == pytest.approx([.75 * math.log(2)])
    assert not policy.weight[:, :3].any()
    with pytest.raises(ValueError, match="No strict preference"):
        trainer.fit(dict(batch, rewards=torch.ones(3,3)))
    assert trainer.step == 1


def test_shared_objective_and_weights():
    batch = dict(X=torch.eye(8).reshape(4,2,8), Y=torch.zeros(4,2,dtype=torch.long),
                 old_logp=torch.full((4,2),-math.log(2)), entropy=[[0.,0.]]*3+[[1.,0.]],
                 rewards=[[1.,0.],[0.,0.]], prompt_id=["a","b"])
    policy = nn.Linear(8, 2)
    table = dict(a=math.log(2), b=math.log(4))
    base = PostTrainer(policy, method="grpo", advantage="rloo_napo", eta=.5)
    opt = PostTrainer(deepcopy(policy), method="grpo", advantage="rloo_napo", eta=.5,
                      risk="po_risk", risk_table=table)
    preset = PostTrainer(deepcopy(policy), method="fsds_rloo_napo", eta=.5, risk_table=table)
    target = base.advantages(batch) * torch.tensor([[.5],[.25]])
    torch.testing.assert_close(opt.advantages(batch), target)
    torch.testing.assert_close(preset.advantages(batch), target)
    opt.fit(batch)
    preset.fit(batch)
    torch.testing.assert_close(opt.inference(batch["X"]), preset.inference(batch["X"]))
    assert opt.history == pytest.approx(preset.history)


def test_bad_options():
    model = nn.Linear(2, 2)
    with pytest.raises(ValueError, match="preference"):
        PostTrainer(model, method="rloo", preference="hard_negative")
    with pytest.raises(ValueError, match="advantage"):
        PostTrainer(model, method="dpo", advantage="rloo")
    with pytest.raises(ValueError, match="Unknown option"):
        PostTrainer(model, reward="typo")
    with pytest.raises(ValueError, match="risk_fn"):
        PostTrainer(model, risk="none", risk_fn=lambda ids: ids)
