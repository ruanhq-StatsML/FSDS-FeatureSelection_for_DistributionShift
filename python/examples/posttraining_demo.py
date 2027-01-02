"""From python/ run: python -m examples.posttraining_demo

Synthetic historical audits + fresh two-token rollouts. The repository's
historical_po_score is fitted once, before any current rewards exist.
"""
from copy import deepcopy
from functools import partial

import numpy as np
import torch

from llm_eval.fsds_scores import historical_po_score
from posttraining_config import (
    PostTrainer, RISK_REGISTRY, REWARD_REGISTRY, my_fsds_risk_function,
)

PROMPTS = [101, 102, 103]


def fit_risk_table():
    rng = np.random.default_rng(2026)

    def audit(wave):
        x = rng.uniform(size=(512, 3))
        # The judge is more likely to disagree with a binary gold label
        # in the later wave on prompts with a large first feature.
        gold = rng.integers(2, size=len(x))
        error = rng.random(len(x)) < .08 + wave * .62 * x[:, 0]
        judge = np.where(error, 1 - gold, gold)
        return x, (judge - gold) ** 2

    x_new = np.array([[.35, .3, .6], [.92, .3, .6], [.08, .3, .6]])
    result = historical_po_score(*audit(0), *audit(1), x_new, seed=2026, ntree=150)
    assert result["po_available"]
    return dict(zip(PROMPTS, result["po"].clip(0, 1).tolist()))


@torch.no_grad()
def toy_policy():
    policy = torch.nn.Embedding(8, 8)
    policy.weight.zero_()
    policy.weight[:4, 0] = torch.tensor([0., 1.5, 3., 5.])
    policy.weight[4, 4:] = -1.
    policy.weight[5, 4:] = -5.
    policy.weight[6, :4] = -5.
    return policy


@torch.no_grad()
def rollout(policy, seed):
    """Each prompt has four responses. The first token encodes a binary answer."""
    policy.eval()
    gen = torch.Generator().manual_seed(seed)

    def draw(tokens):
        probs = policy(tokens).softmax(-1)
        return torch.multinomial(probs, 1, generator=gen).flatten()

    prompt = torch.tensor([4, 5, 6]).repeat_interleave(4)
    first = draw(prompt)
    second = draw(first)
    # Both positions predict response tokens. Real padded labels use -100.
    X = torch.stack([prompt, first], 1)
    Y = torch.stack([first, second], 1)
    dist = torch.distributions.Categorical(logits=policy(X))
    return dict(prompt_id=PROMPTS, X=X, Y=Y, entropy=dist.entropy(),
                old_logp=dist.log_prob(Y), responses=(first // 4).reshape(3, 4),
                references=torch.ones(3, dtype=torch.long))


def main():
    table = fit_risk_table()
    RISK_REGISTRY["fsds"] = partial(my_fsds_risk_function, risk_table=table)
    base = toy_policy()
    batch = rollout(base, seed=2026)
    rewards = REWARD_REGISTRY["exact_match"](batch["responses"], batch["references"])
    weights = torch.exp(-torch.tensor(RISK_REGISTRY["fsds"](PROMPTS)))
    print("Prompt IDs", PROMPTS, "\nRewards", rewards)
    print("Fitted risks", table, "\nWeights", weights)

    # The last two use the same clipped loss, base advantages, eta and batches.
    variants = {
        "rloo": dict(method="rloo"),
        "napo": dict(method="napo"),
        "rloo_napo": dict(method="grpo", advantage="rloo_napo", eta=.5),
        "fsds_rloo_napo": dict(method="fsds_rloo_napo", risk="fsds", eta=.5, lam=1.),
    }
    advantages = {}
    for label, options in variants.items():
        trainer = PostTrainer(deepcopy(base), reward="exact_match", lr=.01, **options)
        advantages[label] = trainer.advantages(batch)
        trainer.fit(batch)
        logits = trainer.inference(batch["X"])
        assert torch.isfinite(logits).all() and not logits.requires_grad
        print(label, "\n", advantages[label], "\nFirst loss", trainer.history[0])
        if label == "fsds_rloo_napo":
            torch.testing.assert_close(advantages[label], advantages["rloo_napo"] * weights[:, None])
            # Fresh samples under the updated policy, preserving AdamW state.
            trainer.fit(rollout(trainer.policy, seed=2027))
            print("Steps", trainer.step, "loss history", trainer.history,
                  "logits", tuple(trainer.inference(batch["X"]).shape))
            assert trainer.step == 2

    # Here the frozen reference and rollout policy coincide at the initial step.
    dpo = PostTrainer(deepcopy(base), method="dpo", reward="exact_match", preference="best_worst")
    dpo.fit(dict(batch, ref_logp=batch["old_logp"].sum(1)))
    print("DPO first loss", dpo.history[0])


if __name__ == "__main__":
    main()
