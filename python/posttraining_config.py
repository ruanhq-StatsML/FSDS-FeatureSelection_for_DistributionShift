"""PyTorch post-training on pre-batched data. The caller owns the policy and rollouts.

A batch has X (model inputs) and Y (aligned class/token IDs, -100 to ignore).
For a causal LM, shift labels and mask the prompt before calling train.
Policy objectives consume frozen rollout statistics. PPO is actor-only.
"""
from collections.abc import Mapping
from functools import partial
import math

import torch
import torch.nn.functional as F

__all__ = ["POST_TRAIN_REGISTRY", "train"]


def _config(name, *, seed = 20270101, lr = 1e-5, beta = 0.1, gamma = 0.5, clip = 0.2):
    if not all(map(math.isfinite, (lr, beta, gamma, clip))) or lr <= 0 or beta <= 0 or not 0 < clip < 1:
        raise ValueError("Use finite lr > 0, beta > 0, gamma and 0 < clip < 1")
    return dict(name = name, seed = int(seed), lr = lr, beta = beta, gamma = gamma, clip = clip)


def _forward(model, X):
    out = model(**X) if isinstance(X, Mapping) else model(X)
    return getattr(out, "logits", out)


def _logp(model, batch):
    logits = _forward(model, batch["X"])
    Y = torch.as_tensor(batch["Y"], device = logits.device)
    if Y.ndim not in (1, 2) or logits.shape[:-1] != Y.shape or not Y.numel():
        raise ValueError("Expected logits [N,C] or [N,T,C] with aligned Y")
    if Y.is_floating_point() or Y.is_complex():
        raise ValueError("Y must contain integer class IDs")
    mask = Y.ne(-100).reshape(len(Y), -1)
    if not mask.any(dim = 1).all():
        raise ValueError("Each response needs at least one unmasked token")
    nll = F.cross_entropy(logits.float().flatten(0, -2), Y.long().reshape(-1),
                          ignore_index = -100, reduction = "none")
    return -nll.reshape_as(mask), mask


def _frozen(value, like):
    return torch.as_tensor(value, device = like.device, dtype = like.dtype).detach()


def _loss(config, model, batch):
    name = config["name"]
    if name in ("dpo", "simpo"):
        scores = []
        for key in ("chosen", "rejected"):
            data = batch[key]
            lp, mask = _logp(model, data)
            score = lp.sum(1)
            if name == "dpo":
                ref = _frozen(data["ref_logp"], score)
                if ref.shape != score.shape:
                    raise ValueError("ref_logp must contain a sequence log probability per row")
                score = score - ref
            else:
                score = score / mask.sum(1)
            scores.append(score)
        if scores[0].shape != scores[1].shape:
            raise ValueError("Responses must be paired")
        gap = config["beta"] * (scores[0] - scores[1])
        return -F.logsigmoid(gap - (config["gamma"] if name == "simpo" else 0.)).mean()

    lp, mask = _logp(model, batch)
    if name == "sft":
        return -lp[mask].mean()

    if name == "ppo":
        adv = _frozen(batch["advantages"], lp)
        if adv.shape == (len(lp),):
            adv = adv[:, None]
        if adv.shape not in ((len(lp), 1), lp.shape):
            raise ValueError("advantages must have shape [N] or [N,T]")
    else:
        r = _frozen(batch["rewards"], lp)
        if r.ndim != 2 or r.shape[1] < 2 or r.numel() != len(lp):
            raise ValueError("Provide rewards [B,G] with G >= 2 and B*G response rows")
        if name == "rloo":
            baseline = (r.sum(1, keepdim = True) - r) / (r.shape[1] - 1)
            return -((r - baseline).reshape(-1) * lp.sum(1)).mean()
        adv = (r - r.mean(1, keepdim = True)) / r.std(1, keepdim = True, unbiased = False).clamp_min(1e-8)
        adv = adv.reshape(-1, 1)

    old = _frozen(batch["old_logp"], lp)
    if lp.size(1) == 1 and old.shape == (len(lp),):
        old = old[:, None]
    if old.shape != lp.shape:
        raise ValueError("old_logp must match the token log probabilities")
    delta = (lp - old).masked_fill(~mask, 0.)
    if name == "gspo":
        delta = delta.sum(1, keepdim = True) / mask.sum(1, keepdim = True)
    ratio = delta.exp()
    clipped = ratio.clamp(1 - config["clip"], 1 + config["clip"])
    objective = torch.minimum(ratio * adv, clipped * adv)
    if name == "gspo":
        return -objective.mean()
    return -((objective * mask).sum(1) / mask.sum(1)).mean()


def _fit(config, train_data, *, model, optimizer = None):
    """Update the supplied model in place, once per batch. No implicit replay."""
    if optimizer is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr = config["lr"], weight_decay = 0.)
    batches = [train_data] if isinstance(train_data, Mapping) else train_data
    history = []
    devices = sorted({p.device.index for p in model.parameters() if p.is_cuda})
    with torch.random.fork_rng(devices = devices):
        torch.random.default_generator.manual_seed(config["seed"])
        for i in devices:
            torch.cuda.default_generators[i].manual_seed(config["seed"])
        for batch in batches:
            model.train()
            optimizer.zero_grad(set_to_none = True)
            loss = _loss(config, model, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite post-training loss")
            loss.backward()
            optimizer.step()
            history.append(loss.item())
    if not history:
        raise ValueError("Supply at least one training batch")
    model.eval()
    return dict(model = model, config = config, optimizer = optimizer, history = history)


@torch.inference_mode()
def _inference(fit_obj, X_new, *, generate = False, **kwargs):
    model = fit_obj["model"].eval()
    if generate:
        if isinstance(X_new, Mapping):
            return model.generate(**X_new, **kwargs)
        return model.generate(X_new, **kwargs)
    if kwargs:
        raise TypeError("Generation options require generate=True")
    return _forward(model, X_new)


POST_TRAIN_REGISTRY = {
    name: dict(name = name, model_config = partial(_config, name),
               model_fit = _fit, inference = _inference)
    for name in ("sft", "dpo", "simpo", "ppo", "rloo", "grpo", "gspo")
}


def train(model0, train_data, X_test = None, *, model, seed = 20270101,
          optimizer = None, inference_kwargs = None, **params):
    """Same three calls as ModelRegistry.train('post_train', ...)."""
    config = model0["model_config"](seed = seed, **params)
    options = {} if optimizer is None else {"optimizer": optimizer}
    fit_obj = model0["model_fit"](config, train_data, model = model, **options)
    if X_test is None:
        return fit_obj
    Y_pred = model0["inference"](fit_obj, X_test, **(inference_kwargs or {}))
    return fit_obj, Y_pred
