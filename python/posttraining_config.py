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

__all__ = ["POST_TRAIN_REGISTRY", "train", "mpg_select_pair"]


def _config(name, *, seed = 20270101, lr = 1e-5, beta = 0.1, gamma = 0.5, clip = 0.2, **options):
    extra = options.keys() - _DEFAULTS[name].keys()
    if extra:
        raise TypeError(f"Unsupported {name} options: {sorted(extra)}")
    params = {**_DEFAULTS[name], **options}
    if not all(map(math.isfinite, (lr, beta, gamma, clip))) or lr <= 0 or beta <= 0 or not 0 < clip < 1:
        raise ValueError("Use finite lr > 0, beta > 0, gamma and 0 < clip < 1")
    return dict(name = name, seed = int(seed), lr = lr, beta = beta, gamma = gamma, clip = clip, **params)


def _forward(model, X):
    out = model(**X) if isinstance(X, Mapping) else model(X)
    return getattr(out, "logits", out)


def _logp(model, batch, *, return_entropy = False):
    logits = _forward(model, batch["X"])
    Y = torch.as_tensor(batch["Y"], device = logits.device)
    if Y.ndim not in (1, 2) or logits.shape[:-1] != Y.shape or not Y.numel():
        raise ValueError("Expected logits [N,C] or [N,T,C] with aligned Y")
    if Y.is_floating_point() or Y.is_complex():
        raise ValueError("Y must contain integer class IDs")
    mask = Y.ne(-100).reshape(len(Y), -1)
    if not mask.any(dim = 1).all():
        raise ValueError("Each response needs at least one unmasked token")
    targets = Y.long().reshape(-1)
    if return_entropy:
        log_probs = F.log_softmax(logits.float(), dim = -1)
        nll = F.nll_loss(log_probs.flatten(0, -2), targets, ignore_index = -100, reduction = "none")
        terms = log_probs.exp() * log_probs.masked_fill(log_probs.isneginf(), 0.)
        entropy = -terms.sum(-1).reshape_as(mask)
        return -nll.reshape_as(mask), mask, entropy.masked_fill(~mask, 0.).sum(1) / mask.sum(1)
    nll = F.cross_entropy(logits.float().flatten(0, -2), targets, ignore_index = -100, reduction = "none")
    return -nll.reshape_as(mask), mask


def _frozen(value, like):
    return torch.as_tensor(value, device = like.device, dtype = like.dtype).detach()


_PREF_DEFAULTS = {
    "te_dpo": dict(entropy_target = 1., entropy_weight = .1),
    "h_dpo": {},
    "lcpo": dict(penalty = 1.),
    "cpw": dict(verifier_coef = 1.),
    "mpg_dpo": {},
}


@torch.no_grad()
def mpg_select_pair(lcb, ucb):
    """MPG-DPO, arXiv:2611.22210 eqs. 5–6. Bounds [M,M,K] favor i over j.

    Supply confidence bounds from the current cone. Query a label on the
    returned pair before training. Resample if fewer than two survive.
    """
    lo = torch.as_tensor(lcb)
    hi = torch.as_tensor(ucb, device = lo.device)
    if lo.ndim != 3 or lo.shape != hi.shape or lo.size(0) != lo.size(1) or not lo.numel():
        raise ValueError("Provide lcb and ucb of shape [M,M,K]")
    if not (torch.isfinite(lo) & torch.isfinite(hi) & (lo <= hi)).all():
        raise ValueError("Bounds must be finite and ordered")
    other = ~torch.eye(len(lo), dtype = torch.bool, device = lo.device)
    keep = ~((lo.amin(-1) > 0) & other).any(0)
    if keep.sum() < 2:
        raise ValueError("Resample candidates, fewer than two survive")
    score = torch.minimum(lo.amax(-1), -hi.amin(-1)).double()
    valid = other & keep[:, None] & keep[None, :]
    return divmod(int(score.masked_fill(~valid, -torch.inf).argmax()), len(lo))


def _pair_vector(data, key, like):
    value = _frozen(data[key], like)
    if value.shape != like.shape or not torch.isfinite(value).all():
        raise ValueError(f"{key} requires a finite vector of length {len(like)}")
    return value


def _preference_loss(config, model, batch):
    """Pairwise objectives. Offline side information is detached."""
    name = config["name"]
    rewards = []
    for key in ("chosen", "rejected"):
        data = batch[key]
        if name == "te_dpo" and key == "chosen":
            lp, mask, entropy = _logp(model, data, return_entropy = True)
        else:
            lp, mask = _logp(model, data)
        score = lp.sum(1)
        if name == "simpo":
            score = score / mask.sum(1)
        else:
            score = score - _pair_vector(data, "ref_logp", score)
        rewards.append(score)
    chosen, rejected = rewards
    if chosen.shape != rejected.shape:
        raise ValueError("Responses must be paired")
    gap = config["beta"] * (chosen - rejected)
    if name == "simpo":
        gap = gap - config["gamma"]
    if name == "h_dpo":  # Heteroscedastic likelihood with given scales, arXiv:2612.30134
        scale = _pair_vector(batch, "pair_scale", gap)
        if (scale <= 0).any():
            raise ValueError("pair_scale must be positive")
        gap = gap / scale
    if name == "cpw":  # CPW+ with offline calibrated weights, arXiv:2612.30959 eqs. 8, 12
        weight = _pair_vector(batch, "weights", gap)
        if (weight < 0).any() or (weight > 1).any() or not weight.any():
            raise ValueError("Use weights in [0,1] with positive sum")
        gap = gap + config["verifier_coef"] * _pair_vector(batch, "verifier_margin", gap)
        return -(weight * F.logsigmoid(gap)).mean()
    if name == "mpg_dpo":
        selected = torch.as_tensor(batch["selected"], device = gap.device)
        if selected.dtype != torch.bool or selected.shape != gap.shape or not selected.any():
            raise ValueError("selected must be a boolean vector retaining at least one pair")
        gap = gap[selected]
    loss = -F.logsigmoid(gap).mean()
    if name == "te_dpo":  # arXiv:2612.03195 eqs. 6–8
        target, weight = config["entropy_target"], config["entropy_weight"]
        if not (0 <= target < math.inf and 0 <= weight < math.inf):
            raise ValueError("entropy_target and entropy_weight must be finite and nonnegative")
        loss = loss + weight * (entropy - target).square().mean()
    if name == "lcpo":  # arXiv:2612.30352 eq. 12, hinge after batch averaging
        if not 0 < config["gamma"] < 1 or not 0 <= config["penalty"] < math.inf:
            raise ValueError("LCPO needs 0 < gamma < 1 and a finite nonnegative penalty")
        violation = config["beta"] * (config["gamma"] * rejected - chosen).mean()
        loss = loss + config["penalty"] * F.relu(violation)
    return loss


_CREDIT_DEFAULTS = {
    "saepo": dict(alpha = 2., tau = .05),
    "rlpgr": dict(alpha = .2),
    "prefix_credit": {},
}


def _prefix_advantage(rewards, descendant_count, mask):
    """Centered on-policy correction on expanded paths, arXiv:2612.50673 §3.

    Each copy of an actual shared draw has its tree's descendant count.
    Exclude the fully shared stem from the loss. Do not infer reuse from text.
    """
    r = torch.as_tensor(rewards, device = mask.device, dtype = torch.float32).detach()
    if r.ndim != 2 or r.shape[1] < 2 or r.numel() != len(mask):
        raise ValueError("Expected rewards [B,G] with G >= 2 and B*G response rows")
    g = r.shape[1]
    n = _frozen(descendant_count, r)
    if n.shape != mask.shape or not ((n >= 1) & (n < g) & (n == n.round()))[mask].all():
        raise ValueError("descendant_count must match mask, with 1 <= n < G on each scored token")
    centered = (r - r.mean(1, keepdim = True)).reshape(-1, 1)
    return (centered * (g - 1) / (g - n.masked_fill(~mask, 1))).masked_fill(~mask, 0.)


def _sae_contrast(features, rewards, mask, tau):
    """SAEPO eqs. 10–13, arXiv:2611.29936. Caller supplies frozen SAE activations."""
    if features.ndim != 3 or features.shape[:2] != mask.shape or not features.shape[2]:
        raise ValueError("Expected sae_features [N,T,D] aligned to response tokens")
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be finite and positive")
    B, G = rewards.shape
    T = mask.shape[1]
    phi = F.normalize(features.detach().masked_fill(~mask[..., None], 0.), dim = -1)
    valid = mask.view(B, G, T)
    others = ~torch.eye(G, device = rewards.device, dtype = torch.bool)
    pos = others & rewards[:, None, :].bool()
    neg = others & ~rewards[:, None, :].bool()
    defined = valid & (pos.any(-1) & neg.any(-1))[..., None]
    weights = pos / pos.sum(-1, keepdim = True).clamp_min(1)
    weights -= neg / neg.sum(-1, keepdim = True).clamp_min(1)
    scores = torch.zeros_like(valid, dtype = phi.dtype)
    # Bound temporary memory for token alignment. No [B,G,G,T,T] tensor.
    for q, group in enumerate(phi.reshape(B, G, T, -1)):
        align = []
        for x in group.flatten(0, 1).split(max(1, (1 << 20) // (G * T))):
            sim = x @ group.transpose(1, 2)
            att = (sim / tau).masked_fill(~valid[q, :, None, :], -torch.inf).softmax(-1)
            align.append((att * sim).sum(-1))
        matches = torch.cat(align, 1).reshape(G, G, T)
        balance = 2 * torch.minimum(rewards[q].mean(), 1 - rewards[q].mean())
        scores[q] = balance * (matches * weights[q].T[..., None]).sum(0)
    out = torch.zeros_like(scores)
    raw = scores[defined]
    if raw.numel():
        out[defined] = (raw - raw.mean()) / (raw.std(unbiased = False) + 1e-8)
    return out.reshape_as(mask)


def _credit_loss(config, model, batch):
    lp, mask = _logp(model, batch)
    name = config["name"]
    r = _frozen(batch["rewards"], lp)
    if name == "prefix_credit":
        adv = _prefix_advantage(r, batch["descendant_count"], mask)
        return -(adv * lp).sum(1).mean()

    if (r.ndim != 2 or r.shape[1] < 2 or r.numel() != len(lp)
            or not ((r == 0) | (r == 1)).all()):
        raise ValueError("Provide binary rewards [B,G] with G >= 2 and B*G response rows")
    alpha = config["alpha"]
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    adv = (r - r.mean(1, keepdim = True)) / (r.std(1, keepdim = True, unbiased = False) + 1e-8)
    adv = adv.reshape(-1, 1)
    if name == "saepo":
        features = _frozen(batch["sae_features"], lp)
        adv = adv + alpha * _sae_contrast(features, r, mask, config["tau"])
    else:
        # arXiv:2612.36261 eqs. 2,5,6. Caller expands graph roles to token offsets.
        delta = _frozen(batch["pdg_delta"], lp)
        if alpha >= 2 or delta.shape != mask.shape or not torch.isin(
                delta[mask], lp.new_tensor([-.5, 0., .5, 1.])).all():
            raise ValueError("RLPgR requires alpha < 2 and pdg_delta [N,T] in {-0.5,0,0.5,1}")
        adv = adv * (1 + alpha * delta.masked_fill(~mask, 0.))
    return _clipped_loss(config, lp, mask, adv, batch)


# Frozen rollout statistics follow the same row order as X and Y.
_NAPO = dict(early_frac = .2, epsilon = 1e-6)
_MCPO = dict(margin_low = .3, margin_high = .9, kappa = math.log(4), clip_high = .28)
_ROLLOUT_DEFAULTS = {
    "dapo": dict(clip_high = .28),
    "napo": _NAPO,
    "mcpo": _MCPO,
    "napo_mcpo": {**_NAPO, **_MCPO},
    "fsds_rloo_napo": dict(**_NAPO, eta = 1., lam = 1., risk_fn = None),
}


def _stat(batch, key, mask, like):
    value = _frozen(batch[key], like)
    if value.shape != mask.shape or not torch.isfinite(value[mask]).all():
        raise ValueError(f"{key} must be [N,T] and finite at scored positions")
    return value.masked_fill(~mask, 0.)


def _negative_scores(config, r, mask, batch):
    """NAPO eqs. 6–8, https://aclanthology.org/2026.emnlp-main.1821/"""
    frac, eps = config["early_frac"], config["epsilon"]
    if not (0 < frac <= 1 and 0 < eps < math.inf):
        raise ValueError("Use 0 < early_frac <= 1 and finite epsilon > 0")
    entropy = _stat(batch, "entropy", mask, r)
    if (entropy < 0).any():
        raise ValueError("entropy must be nonnegative")
    length = mask.sum(1)
    k = (frac * length).ceil()
    early = mask & (mask.cumsum(1) <= k[:, None])
    # Row-wise scaling cancels in the ratio and avoids overflow.
    ppl = (entropy - entropy.amax(1, keepdim = True)).exp() * mask
    driver = ((ppl * early).sum(1) / k) / (ppl.sum(1) / length)
    d = driver.reshape_as(r)
    d = d - d.amin(1, keepdim = True)
    return -d / (d.amax(1, keepdim = True) + eps)


def _margin_credit(config, adv, mask, batch):
    """MCPO eqs. 2–3, arXiv:2611.14015. Preserve the mean per response."""
    lo, hi, k = config["margin_low"], config["margin_high"], config["kappa"]
    margin = _stat(batch, "margin", mask, adv)
    if not (0 <= lo < hi <= 1 and 0 <= k < math.inf) or ((margin < 0) | (margin > 1)).any():
        raise ValueError("Require margins in [0,1], 0 <= margin_low < margin_high <= 1 and kappa >= 0")
    score = ((hi - margin) / (hi - lo)).clamp(0, 1)
    logits = k * adv.sign() * score
    weights = logits.masked_fill(~mask, -torch.inf).softmax(1)
    return adv * weights * mask.sum(1, keepdim = True)


def _group_advantage(config, r, mask, batch):
    """Compute [N,1] response advantages or [N,T] token advantages."""
    name = config["name"]
    centered = r - r.mean(1, keepdim = True)
    if name in ("rloo", "fsds_rloo_napo"):
        adv = r - (r.sum(1, keepdim = True) - r) / (r.size(1) - 1)
    else:
        adv = centered / r.std(1, keepdim = True, unbiased = False).clamp_min(1e-8)
    if name == "dapo" and (r.amax(1) == r.amin(1)).any():
        raise ValueError("DAPO expects dynamic sampling upstream. Resample constant-reward groups.")
    if "early_frac" in config:
        if not ((r == 0) | (r == 1)).all():
            raise ValueError("NAPO requires binary 0/1 rewards")
        negative = _negative_scores(config, r, mask, batch)
        adv = torch.where((r == 0).all(1, keepdim = True), config.get("eta", 1.) * negative, adv)
    if name == "fsds_rloo_napo":
        fn = config["risk_fn"]
        if not (0 <= config["eta"] < math.inf and 0 <= config["lam"] < math.inf):
            raise ValueError("eta and lam must be finite and nonnegative")
        if fn is not None and "po_risk" in batch:
            raise ValueError("Supply only one of risk_fn or po_risk")
        risk = _frozen(fn(batch["prompt_id"]) if fn is not None else batch["po_risk"], r)
        if risk.shape != (len(r),) or not torch.isfinite(risk).all():
            raise ValueError("Provide one historical po_risk value per prompt [B]")
        adv = adv * torch.exp(-config["lam"] * risk.clamp_min(0))[:, None]
    adv = adv.reshape(-1, 1)
    if "margin_low" in config:
        adv = _margin_credit(config, adv, mask, batch)
    return adv


def _clipped_loss(config, lp, mask, adv, batch):
    """PPO actor surrogate with method-specific ratio and reduction."""
    name = config["name"]
    old = _frozen(batch["old_logp"], lp)
    if lp.size(1) == 1 and old.shape == (len(lp),):
        old = old[:, None]
    if old.shape != lp.shape or not torch.isfinite(old[mask]).all():
        raise ValueError("old_logp must match token log probabilities and be finite on scored tokens")
    delta = (lp - old).masked_fill(~mask, 0.)
    if name == "gspo":
        delta = delta.sum(1, keepdim = True) / mask.sum(1, keepdim = True)
    ratio = delta.exp()
    high = config.get("clip_high", config["clip"])
    if not 0 < high < math.inf:
        raise ValueError("clip_high must be finite and positive")
    clipped = ratio.clamp(1 - config["clip"], 1 + high)
    gain = torch.minimum(ratio * adv, clipped * adv)
    if name == "gspo":
        return -gain.mean()
    gain = gain.masked_fill(~mask, 0.)
    if name in ("dapo", "mcpo", "napo_mcpo"):  # DAPO token reduction, arXiv:2503.14476
        return -gain.sum() / mask.sum()
    groups = len(batch["rewards"]) if name == "rlpgr" else len(lp)
    return -(gain.reshape(groups, -1).sum(1) / mask.reshape(groups, -1).sum(1)).mean()


def _loss(config, model, batch):
    name = config["name"]
    if name in ("dpo", "simpo") or name in _PREF_DEFAULTS:
        return _preference_loss(config, model, batch)
    if name in _CREDIT_DEFAULTS:
        return _credit_loss(config, model, batch)
    lp, mask = _logp(model, batch)
    if name == "sft":
        return -lp[mask].mean()
    if name == "ppo":
        adv = _frozen(batch["advantages"], lp)
        if adv.shape == (len(lp),):
            adv = adv[:, None]
        if adv.shape not in ((len(lp), 1), lp.shape):
            raise ValueError("advantages must have shape [N] or [N,T]")
        if adv.shape == lp.shape:
            adv = adv.masked_fill(~mask, 0.)
    else:
        r = _frozen(batch["rewards"], lp)
        if r.ndim != 2 or r.shape[1] < 2 or r.numel() != len(lp) or not torch.isfinite(r).all():
            raise ValueError("Provide finite rewards [B,G] with G >= 2 and B*G response rows")
        adv = _group_advantage(config, r, mask, batch)
        if name == "rloo":
            return -(adv[:, 0] * lp.sum(1)).mean()
    return _clipped_loss(config, lp, mask, adv, batch)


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


_DEFAULTS = {
    "sft": {}, "dpo": {}, "simpo": {}, "ppo": {}, "rloo": {}, "grpo": {}, "gspo": {},
    **_PREF_DEFAULTS, **_CREDIT_DEFAULTS, **_ROLLOUT_DEFAULTS,
}

POST_TRAIN_REGISTRY = {
    name: dict(name = name, model_config = partial(_config, name),
               model_fit = _fit, inference = _inference)
    for name in _DEFAULTS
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
