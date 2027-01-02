"""PyTorch post-training on pre-batched data. The caller owns the policy and rollouts.

A batch has X (model inputs) and Y (aligned class/token IDs, -100 to ignore).
For a causal LM, shift labels and mask the prompt before calling train.
Policy objectives consume frozen rollout statistics. PPO is actor-only.
"""
from collections.abc import Iterator, Mapping
from functools import partial
from numbers import Integral
import math

import torch
import torch.nn.functional as F

__all__ = [
    "POST_TRAIN_REGISTRY", "REWARD_REGISTRY", "PREFERENCE_REGISTRY",
    "ADVANTAGE_REGISTRY", "RISK_REGISTRY", "PostTrainer", "train", "train_epoch", "inference",
    "my_fsds_risk_function", "mpg_select_pair",
]


def _resolve(registry, key):
    if key is None or callable(key):
        return key
    if not isinstance(key, str) or key not in registry:
        raise ValueError(f"Unknown option {key!r}. Choose from {list(registry)} or pass a function")
    return registry[key]


def _exact_match(responses, references):
    """Grouped string or scalar responses [B,G] against one reference per prompt."""
    if isinstance(responses, torch.Tensor):
        target = torch.as_tensor(references, device = responses.device)
        if responses.ndim != 2 or target.shape != (len(responses),):
            raise ValueError("Expected responses [B,G] and references [B]")
        return responses.eq(target[:, None]).float()
    if len(responses) != len(references) or any(isinstance(row, str) for row in responses):
        raise ValueError("Expected grouped responses [B,G] and references [B]")
    return torch.tensor([[float(y == ref) for y in row] for row, ref in zip(responses, references)])


def _negative_abs_error(responses, references):
    y = torch.as_tensor(responses, dtype = torch.float32)
    ref = torch.as_tensor(references, device = y.device, dtype = y.dtype)
    if y.ndim != 2 or ref.shape != (len(y),):
        raise ValueError("Expected responses [B,G] and references [B]")
    return -(y - ref[:, None]).abs()


REWARD_REGISTRY = {"exact_match": _exact_match, "negative_abs_error": _negative_abs_error}


def _select_pairs(rewards, *, hard = False):
    """Return local indices within prompts. Never invent a preference from a tie."""
    r = torch.as_tensor(rewards, dtype = torch.float32)
    if r.ndim != 2 or r.size(1) < 2 or not torch.isfinite(r).all():
        raise ValueError("Expected finite rewards [B,G] with G >= 2")
    top, chosen = r.max(1)
    valid = top > r.amin(1)
    rejected = r.masked_fill(r == top[:, None], -torch.inf).argmax(1) if hard else r.argmin(1)
    return dict(group_id = torch.where(valid)[0], chosen = chosen[valid], rejected = rejected[valid])


PREFERENCE_REGISTRY = {
    "best_worst": _select_pairs,
    "hard_negative": partial(_select_pairs, hard = True),
}


def my_fsds_risk_function(prompt_id, *, risk_table):
    """Look up historical scores in batch order. Unknown prompts raise KeyError."""
    ids = prompt_id.tolist() if isinstance(prompt_id, torch.Tensor) else prompt_id
    return [risk_table[i] for i in ids]


def _zero_risk(prompt_id):
    return torch.zeros(len(prompt_id))


RISK_REGISTRY = {"none": _zero_risk, "po_risk": my_fsds_risk_function}


def _config(name, *, seed = 20270101, lr = 1e-5, beta = 0.1, gamma = 0.5, clip = 0.2,
            reward = None, preference = None, advantage = None, risk = None,
            risk_fn = None, risk_table = None, **options):
    if risk is not None and risk_fn is not None:
        raise ValueError("Use risk or risk_fn, not both")
    risk_fn = _resolve(RISK_REGISTRY, risk if risk is not None else risk_fn)
    use_risk = risk_fn is not None or risk_table is not None or name == "fsds_rloo_napo"
    if risk_table is not None:
        if risk_fn is not None and risk_fn is not my_fsds_risk_function:
            raise ValueError("Do not combine risk_table with a separate callback")
        risk_fn = partial(my_fsds_risk_function, risk_table = risk_table)
    elif risk_fn is my_fsds_risk_function:
        # With no table, risk="po_risk" reads scores already aligned in the batch.
        risk_fn = None
    paired = name in ("dpo", "simpo", "te_dpo", "lcpo")
    grouped = name in _GROUP_ESTIMATORS
    if preference is not None and not paired:
        raise ValueError("Automatic preference selection expects dpo, simpo, te_dpo or lcpo")
    if advantage is not None and not grouped:
        raise ValueError("An advantage override requires a grouped objective")
    if reward is not None and preference is None and not grouped and name not in _CREDIT_DEFAULTS:
        raise ValueError("Use reward with a grouped objective or a preference selector")
    if use_risk and not (grouped or name in ("dpo", "simpo")):
        raise ValueError("Risk weighting requires a grouped objective, DPO or SimPO")
    defaults = dict(_DEFAULTS[name])
    if use_risk:
        defaults.update(lam = 1., risk_fn = risk_fn)
    if grouped:
        key = _GROUP_ESTIMATORS[name] if advantage is None else advantage
        defaults["advantage"] = _resolve(ADVANTAGE_REGISTRY, key)
        if defaults["advantage"] in (_napo, _rloo_napo):
            defaults.update(_NAPO)
        if defaults["advantage"] is _rloo_napo:
            defaults["eta"] = 1.
    extra = options.keys() - defaults.keys()
    if extra:
        raise TypeError(f"Unsupported {name} options: {sorted(extra)}")
    params = {**defaults, **options}
    if reward is not None:
        params["reward"] = _resolve(REWARD_REGISTRY, reward)
    if preference is not None:
        params["preference"] = _resolve(PREFERENCE_REGISTRY, preference)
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


@torch.no_grad()
def _risk_weights(config, batch, like, n):
    if "risk_fn" not in config:
        return None
    fn, lam = config["risk_fn"], config["lam"]
    if not 0 <= lam < math.inf:
        raise ValueError("lam must be finite and nonnegative")
    if fn is _zero_risk:
        return None
    if fn is not None and "po_risk" in batch:
        raise ValueError("Supply only one of risk_fn or po_risk")
    if fn is None and "po_risk" not in batch:
        raise ValueError("Supply risk_fn, risk_table or po_risk[B]")
    if fn is not None and len(batch.get("prompt_id", ())) != n:
        raise ValueError("Pass one prompt_id per group, in reward row order")
    risk = _frozen(fn(batch["prompt_id"]) if fn is not None else batch["po_risk"], like)
    if risk.shape != (n,) or not torch.isfinite(risk).all():
        raise ValueError("Provide one historical po_risk value per prompt [B]")
    return torch.exp(-lam * risk.clamp_min(0))


def _take_rows(x, rows, n):
    if isinstance(x, Mapping):
        return {k: _take_rows(v, rows, n) for k, v in x.items()}
    x = torch.as_tensor(x)
    if x.ndim == 0 or len(x) != n:
        raise ValueError("Candidate tensors must have B*G rows in prompt-major order")
    return x.index_select(0, rows.to(x.device))


@torch.no_grad()
def _prepare_batch(config, batch):
    """Prepare scalar rewards and optional preference pairs without mutating the input."""
    if "reward" in config:
        if "rewards" in batch:
            raise ValueError("Supply only one of reward and precomputed rewards")
        scores = config["reward"](batch["responses"], batch["references"])
        batch = dict(batch, rewards = scores)
    if "preference" not in config:
        return batch
    if "chosen" in batch or "rejected" in batch:
        raise ValueError("Use precomputed pairs or a preference selector, not both")
    r = torch.as_tensor(batch["rewards"], dtype = torch.float32)
    if r.ndim != 2 or r.size(1) < 2 or not torch.isfinite(r).all():
        raise ValueError("Expected finite rewards [B,G] with G >= 2")
    b, g = r.shape
    pair = config["preference"](r)
    ids, win, lose = (torch.as_tensor(pair[k], device = r.device)
                      for k in ("group_id", "chosen", "rejected"))
    if not ids.numel():
        raise ValueError("No strict preference pairs in this batch")
    for index, limit in ((ids, b), (win, g), (lose, g)):
        if (index.ndim != 1 or index.shape != ids.shape or index.dtype not in (torch.int32, torch.int64)
                or (index < 0).any() or (index >= limit).any()):
            raise ValueError("Invalid preference indices")
    if not (r[ids, win] > r[ids, lose]).all():
        raise ValueError("Selected pairs need a strictly higher chosen reward")
    keys = ("X", "Y") if config["name"] == "simpo" else ("X", "Y", "ref_logp")
    def side(local):
        return {k: _take_rows(batch[k], ids * g + local, b * g) for k in keys}
    out = dict(chosen = side(win), rejected = side(lose))
    if "prompt_id" in batch:
        if len(batch["prompt_id"]) != b:
            raise ValueError("Expected prompt_id[B]")
        prompt_id = batch["prompt_id"]
        if isinstance(prompt_id, torch.Tensor):
            prompt_id = prompt_id.tolist()
        out["prompt_id"] = [prompt_id[i] for i in ids.tolist()]
    if "po_risk" in batch:
        out["po_risk"] = _take_rows(batch["po_risk"], ids, b)
    return out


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
    weights = _risk_weights(config, batch, gap, len(gap))
    pair_loss = -F.logsigmoid(gap)
    loss = pair_loss.mean() if weights is None else (weights * pair_loss).mean()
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
    "napo": {},
    "mcpo": _MCPO,
    "napo_mcpo": _MCPO,
    "fsds_rloo_napo": {},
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


def _reinforce(rewards, **_):
    return rewards


def _rloo(rewards, **_):
    if rewards.ndim != 2 or rewards.size(1) < 2:
        raise ValueError("RLOO requires at least two responses per prompt")
    return rewards - (rewards.sum(1, keepdim = True) - rewards) / (rewards.size(1) - 1)


def _grpo(rewards, **_):
    centered = rewards - rewards.mean(1, keepdim = True)
    return centered / rewards.std(1, keepdim = True, unbiased = False).clamp_min(1e-8)


def _napo(rewards, *, mask, entropy, early_frac = .2, epsilon = 1e-6,
          eta = 1., base = _grpo, **_):
    if not ((rewards == 0) | (rewards == 1)).all():
        raise ValueError("NAPO requires binary 0/1 rewards")
    if not 0 <= eta < math.inf:
        raise ValueError("eta must be finite and nonnegative")
    if entropy is None or mask.ndim != 2 or len(mask) != rewards.numel() or not mask.any(1).all():
        raise ValueError("NAPO requires entropy and a nonempty token mask per response")
    negative = _negative_scores(dict(early_frac = early_frac, epsilon = epsilon),
                                rewards, mask, dict(entropy = entropy))
    return torch.where((rewards == 0).all(1, keepdim = True), eta * negative, base(rewards))


_rloo_napo = partial(_napo, base = _rloo)
ADVANTAGE_REGISTRY = {
    "reinforce": _reinforce,
    "rloo": _rloo,
    "grpo": _grpo,
    "napo": _napo,
    "rloo_napo": _rloo_napo,
}

# Default estimator and policy objective are independent. A GRPO objective
# can use RLOO, NAPO or a custom estimator without switching reductions.
_GROUP_ESTIMATORS = {
    "rloo": "rloo", "grpo": "grpo", "gspo": "grpo", "dapo": "grpo",
    "napo": "napo", "mcpo": "grpo", "napo_mcpo": "napo", "fsds_rloo_napo": "rloo_napo",
}


@torch.no_grad()
def _group_advantage(config, r, mask, batch):
    """Apply a frozen prompt weight after the within-group baseline."""
    if r.ndim != 2 or r.size(1) < 2 or r.numel() != len(mask) or not torch.isfinite(r).all():
        raise ValueError("Provide finite rewards [B,G] with G >= 2 and B*G response rows")
    if config["name"] == "dapo" and (r.amax(1) == r.amin(1)).any():
        raise ValueError("DAPO expects dynamic sampling upstream. Resample constant-reward groups.")
    options = {k: config[k] for k in ("early_frac", "epsilon", "eta") if k in config}
    adv = config["advantage"](r, mask = mask, entropy = batch.get("entropy"), **options)
    adv = _frozen(adv, r)
    if adv.shape != r.shape or not torch.isfinite(adv).all():
        raise ValueError("The advantage estimator must return finite scores [B,G]")
    weights = _risk_weights(config, batch, r, len(r))
    if weights is not None:
        adv = adv * weights[:, None]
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
            loss = _loss(config, model, _prepare_batch(config, batch))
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
def inference(fit_obj, X_new, *, generate = False, **kwargs):
    """Predict logits or pass generate=True for a generative policy."""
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
               model_fit = _fit, inference = inference)
    for name in _DEFAULTS
}


def train_epoch(method, train_data, *, model, config = None, optimizer = None,
                lr_scheduler = None, **params):
    """Fit one epoch of prepared batches. Step the scheduler once after success."""
    entry = POST_TRAIN_REGISTRY[method] if isinstance(method, str) else method
    opts = {**(config or {}), **params}
    name = opts.pop("name", None)
    if name is not None and name != entry["name"]:
        raise ValueError("config name does not match method")
    # A resolved config can use precomputed per-prompt risk with no callback.
    if name is not None and "lam" in opts and opts.get("risk_fn") is None:
        opts.setdefault("risk", "po_risk")
    opts.setdefault("seed", 20270101)
    cfg = entry["model_config"](**opts)
    if optimizer is None and lr_scheduler is not None:
        optimizer = getattr(lr_scheduler, "optimizer", None)
        if optimizer is None:
            optimizer = torch.optim.AdamW(model.parameters(), lr = cfg["lr"], weight_decay = 0.)
    if callable(optimizer):
        optimizer = optimizer(model.parameters(), lr = cfg["lr"])
    if isinstance(optimizer, torch.optim.Optimizer):
        owned = set(model.parameters())
        if not any(p in owned for group in optimizer.param_groups for p in group["params"]):
            raise ValueError("optimizer must update parameters of model")
    if lr_scheduler is not None:
        if callable(lr_scheduler):
            lr_scheduler = lr_scheduler(optimizer)
        if getattr(lr_scheduler, "optimizer", None) is not optimizer or not callable(getattr(lr_scheduler, "step", None)):
            raise ValueError("lr_scheduler must use the same optimizer")
        if isinstance(lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            raise ValueError("Metric-based schedulers require a separate validation step")
    options = {} if optimizer is None else {"optimizer": optimizer}
    fit_obj = entry["model_fit"](cfg, train_data, model = model, **options)
    if lr_scheduler is not None:
        lr_scheduler.step()
        fit_obj["lr_scheduler"] = lr_scheduler
    return fit_obj


def train(method = None, train_data = None, X_test = None, *, model, model0 = None,
          n_epoch = 1, optimizer = None, lr_scheduler = None, config = None,
          seed = None, inference_kwargs = None, **params):
    """Accept a registry key or entry. Explicit options override config.

    For multiple rollout epochs, supply train_data(epoch, model) with fresh
    batches for each zero-based epoch. Offline SFT and preference data may
    be reused. Loss history has one entry per optimizer update.
    """
    if (method is None) == (model0 is None):
        raise TypeError("Pass exactly one method or model0")
    if not isinstance(n_epoch, Integral) or isinstance(n_epoch, bool) or n_epoch < 1:
        raise ValueError("n_epoch must be a positive integer")
    method = method if model0 is None else model0
    entry = POST_TRAIN_REGISTRY[method] if isinstance(method, str) else method
    if n_epoch > 1 and not callable(train_data):
        if isinstance(train_data, Iterator):
            raise ValueError("For multiple epochs replace the one-shot iterator with a data factory")
        if entry["name"] not in ("sft", "dpo", "simpo") and entry["name"] not in _PREF_DEFAULTS:
            raise ValueError("Supply train_data(epoch, model) for fresh rollouts each epoch")
    if seed is None:
        seed = (config or {}).get("seed", 20270101)
    history = []
    for epoch in range(n_epoch):
        data = train_data(epoch, model) if callable(train_data) else train_data
        fit_obj = train_epoch(entry, data, model = model, config = config, seed = seed + epoch,
                              optimizer = optimizer, lr_scheduler = lr_scheduler, **params)
        if n_epoch > 1:
            optimizer = fit_obj["optimizer"]
            history.extend(fit_obj["history"])
            lr_scheduler = fit_obj.get("lr_scheduler")
    if n_epoch > 1:
        fit_obj.update(history = history, n_epoch = n_epoch)
    if X_test is None:
        return fit_obj
    Y_pred = entry["inference"](fit_obj, X_test, **(inference_kwargs or {}))
    return fit_obj, Y_pred


class PostTrainer:
    """Keep a single optimizer and a cumulative loss history across fit calls.

    Pass a method key or an existing POST_TRAIN_REGISTRY entry. Select components
    by name or callable. With no overrides the prepared-batch API is unchanged.
    """

    def __init__(self, policy, method = "rloo", *, reward = None, preference = None,
                 advantage = None, risk = None, risk_fn = None, optimizer = None,
                 lr = 1e-5, seed = 2026, **params):
        self.policy = policy
        self.model0 = POST_TRAIN_REGISTRY[method] if isinstance(method, str) else method
        parts = dict(reward = reward, preference = preference, advantage = advantage,
                     risk = risk, risk_fn = risk_fn)
        params.update({k: v for k, v in parts.items() if v is not None})
        self.config = self.model0["model_config"](seed = seed, lr = lr, **params)
        self.optimizer = optimizer
        if optimizer is None:
            self.optimizer = torch.optim.AdamW(policy.parameters(), lr = lr, weight_decay = 0.)
        self.history = []
        self.fit_obj = None

    @property
    def step(self):
        return len(self.history)

    @torch.no_grad()
    def advantages(self, batch):
        """Inspect final [B,G] advantages, or [B*G,T] for margin-weighted methods."""
        if "advantage" not in self.config:
            raise ValueError("Use a grouped policy objective to inspect advantages")
        batch = _prepare_batch(self.config, batch)
        y = torch.as_tensor(batch["Y"])
        mask = y.ne(-100).reshape(len(y), -1)
        r = torch.as_tensor(batch["rewards"], dtype = torch.float32, device = y.device)
        result = _group_advantage(self.config, r, mask, batch)
        return result if "margin_low" in self.config else result.reshape_as(r)

    def fit(self, train_data):
        batches = [train_data] if isinstance(train_data, Mapping) else train_data
        start = self.step
        for batch in batches:
            # One deterministic seed per update makes stream and split calls agree.
            config = dict(self.config, seed = self.config["seed"] + self.step)
            obj = self.model0["model_fit"](config, batch, model = self.policy,
                                           optimizer = self.optimizer)
            self.history.extend(obj["history"])
            self.fit_obj = obj
        if self.step == start:
            raise ValueError("Supply at least one training batch")
        return self

    def inference(self, X_new, **kwargs):
        if self.fit_obj is None:
            raise RuntimeError("Call fit before inference")
        return self.model0["inference"](self.fit_obj, X_new, **kwargs)
