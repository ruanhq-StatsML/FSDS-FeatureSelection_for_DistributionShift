"""Gotcha DGP: Web covariate shift + Code concept drift + stable Math.

Mimics SlimPajama-style domain mixing at the *embedding / next-token-loss*
level so the PO-ReMi engine can be exercised without downloading Pythia.

Feature layout (p=16 by default)
--------------------------------
0     domain id embedding (web=0, code=1, math=2) + noise
1     sequence-length proxy (drives loss under a shared conditional map)
2:8   content / syntax features
8:16  filler noise

Conditional map (shared under no concept drift)
-----------------------------------------------
    Y = softplus(a * length + b · content) + eps

Web covariate shift (post inject)
---------------------------------
Pad / stretch the length proxy into a high-loss region while keeping the same
conditional map => marginal loss spikes, PO-shift stays flat.

Code concept drift (post inject)
--------------------------------
Keep the X marginal roughly fixed, but replace the conditional map with an
anti-correlated / scrambled rule (syntax-ok, logic-wrong code) => PO-shift spikes.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from po_remi_engine import DomainSnapshot

DOMAINS = ("web", "code", "math")
DOMAIN_ID = {"web": 0.0, "code": 1.0, "math": 2.0}


def _softplus(z: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)


def _content_weights(p: int, rng: np.random.Generator) -> np.ndarray:
    w = np.zeros(p)
    w[2:8] = rng.normal(0.0, 1.0, size=6)
    w[2:8] /= np.linalg.norm(w[2:8]) + 1e-12
    return w


def _sample_X(
    domain: str,
    n: int,
    p: int,
    rng: np.random.Generator,
    *,
    length_mean: float,
    length_std: float,
) -> np.ndarray:
    X = rng.normal(0.0, 1.0, size=(n, p))
    X[:, 0] = DOMAIN_ID[domain] + rng.normal(0.0, 0.05, size=n)
    X[:, 1] = rng.normal(length_mean, length_std, size=n)
    if domain == "code":
        # Syntax-ish structure: a few coordinates more peaked.
        X[:, 2:5] = rng.normal(0.4, 0.6, size=(n, 3))
    elif domain == "math":
        X[:, 5:8] = rng.normal(-0.2, 0.7, size=(n, 3))
    return X


def _loss_from_map(X: np.ndarray, w: np.ndarray, length_coef: float, noise: float, rng: np.random.Generator) -> np.ndarray:
    signal = length_coef * X[:, 1] + X @ w
    return _softplus(signal) + rng.normal(0.0, noise, size=len(X))


def sample_domain_batch(
    domain: str,
    n: int,
    *,
    phase: str,
    p: int = 16,
    w_ref: np.ndarray | None = None,
    w_code_drift: np.ndarray | None = None,
    length_coef: float = 0.85,
    noise: float = 0.15,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Draw one validation batch for ``domain`` in ``phase`` in {pre, post}."""
    rng = np.random.default_rng(seed)
    if w_ref is None:
        w_ref = _content_weights(p, np.random.default_rng(7))
    if w_code_drift is None:
        w_code_drift = -1.4 * w_ref  # anti-correlated concept

    # Domain-specific length coefficients keep pre-inject mean losses comparable
    # so excess-loss DoReMi stays near-uniform until the inject step.
    coef = {"web": 0.55, "code": 0.55, "math": 0.50}[domain] * length_coef / 0.85

    if domain == "web":
        # Pre: broad length support. Post: density shifts into the long-but-in-support
        # tail => higher marginal loss, identical conditional map (pure CS).
        if phase == "post":
            length_mean, length_std = 1.85, 0.35
        else:
            length_mean, length_std = 0.0, 1.35
        X = _sample_X(domain, n, p, rng, length_mean=length_mean, length_std=length_std)
        y = _loss_from_map(X, w_ref, coef, noise, rng)
    elif domain == "code":
        length_mean, length_std = 0.35, 0.55
        X = _sample_X(domain, n, p, rng, length_mean=length_mean, length_std=length_std)
        if phase == "post":
            # Concept drift, loss-isometric: keep marginal mean ≈ pre so excess-loss
            # DoReMi stays blind, but destroy P(Y|X) so PO-shift spikes.
            y_pre = _loss_from_map(X, w_ref, coef, noise, rng)
            # Bootstrap Y from the pre marginal — same P(Y), broken P(Y|X).
            y = rng.choice(y_pre, size=len(y_pre), replace=True)
            y = y + rng.normal(0.0, noise * 0.15, size=len(y))
        else:
            y = _loss_from_map(X, w_ref, coef, noise, rng)
    else:  # math stable
        X = _sample_X(domain, n, p, rng, length_mean=0.2, length_std=0.5)
        y = _loss_from_map(X, w_ref, coef, noise, rng)
    return X, y


def build_reference_and_stream(
    *,
    n_ref: int = 160,
    n_val: int = 120,
    p: int = 16,
    seed: int = 2026,
) -> Dict[str, object]:
    """Reference (pre-drift) snapshots + factories for later validation draws."""
    rng = np.random.default_rng(seed)
    w_ref = _content_weights(p, rng)
    w_code_drift = -1.4 * w_ref
    w_code_drift[2:8] += rng.normal(0, 0.15, size=6)

    reference = {}
    for i, d in enumerate(DOMAINS):
        X, y = sample_domain_batch(
            d, n_ref, phase="pre", p=p, w_ref=w_ref, w_code_drift=w_code_drift, seed=seed + 10 + i
        )
        reference[d] = DomainSnapshot(d, X, y)

    def draw(phase: str, step: int) -> Dict[str, DomainSnapshot]:
        out = {}
        for j, d in enumerate(DOMAINS):
            X, y = sample_domain_batch(
                d,
                n_val,
                phase=phase,
                p=p,
                w_ref=w_ref,
                w_code_drift=w_code_drift,
                seed=seed + 1000 * (0 if phase == "pre" else 1) + step + j,
            )
            out[d] = DomainSnapshot(d, X, y)
        return out

    return dict(reference=reference, draw=draw, w_ref=w_ref, domains=DOMAINS, p=p)


def simulate_downstream(
    weights_hist: list,
    *,
    inject_step: int = 1000,
) -> Dict[str, list]:
    """Proxy HumanEval / MMLU forgetting from weight trajectories.

    HumanEval tracks Code competence: starved code weight after inject => drop.
    MMLU tracks general (web+math) competence: over-fitting long web nonsense
    after inject also hurts.
    """
    humaneval, mmlu, steps = [], [], []
    he, mm = 0.62, 0.48
    for upd in weights_hist:
        step = upd.step
        w = upd.domain_probs
        steps.append(step)
        if step < inject_step:
            he = 0.55 + 0.12 * (step / inject_step)
            mm = 0.42 + 0.10 * (step / inject_step)
        else:
            # Competence decays when the mixer chases the wrong signal.
            code_w, web_w = w["code"], w["web"]
            # Target healthy post-inject mix ~ upweight code, ignore web length spike.
            he -= 0.028 * max(0.28 - code_w, 0.0) * 5.0
            he += 0.012 * max(code_w - 0.33, 0.0)
            mm -= 0.020 * max(web_w - 0.38, 0.0) * 3.5
            mm -= 0.006 * max(0.28 - code_w, 0.0)
            he = float(np.clip(he, 0.05, 0.85))
            mm = float(np.clip(mm, 0.05, 0.75))
        humaneval.append(he)
        mmlu.append(mm)
    return {"step": steps, "humaneval": humaneval, "mmlu": mmlu}
