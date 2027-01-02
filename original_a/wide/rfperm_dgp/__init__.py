"""Portable RFPerm data generators. No installs beyond NumPy for the core API."""
from __future__ import annotations

from dataclasses import dataclass
import csv
import math
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from . import _controls, _core, _interaction, _optional

__all__ = ["Batch", "catalog", "generate"]
__version__ = "1.0.0"


def catalog(shift_type=None, response_type=None, *, include_external=False):
    """List generators, optionally filtered by distribution change or response type."""
    with Path(__file__).with_name("registry.csv").open(encoding="utf-8-sig", newline="") as f:
        return [row for row in csv.DictReader(f)
                if (include_external or row["api"] == "generate")
                and (shift_type is None or row["shift_type"] == shift_type)
                and (response_type is None or row["response_type"] == response_type)]


_REGISTRY = {s["name"].casefold(): s for s in catalog()}


@dataclass
class Batch:
    """Training rows, pooled held-out rows and known data-generating quantities.

    Use only X_train and y_train when fitting. Domain, group, f0, f1 and eps
    are held-out annotations, never extra predictors.
    """
    X_train: np.ndarray
    y_train: np.ndarray
    X: np.ndarray
    y: np.ndarray
    domain: np.ndarray
    group: np.ndarray
    f0: np.ndarray
    f1: np.ndarray
    eps: np.ndarray
    metadata: dict

    def split(self):
        """Return (X_ref, y_ref), (X_new, y_new) in their original within-arm orders."""
        ref = self.domain == 0
        return (self.X[ref], self.y[ref]), (self.X[~ref], self.y[~ref])


def _settings(spec, **supplied):
    allowed = spec["parameters"].split("|")
    name = spec["name"]
    unexpected = [p for p, v in supplied.items() if v is not None and p not in allowed]
    if unexpected:
        raise ValueError(f"{name} accepts {allowed}, got unexpected {unexpected}")
    defaults = dict(delta=4. if name == "reversal" else 2., pattern="sparse",
                    q=1., gamma=1., phi=math.pi / 2)
    settings = {}
    for k in allowed:
        v = supplied[k] if supplied[k] is not None else defaults[k]
        if k == "pattern":
            valid = ("sparse", "dense")
            if name == "reversal":
                valid += ("amp_sparse", "amp_dense")
            if v not in valid:
                raise ValueError(f"{name} pattern must be in {valid}")
            settings[k] = v
            continue
        if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v):
            raise ValueError(f"{k} must be finite")
        if k in ("q", "gamma") and not 0 <= v <= 1:
            raise ValueError(f"{k} must be in [0, 1]")
        if k == "q" and v > 0 and 1. - v == 1.:
            raise ValueError("q is too small to compute the gate at float64 precision")
        if k == "delta" and v < 0:
            raise ValueError("delta must be nonnegative")
        settings[k] = math.remainder(v, math.tau) if k == "phi" else float(v)
    return settings


def _draw(name, n, seed, split, gamma=0.):
    z, w, rng, _ = _core.parts(seed, split, n)
    new = w == 1
    if name in _controls.BLOCK:
        x = _controls.block_inputs(z, name, 0.)
        if gamma:
            x[new] = _controls.block_inputs(z[new], name, gamma)
        return x, w, _controls.block_response(x), rng.normal(size=len(x))

    if name in _optional.NAMES:
        x = z.astype(float)
        return x, w, _optional.reference(name, x, _core.V), rng.normal(0, 3, len(x))

    task = {"mixed": "nonlinear", "cs_only": "nonlinear",
            "cs_linear": "linear", "cs_quadratic": "linear"}.get(name, name)
    x = _core.normal_x(task, z)
    if gamma and name in ("mixed", "cs_only"):
        if gamma == 1:
            x[new] = _core.move(x[new])
        else:
            x[new, 0] += .65 * gamma
            x[new, 4] *= 1 + .45 * gamma
    elif gamma:
        x[new] = _controls.linear_response_inputs(x[new], name, gamma)
    return x, w, _core.signal(task, x), _core.noise(task, x, rng)


def _change(name, x, settings):
    """Return the conditional mean difference on observed X, the gate and RMS."""
    q = settings.get("q", 1.)
    group = _interaction.enabled(x, q)
    if name in _interaction.FAMILIES:
        diff = _interaction.shift(name, x, _core.V, q)
        rms = _interaction.rms(name, _core.V, q)
    elif name in _optional.NAMES:
        diff, rms = _optional.contrast(name, x, _core.V, group, q, settings.get("phi"))
    elif "delta" in settings:
        pattern = settings["pattern"]
        rms = settings["delta"]
        direction = _core.contrasts(name, x, 2 if pattern.endswith("sparse") else 10)
        diff = (-rms if pattern.startswith("amp_") else rms) * direction
    else:
        diff, rms = np.zeros(len(x)), 0.
    return diff, group, float(rms)


def generate(name, n=200, seed=0, *, n_train=240, q=None, delta=None,
             pattern=None, gamma=None, phi=None):
    """Draw paired held-out batches of n rows each and an independent training set.

    Defaults match the RFPerm dimensions. See catalog() for applicable parameters.
    q is the affected probability, delta the reference RMS dose, gamma an
    input-transform intensity, and phi a phase in radians. Pass the applicable
    amplitudes as zero for the IID case. Mixed requires gamma=delta=0.
    """
    if not isinstance(name, str) or name.casefold() not in _REGISTRY:
        raise ValueError(f"Unknown DGP {name!r}. See rfperm_dgp.catalog()")
    for key, value, low in (("seed", seed, 0), ("n", n, 1), ("n_train", n_train, 1)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < low:
            raise ValueError(f"{key} must be an integer >= {low}")
    n, seed, n_train = int(n), int(seed), int(n_train)
    spec = _REGISTRY[name.casefold()]
    name = spec["name"]
    s = _settings(spec, q=q, delta=delta, pattern=pattern, gamma=gamma, phi=phi)
    gamma = s.get("gamma", 0.)
    train, labels, mean, noise = _draw(name, n_train, seed, 0)
    x, w, f0, eps = _draw(name, n, seed, 1, gamma)
    diff, group, rms = _change(name, x, s)
    y = f0 + eps
    y[w == 1] += diff[w == 1]
    actual = {(False, False): "Null", (True, False): "ConceptDrift",
              (False, True): "CovariateShift", (True, True): "Mixed"}
    meta = dict(name=name, seed=seed, n=n, n_train=n_train, p=x.shape[1], settings=s,
                family_shift_type=spec["shift_type"], response_type=spec["response_type"],
                shift_type=actual[rms > 0, gamma > 0], input_transform=spec["input_transform"]
                if gamma else "identity", conditional_change=spec["conditional_change"]
                if rms else "none", rms_reference=rms, provenance=spec["provenance"],
                family_result_scope=spec["result_scope"])
    return Batch(train[labels == 0], (mean + noise)[labels == 0], x, y,
                 w, group, f0, f0 + diff, eps, meta)
