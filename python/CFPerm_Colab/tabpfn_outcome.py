"""TabPFN outcome-model adapter for the p=500 DR comparison.

The propensity model and the tau forest stay on the existing random forest.
Only the arm-specific outcome regressions change.
"""
from __future__ import annotations

import os

import numpy as np

# Set before the first TabPFN import in a worker. CPU fits above the library's
# row guard are not expected here: each arm has about 250 training rows.
os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")


def _version_name(model):
    for attr in ("model_version", "version", "model_path"):
        value = getattr(model, attr, None)
        if value:
            return str(value)
    return type(model).__name__


def fit_tabpfn_outcome(X, Y, seed=None, version="auto"):
    """Fit one outcome regression. version is auto, v2, or default."""
    from tabpfn import TabPFNRegressor

    Xa = np.asarray(X, dtype=float)
    Ya = np.asarray(Y, dtype=float).ravel()
    kwargs = dict(device="cpu", random_state=None if seed is None else int(seed))
    if version == "v2":
        from tabpfn.constants import ModelVersion
        model = TabPFNRegressor.create_default_for_version(ModelVersion.V2, **kwargs)
    elif version == "default":
        model = TabPFNRegressor(**kwargs)
    elif version == "auto":
        try:
            model = TabPFNRegressor(**kwargs)
            model.fit(Xa, Ya)
            model._cfperm_tabpfn_version = _version_name(model)
            return model
        except Exception as exc:
            message = str(exc).lower()
            license_block = any(token in message for token in (
                "token", "license", "login", "authenticat", "401", "403", "gated",
            ))
            if not license_block:
                raise
            from tabpfn.constants import ModelVersion
            model = TabPFNRegressor.create_default_for_version(ModelVersion.V2, **kwargs)
            model.fit(Xa, Ya)
            model._cfperm_tabpfn_version = "v2-fallback:" + _version_name(model)
            model._cfperm_tabpfn_fallback = repr(exc)
            return model
    else:
        raise ValueError(f"unknown TabPFN version {version}")
    model.fit(Xa, Ya)
    model._cfperm_tabpfn_version = version + ":" + _version_name(model)
    return model


def predict_tabpfn_outcome(model, X_new):
    return np.asarray(model.predict(np.asarray(X_new, dtype=float))).ravel()
