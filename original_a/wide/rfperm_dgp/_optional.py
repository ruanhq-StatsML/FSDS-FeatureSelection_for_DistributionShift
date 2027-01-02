"""Unfitted extensions. All use iid standard normal inputs and noise SD 3."""
import numpy as np

GATED = ("higher_order", "modality_substitution")
NAMES = GATED + ("phase_shift",)
SIN2 = (1 - 1 / np.sqrt(5)) / 2  # E[sin(X1 X2)^2]


def reference(name, x, V):
    uv = x[:, 0] * x[:, 1]
    if name == "higher_order":
        return np.sqrt(V) * uv * x[:, 2]
    if name == "modality_substitution":
        return np.sqrt(V) * uv
    if name == "phase_shift":
        return np.sqrt(V / SIN2) * np.sin(uv)
    raise ValueError(name)


def contrast(name, x, V, group, q, phi):
    """Conditional change evaluated on X plus its reference-population RMS."""
    base = reference(name, x, V)
    if name == "higher_order":
        return -2 * base * group, 2 * np.sqrt(V * q)
    if name == "modality_substitution":
        new = np.sqrt(V) * x[:, 0] * x[:, 2]
        return (new - base) * group, np.sqrt(2 * V * q)
    if name == "phase_shift":
        new = np.sqrt(V / SIN2) * np.sin(x[:, 0] * x[:, 1] + phi)
        rms2 = V * ((np.cos(phi) - 1)**2 + (1 - SIN2)/SIN2 * np.sin(phi)**2)
        return new - base, np.sqrt(rms2)
    raise ValueError(name)
