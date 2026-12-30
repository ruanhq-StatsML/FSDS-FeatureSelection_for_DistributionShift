"""Input-only controls, no training or scoring dependencies.

The block family adapts CFPerm_7DGP_replay/run.py at delta=0.  Endpoints
gamma=1 use the original design.  Gamma=0 always uses the common reference.
"""
import numpy as np

BLOCK = ("cs_sparse_mean", "cs_dense_mean", "cs_scale",
         "cs_correlation", "cs_warp", "cs_combined")


def block_inputs(z, name, gamma):
    """Construct four independent five-feature blocks with AR(1) covariance."""
    rho = np.full(4, .3)
    mu = np.zeros(20)
    scale = np.ones(20)
    shape = np.zeros(20)
    if name == "cs_sparse_mean":
        mu[:2] = [.85 * gamma, -.85 * gamma]
    elif name == "cs_dense_mean":
        mu[:14] = .32 * gamma
    elif name == "cs_scale":
        scale[:6] += .5 * gamma
    elif name == "cs_correlation":
        rho[:2] += .35 * gamma
    elif name == "cs_warp":
        shape[:6] = .8 * gamma
    elif name == "cs_combined":
        mu[:6] = .28 * gamma
        scale[6:10] += .4 * gamma
        rho[0] += .25 * gamma
        shape[10:15] = .65 * gamma
    else:
        raise ValueError(name)

    indices = np.arange(20)
    groups = indices // 5
    C = rho[groups, None] ** np.abs(indices[:, None] - indices)
    C *= groups[:, None] == groups
    x = z @ np.linalg.cholesky(C * scale[:, None] * scale).T + mu
    active = shape > 0
    x[:, active] = np.sinh(x[:, active] * shape[active]) / shape[active]
    return x


def block_response(x):
    """The same nonlinear regression surface in both domains."""
    return (1.2 * np.sin(x[:, 0]) + .55 * (x[:, 1]**2 - 1)
            + .9 * x[:, 2] * x[:, 3] + .8 * np.tanh(x[:, 4] + x[:, 5])
            + .45 * x[:, 6] * x[:, 7] + .3 * np.sin(x[:, 8:]).sum(1)
            + .12 * x[:, 8:].sum(1))


def linear_response_inputs(x, name, gamma):
    """Legacy-inspired controls with a fixed linear outcome and no batch scaling."""
    x = x.copy()
    part = x[:, :4].copy()
    if name == "cs_linear":
        x[:, :4] += .25 * gamma * part.sum(1, keepdims=True)
    elif name == "cs_quadratic":
        x[:, :4] += gamma * (.75 * np.sin(part) + .375 * (part**2 - 1))
    else:
        raise ValueError(name)
    return x
