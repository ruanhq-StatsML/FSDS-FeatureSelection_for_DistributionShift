"""Batch algebra for the continuous-design, linear-final-model FSDS ablation."""
import ctypes
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from sklearn.linear_model import Lasso


LIB = Path(__file__).with_name('nodes.so')


def node_matrix(x, w, alpha = .1):
    """Map likelihood residuals to the registry's nodewise slope correction."""
    center = np.average(x, axis = 0, weights = w)
    z = (x - center) * np.sqrt(w[:, None])
    n, p = z.shape
    g = z.T @ z / n
    b = np.zeros_like(g)
    if LIB.exists():
        run = ctypes.CDLL(str(LIB)).nodes
        ptr = np.ctypeslib.ndpointer(dtype = np.float64, flags = 'C_CONTIGUOUS')
        run.argtypes = [ctypes.c_int, ptr, ptr, ctypes.c_double]
        if run(p, g, b, alpha):
            raise RuntimeError('Nodewise solver did not converge')
    else:
        # Portable sklearn path, identical objective. Compile nodewise.cpp for large p.
        for j in range(p):
            use = np.arange(p) != j
            if np.max(abs(g[j, use])) > alpha:
                fit = Lasso(alpha = alpha, fit_intercept = False, tol = 1e-9, max_iter = 10000)
                b[j,use] = fit.fit(z[:,use], z[:,j]).coef_
    r = z - (csr_matrix(b) @ z.T).T
    denom = np.einsum('ij,ij->j', r, z)
    if np.any(denom <= 0):
        raise ValueError('Unidentified node')
    return r / denom / np.sqrt(w[:,None]), center


def correction(x, w, residual, matrix = None):
    a, center = node_matrix(x, w) if matrix is None else matrix
    beta = residual @ a
    return residual.sum()/w.sum() - center @ beta, beta


def gaussian(x, y, matrix, seed):
    model = Lasso(alpha = .2, max_iter = 10000, tol = 1e-6, random_state = seed).fit(x, y)
    residual = y - model.predict(x)
    b, beta = correction(x, np.ones(len(x)), residual, matrix)
    return b + model.intercept_, beta + model.coef_


def conditional_residuals(x, z):
    """OLS leave-column-out predictions with intercept, including minimum-norm fits."""
    center = x.mean(0)
    a = x - center
    if x.shape[1] < len(x):
        h = solve(a.T @ a, np.eye(a.shape[1]), assume_a = 'pos')
        return ((z-center) @ h) / h.diagonal()
    q, _ = np.linalg.qr(a[:-1].T, mode = 'reduced')
    return ((z-center) - ((z-center) @ q) @ q.T) / (1 - (q*q).sum(1))


def importance(beta, residual, first, second):
    """Signed held-out squared loss increase, residual = tau_hat - phi."""
    return beta*beta*second + 2*beta*(residual @ first)/residual.shape[-1]
