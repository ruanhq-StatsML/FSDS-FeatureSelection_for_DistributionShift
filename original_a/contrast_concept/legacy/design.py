"""Use the original continuous N0 and inject a mean change in batch 1 only."""
from itertools import product
from pathlib import Path
import numpy as np
from CFPerm_AB_DGP import dgp

SEEDS = range(8126000, 8126100)
SNR = [.1,.01,.001,.0001,1e-5,1e-6,1e-7]
CASES = ['triple','H3','sin1','cos1','sin2','cos2','sin3','cos3']
GRID = list(product(CASES,SNR)) + [('zero',0.)]
ROOT = Path(__file__).resolve().parent

def fourier(X,w):
    m = np.exp(-w*w/2)
    sine = np.sin(w*X)/np.sqrt((1-m**4)/2)
    cosine = (np.cos(w*X)-m)/((1-m*m)/np.sqrt(2))
    return sine,cosine

def generate(seed):
    X,y,W = dgp('N0',seed=seed)
    a = X[:,:3]
    signals = [a.prod(axis=1), ((a**3-3*a)/np.sqrt(6)).sum(1)/np.sqrt(3)]
    for freq in (1,2,3):
        signals.extend([g.sum(1)/np.sqrt(3) for g in fourier(a,freq)])
    tau = np.vstack([np.sqrt(r)*g for g in signals for r in SNR]+[np.zeros(len(W))])
    return X, y+W*tau, W
