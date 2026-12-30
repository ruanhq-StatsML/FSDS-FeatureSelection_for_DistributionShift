"""Two interaction benchmarks. The full rewire is (12,34) -> (13,24).
A predeclared independent feature X5 gates the change in either family.
"""
from statistics import NormalDist
import numpy as np

FAMILIES=('rewiring','subgroup_reversal')
SHARES=(.05,.10,.20,.50,1.)
def enabled(x,q):
    if not (0 <= q <= 1):
        raise ValueError('q must be a proportion in [0,1]')
    if q==0 or q==1:
        return np.full(len(x),bool(q))
    return x[:,4]>NormalDist().inv_cdf(1-q)
def components(family,x,V):
    """Return background, original interaction and replacement interaction."""
    u,v,w,z=x[:,:4].T
    if family=='rewiring':
        a=np.sqrt(V/2)
        return np.zeros(len(u)), a*(u*v+w*z), a*(u*w+v*z)
    if family=='subgroup_reversal':
        return np.sqrt((V-4)/2)*(u+v), 2*u*v, -2*u*v
    raise ValueError(family)
def ref(family,x,V):
    m,g,_=components(family,x,V)
    return m+g
def shift(family,x,V,q):
    _,g,h=components(family,x,V)
    return enabled(x,q)*(h-g)
def rms(family,V,q):
    if family not in FAMILIES or not 0<=q<=1:raise ValueError((family,q))
    return np.sqrt(q*(2*V if family=='rewiring' else 16.))
