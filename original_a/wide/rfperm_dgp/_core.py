"""Portable NumPy subset copied from the RFPerm simulation sources.

Source files at the experiment root: design.py, nonlinear.py and score.py.
Only the local imports and the set of supplied functions differ.
"""
from functools import lru_cache
from pathlib import Path
import json

import numpy as np

from ._interaction import FAMILIES, ref

R=.3
C=R**np.abs(np.subtract.outer(np.arange(8),np.arange(8)))
V=float(C.sum())
CAL=Path(__file__).with_name('constants.json')
SIN_SD=np.sqrt((1.-1./np.sqrt(1.+4.*np.pi**2))/2.)
HET_RMS=np.sqrt(.45**2+2*.45*.4*np.sqrt(2./np.pi)+.4**2)

def parts(seed,split,n):
    a,b,c,d=[np.random.default_rng(s) for s in np.random.SeedSequence([7321601,seed,split]).spawn(4)]
    x=a.standard_normal((20,2*n),dtype=np.float32).T.copy()
    w=c.permutation(np.repeat([0,1],n))
    return x,w,b,d

def normal_x(task,z):
    if task in ('reversal','linear'):
        x=z.copy()
        x[:,:8]=x[:,:8] @ np.linalg.cholesky(C).T
        return x if task=='linear' else x.astype(float)
    if task=='nonlinear':
        return z @ np.linalg.cholesky(.6**np.abs(np.subtract.outer(np.arange(20),np.arange(20)))).T
    if task in ('MARS','threshold')+FAMILIES:
        return z.astype(float)
    raise ValueError(task)

def rev_g(x):
    s=(x[:,2]*x[:,3]-R)/np.sqrt(1+R*R)
    d=(x[:,10::2]*x[:,11::2]).sum(1)/np.sqrt(5.)
    return s,d

def signal(task,x):
    if task in FAMILIES:return ref(task,x,V)
    if task=='linear':
        return x[:,:8].sum(1,dtype=float)
    if task=='reversal':
        s,d=rev_g(x)
        return np.sqrt((V-8.)/V)*x[:,:8].sum(1)+2.*(s+d)
    return baseline(task,x)

def noise(task,x,b):
    if task!='nonlinear':
        return b.normal(0,3,len(x))
    return t_noise(x,b)

def move(x):
    z=x.copy()
    z[:,0]+=.65
    z[:,4]*=1.45
    return z

def t_noise(x,b):
    # move() changes X1 and X5, and therefore preserves X2 and the noise on each paired row.
    return b.standard_t(5,len(x))*np.sqrt(.6)*3*(.45+.4*abs(x[:,1]))/HET_RMS

def raw_nl(x):
    a,b,c,d,e,f,g,h=x[:,:8].T
    return 1.4*np.sin(a*b)+.6*(c**2-1.)+np.tanh(d*e)+.8*(f>0)*g+.45*h

def raw_term(x,k):
    rng=np.random.default_rng(240519+k)
    out=np.zeros(len(x))
    for j in range(k):
        partner=int(rng.choice([i for i in range(k) if i!=j]))
        a,b,c=rng.uniform([.5,.25,.2],[1.,.5,.35])
        out += a*np.sin(x[:,j])+b*(x[:,j]**2-1.)+c*(x[:,j]*x[:,partner]-.6**abs(j-partner))
    return out

@lru_cache(None)
def calib():
    return json.loads(CAL.read_text())

def baseline(task,x):
    if task=='MARS':
        var=50**2*SIN_SD**2+25*2.01+50
        return np.sqrt(V/var)*(50*np.sin(np.pi*x[:,0]*x[:,1])+5*((x[:,2]-.05)**2-1.0025)+5*(x[:,3]+x[:,4]))
    if task=='threshold':
        steps=np.where(x[:,0:10:2]>0.,1.,-1.)
        return np.sqrt(V/8)*(2*steps[:,0]+steps[:,1:].sum(1))
    if task in ('nonlinear','mixed'):
        c=calib()
        return np.sqrt(V)*(raw_nl(x)-c['nl_mean'])/c['nl_sd']
    raise ValueError(task)

def contrast(task,x,k):
    if task=='MARS':
        z=np.sin(np.pi*x[:,0:k:2]*x[:,1:k:2])/SIN_SD
        return z.sum(1)/np.sqrt(k//2)
    if task=='threshold':
        # Move a split boundary from zero to the Gaussian median of the upper half.
        z=((x[:,:k]>0)&(x[:,:k]<=.6744897501960817)).astype(float)
        return -(z-.25).sum(1)/np.sqrt(k*.25*.75)
    if task in ('nonlinear','mixed'):
        return raw_term(x,k)/calib()['rms_'+str(k)]
    raise ValueError(task)

def contrasts(dgp,x,k):
    if dgp=='linear':
        v=np.zeros(20); v[np.r_[6,7,0:6,8:10][:k]]=(-1.)**np.arange(k)
        v/=np.sqrt(v[:8]@C@v[:8]+v[8:]@v[8:])
        return x@v
    if dgp=='reversal':
        return -rev_g(x)[0 if k==2 else 1]
    return contrast(dgp,x,k)
