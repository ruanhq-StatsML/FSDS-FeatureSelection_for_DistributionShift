"""Optional CPU acceleration for fsl_extend.py. Compare against the NumPy port."""
import ctypes as ct
from pathlib import Path
import numpy as np
import fsl_port as f
lib=ct.CDLL(str(Path(__file__).resolve().with_name('fsl_cpu_kernels.so')))
fp=ct.c_void_p
lib.patch64.argtypes=[ct.c_int,ct.c_int,fp,fp]
lib.patch64.restype=None
lib.bn64.argtypes=[ct.c_int,fp,fp,fp,fp]
lib.bn64.restype=None
old_conv,old_bn=f.conv,f.bn

def conv(x,name):
    w=f.read_weights();k=w[name+'.weight'];b=w[name+'.bias']
    if k.shape!=(64,64,5) or x.shape[2]!=64 or x.dtype!='f' or x.shape[0]<2:return old_conv(x,name)
    n,p,_=x.shape
    x=np.ascontiguousarray(x)
    y=np.empty((n*p,64),dtype='f')
    # Limit the scratch buffer to retain the current batch in cache.
    stride=max(1,2048//p)
    patches=np.empty((stride*p,320),dtype='f')
    for i in range(0,n,stride):
        chunk=x[i:i+stride]
        rows=len(chunk)*p
        lib.patch64(len(chunk),p,chunk.ctypes.data,patches.ctypes.data)
        np.matmul(patches[:rows],k.reshape(64,320).T,out=y[i*p:i*p+rows])
    y+=b
    return y.reshape(n,p,64)
def bn(x,name):
    if x.shape[2]!=64 or x.dtype!='f' or x.shape[0]<2:return old_bn(x,name)
    w=f.read_weights();a=w[name+'.weight'];b=w[name+'.bias']
    assert a.shape==b.shape==(64,) and a.dtype==b.dtype=='f'
    x=np.ascontiguousarray(x)
    y=np.empty_like(x)
    lib.bn64(x.shape[0]*x.shape[1],x.ctypes.data,a.ctypes.data,b.ctypes.data,y.ctypes.data)
    return y
def enable():
    f.conv,f.bn=conv,bn
def disable():
    f.conv,f.bn=old_conv,old_bn

if __name__=='__main__':
    import time
    f.read_weights()
    for n,p in [(500,20),(500,40),(200,10),(100,3)]:
        X=np.random.default_rng(1354).normal(size=(2*n,p)).astype('f')
        X[n:,:2]+=.4
        disable();t=time.perf_counter()
        raw=f.predict(X[:n],X[n:]);t1=time.perf_counter()
        enable();fast=f.predict(X[:n],X[n:]);t2=time.perf_counter()
        print(n,p,round(t1-t,4),round(t2-t1,4),np.max(np.abs(raw-fast)),flush=True)
        np.testing.assert_allclose(raw,fast,atol=1e-6,rtol=1e-6)
