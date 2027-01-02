"""NumPy inference port of AI-sandbox/FSL-Net at published defaults.
Checkpoint only parsed as a ZIP of metadata and contiguous FloatStorage arrays.
No Python objects are unpickled. This intentionally includes the upstream histogram
first bin behavior, the lower median for even n and batch statistics at inference.
"""
from pathlib import Path
import hashlib,pickletools,zipfile
from functools import lru_cache
import numpy as np
from scipy.special import expit
CHECKPOINT=Path(__file__).resolve().parent/'fsl/fslnet.pth'
EXPECTED='c6c8de976f1b20cf779cb8dbb5836873753493a80a0cae41b70c99fb78bab862'
@lru_cache(None)
def read_weights():
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()==EXPECTED
    weights={}
    with zipfile.ZipFile(CHECKPOINT) as z:
        assert z.read('fslnet/byteorder')==b'little'
        ops=[(op.name,x) for op,x,_ in pickletools.genops(z.read('fslnet/data.pkl'))]
        assert set(x for op,x in ops if op=='GLOBAL')=={'collections OrderedDict','torch._utils _rebuild_tensor_v2','torch FloatStorage'}
        for i,(op,key) in enumerate(ops):
            if op!='BINUNICODE' or not key.endswith(('.weight','.bias')):continue
            j=i
            while ops[j][0]!='BINPERSID':j+=1
            num=[v for kind,v in ops[i:j] if kind=='BINUNICODE' and v.isdigit()]
            assert len(num)==1
            arr=np.frombuffer(z.read('fslnet/data/'+num[0]),dtype='<f4')
            assert ops[j+1]==('BININT1',0)
            j+=2
            shape=[]
            while ops[j][0].startswith('BININT'):
                shape.append(ops[j][1]);j+=1
            assert ops[j][0]=='TUPLE'+str(len(shape))
            j+=2;stride=[]
            while ops[j][0].startswith('BININT'):
                stride.append(ops[j][1]);j+=1
            arr=arr.reshape(tuple(shape))
            assert tuple(stride)==tuple(i//4 for i in arr.strides)
            weights[key]=arr
    assert len(weights)==112 and weights['prediction_net.initial_bn.weight'].size==335
    return weights
def conv(x,name):
    # x is (sample, feature, channel). Parameters are (out, in, width).
    w=read_weights();k=w[name+'.weight'];b=w[name+'.bias'];m,c,d=k.shape
    n,p,C=x.shape; assert d%2 and C==c
    pads=np.pad(x,((0,0),(d//2,d//2),(0,0)))
    a=np.lib.stride_tricks.sliding_window_view(pads,d,axis=1)
    y=a.reshape(n*p,c*d)@k.reshape(m,c*d).T
    return (y+b).reshape(n,p,m)
def bn(x,name):
    w=read_weights();a=w[name+'.weight'];b=w[name+'.bias']
    center=x.mean((0,1),dtype='d');var=x.var((0,1),dtype='d')
    return ((x-center)/np.sqrt(var+1.e-5)*a+b).astype('f')
def blocks(x,section,n):
    for i in range(n):
        name=section+'.res_blocks.'+str(i)
        proj=name+'.match_dimensions.'
        res=bn(conv(x,proj+'0'),proj+'1') if proj+'0.weight' in read_weights() else x
        y=np.tanh(bn(conv(x,name+'.conv1'),name+'.bn1'))
        x=bn(conv(y,name+'.conv2'),name+'.bn2')+res
    return x
def stats(x,u):
    m=x.mean(0)
    idx=(len(x)-1)//2
    lower_med=np.partition(x,idx,axis=0)[idx]
    scalar=np.stack([m,(x**2).mean(0),(x**3).mean(0),lower_med,x.std(0,ddof=1),np.abs(x-m).mean(0)],axis=1)
    thresholds=np.linspace(0,1,100,dtype='f')
    cdf=(u[:,:,None]<=thresholds).mean(0,dtype='f')
    hist=np.column_stack([np.full(len(cdf),cdf[0,0],dtype='f'),np.diff(cdf,axis=1)])
    return np.hstack([scalar,cdf,hist])
def moments(x):
    return np.maximum(0,bn(conv(x[...,None],'moment_extraction_net.initial_conv'),'moment_extraction_net.bn')).mean(0)
def predict(x0,x1):
    X=np.vstack((x0,x1)).astype('f')
    assert min(len(x0),len(x1),X.shape[1])>1
    N=len(x0)
    v=X.std(0,dtype='d',ddof=1).astype('f')
    rng=np.ptp(X,axis=0)
    U=(X-X.min(0))/np.where(rng>0,rng,1)
    X=(X-X.mean(0,dtype='d').astype('f'))/np.where(v>0,v,1)
    X[:,v==0]=0
    h=blocks(bn(conv(X[...,None],'neural_embedding_net.initial_conv'),'neural_embedding_net.initial_bn'),'neural_embedding_net',5)
    def embed(idx):
        return np.hstack((stats(X[idx],U[idx]),h[idx].mean(0),moments(X[idx])))
    a,b=embed(slice(None,N)),embed(slice(N,None))
    z=(a[:,0]-b[:,0])/(a[:,4]+1.e-5)
    D=(a-b)**2/(np.linalg.norm(a,axis=0)+1.e-5)
    p=np.column_stack([D,z])[None]
    h=blocks(bn(p,'prediction_net.initial_bn'),'prediction_net',7)
    return expit(conv(h,'prediction_net.final_conv')).ravel().astype(float)
if __name__=='__main__':
    print('Parsed',len(read_weights()),'tensors.')
    g=np.random.default_rng(2451)
    for t in (0,.6,2.):
        X=g.normal(size=(200,20)).astype('f')
        X[100:,:2]+=t
        print(t,predict(X[:100],X[100:]))
