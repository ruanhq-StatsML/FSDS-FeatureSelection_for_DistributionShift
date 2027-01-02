"""Checks on official AI-sandbox/FSL-Net checkpoint and demonstration.
The upstream notebook demos/demo.ipynb reports F1=1 at threshold 0.5.
This is an end-to-end check on its demo, not general score parity with Torch.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from fsl_port import *
g=np.random.default_rng(2451)
w=read_weights()
# Independent direct convolution check for normal and long filters.
for key in ['neural_embedding_net.initial_conv','neural_embedding_net.res_blocks.0.conv2','prediction_net.res_blocks.0.conv1','moment_extraction_net.initial_conv']:
    k=w[key+'.weight']; bias=w[key+'.bias']
    x=g.normal(size=(2,20,k.shape[1])).astype('f')
    t=conv(x,key); e=0.
    for i,j,c in zip(g.integers(2,size=50),g.integers(20,size=50),g.integers(k.shape[0],size=50)):
        val=float(bias[c])
        for b in range(k.shape[2]):
            pos=j+b-k.shape[2]//2
            if 0<=pos<x.shape[1]:
                val+=np.dot(x[i,pos,:].astype('d'),k[c,:,b])
        e=max(e,abs(val-t[i,j,c]))
    print(key,'maximum absolute error',e,flush=True)
    assert e<1.e-4
root=CHECKPOINT.parent.parent/'demo'
a,b,s=[np.load(root/f'covid_0.1_E1_{suffix}.npy',allow_pickle=False) for suffix in ['ref','que','C_positions']]
v=predict(a,b)
sel=np.flatnonzero(v>.5)
f1=2*len(np.intersect1d(s,sel))/(len(s)+len(sel))
print('expected support',s,'selected',sel,'scores',v,'F1',f1)
assert f1==1.
