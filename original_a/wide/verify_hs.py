from scoring import *
from bridge import *
from sources.VIMP_hsic_benchmark import compute_hsic_loco_batches
for case in cases:
 x,s,seed=bridge(case,0)
 a=hs(x)
 d=pdist(x);med=np.median(d[d>0])
 # Validate the 1-bandwidth result and the fixed-at-full-sample median input kernel.
 from sources.VIMP_hsic_benchmark import _hsic
 w=np.repeat([0.,1.],len(x)//2);h0=_hsic(x,w,med,1.)
 v=np.array([h0-_hsic(np.delete(x,j,1),w,med,1.) for j in range(x.shape[1])])
 errors=[abs(a['HSIC1']-compute_hsic_loco_batches(x[:100],x[100:])[0]).max(),abs(a['HSICmed']-v).max()]
 print(case,errors)
 assert max(errors)<2e-12
