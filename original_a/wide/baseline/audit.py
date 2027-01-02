"""Verify design and outputs independently. No RF fits in this script."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from design import *
import csv,json,sys
from scipy.stats import levene
from dispersion import bf_score
from summarize import collect,expected
def audit(final):
    for src,null,change,n,p in [('Pick',41,47,250,2304),('RAG',48,55,250,10000)]:
        for rep in [0,1,3,8,14]:
            x,s,_,_=make(*grid()[null][:-1],rep)
            y,v,_,_=make(*grid()[change][:-1],rep)
            assert np.array_equal(v,s)
            assert np.array_equal(x[:n],y[:n]) and np.array_equal(np.sort(x[n:,s],axis=0),np.sort(y[n:,s],axis=0))
            assert np.array_equal(np.where((x!=y).any(0))[0],np.sort(s))
            assert len(np.unique(x[:,:],axis=0))==2*n
            assert x.shape==(2*n,p)
    z=make(*grid()[5][:-1],95)[0][:,:30]
    b1=bf_score(z)
    b2=levene(z[:100],z[100:],axis=0,center='median').statistic
    assert np.allclose(b1**2,b2,atol=1e-5,rtol=1e-5)
    print('Marginal-preservation, disjoint rows and BF checks passed.')
    print('RAGTruth pools:',[int(np.sum((rag()[2]>=lo)&(rag()[2]<hi))) for lo,hi in [(.1,.5),(.005,.02)]])
    if not final:return
    d,stamp=collect(); assert set(d[['idx','rep','method']].itertuples(index=False,name=None))==expected()
    assert d[d.kind=='null'].altered_k.max()==0
    assert d[d.method=='RF-OOB'].shape[0]==72*20+160
    for i,j in [(47,41),(18,12),(26,19),(55,48)]:
        for b in range(100 if i==55 else 20):
            pair=[json.loads((BASE/'raw'/f'main_{r:03}_{b:03}_150.json').read_text()) for r in [i,j]]
            for method in ['Welch','KS']:
                assert np.allclose(*[x['scores'][method]['true_scores'] for x in pair],rtol=1e-9,atol=1e-10)
                assert pair[0]['scores'][method]['hits']==pair[1]['scores'][method]['hits']
    print('All intended cells, matched supports, no-shift activity and marginal Top-k invariance verified.')
    print('No duplicate or missing method-replicate keys.')
if __name__=='__main__':audit('--design-only' not in sys.argv)
