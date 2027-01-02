"""Continue only the application and other supplemental panels, skipping saved settings."""
from cross import *
import cross
if __name__=='__main__':
    L=[x for x in items(sys.argv[1].split(',')) if x[0][0] in ('extension','extension2','additional_text') and not outfile(*x).exists()]
    L=sorted(L,key=lambda x:array(*x[0]).shape[1],reverse=True)
    print('Pending',len(L),flush=True)
    if 'fixed' in sys.argv[1] or 'index' in sys.argv[1]:
        import shap
        from econml.dml import CausalForestDML
    if 'boruta' in sys.argv[1]:
        from quickpass import DenseRF,switch
        switch(DenseRF)
    with mp.Pool(int(sys.argv[2])) as pool:
        for _ in pool.imap_unordered(run,L):pass
