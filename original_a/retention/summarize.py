"""Export only atomically committed, 30-seed blocks. Pure NumPy, no model calls."""
import os,csv,json,time
from pathlib import Path
for nm in ('NUMEXPR_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[nm]='1'
import numpy as np
ROOT=Path(__file__).resolve().parent
WIDE=ROOT.parent/'wide'

def atomic(path,fields,rows):
    temp=path.with_suffix('.tmp')
    with temp.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(fields);w.writerows(rows)
    temp.replace(path)

def export(verify=False):
    with (WIDE/'large_grid.csv').open() as f:params=list(csv.DictReader(f))
    batches=sorted((ROOT/'blocks').glob('b*.npz'));assert batches
    blocks=[];index=[];matched=0
    for f in batches:
        with np.load(f) as z:
            b=int(z['batch']);scores=z['hits'];seeds=z['seeds'];methods=list(z['methods'])
        assert f.stem==f'b{b:02d}' and scores.shape==(30,126,5,3)
        assert np.array_equal(seeds,2451+7919*np.arange(30))
        assert methods==['Welch','KS','BF','VarGap','W1']
        assert np.all(scores[:,:,:,1:]>=scores[:,:,:,:-1])
        if verify:
            for r in range(30):
                raw=WIDE/f'night/large/marginal/{b:02d}_{r:02d}_000.npz'
                if raw.exists():
                    with np.load(raw) as z:
                        ref=z['values'][:,:,3]
                        assert np.array_equal(ref,scores[r,z['indices'],:,0]),(b,r)
                        matched+=ref.size
        blocks.append(scores);index.extend(list(range(126*b,126*(b+1))))
    scores=np.concatenate(blocks,axis=1)
    ks=np.array([int(params[q]['n_shifted_features']) for q in index])
    assert np.all(scores<=ks[None,:,None,None])
    ratio=scores/ks[None,:,None,None];allkeep=scores==ks[None,:,None,None]
    table=np.concatenate([ratio.mean(0),allkeep.mean(0)[:,:,1:],ratio.std(0,ddof=1)[:,:,1:]/np.sqrt(30)],axis=2)
    rows=[]
    for j,t in enumerate(index):
        p=params[t];assert int(p['cell'])==t
        for m,nm in enumerate(methods):
            rows.append([*p.values(),nm,*table[j,m].round(8)])
    atomic(ROOT/'cells.csv',list(params[0])+['screen','top_k_recall','retention20','retention50','all_survive20','all_survive50','se20','se50'],rows)
    rows=[]
    sn=np.array([float(params[q]['SNR']) for q in index]);kinds=np.array([params[q]['mechanism'] for q in index])
    for kind in ('linear','nonlinear','highly_complex'):
        for s in np.unique(sn):
            sel=(kinds==kind)&(sn==s)
            h=ratio[:,sel].mean(1)
            t=np.concatenate([h.mean(0),allkeep[:,sel].mean((0,1))[:,1:],h.std(0,ddof=1)[:,1:]/np.sqrt(30)],axis=1)
            for m,nm in enumerate(methods):
                rows.append([kind,f'{s:.0e}',nm,sum(sel),30,*t[m].round(8)])
    atomic(ROOT/'by_snr.csv',['mechanism','SNR','screen','settings','seeds','top_k_recall','retention20','retention50','all_survive20','all_survive50','se20','se50'],rows)
    info={'blocks':[f.stem for f in batches],'settings':len(index),'paired_trials':len(index)*30,'target_settings':5040,'target_trials':151200,'verified_archive_method_rows':matched if verify else None}
    path=ROOT/'status.json';path.with_suffix('.tmp').write_text(json.dumps(info,indent=2)+'\n');path.with_suffix('.tmp').replace(path)
    print(info,flush=True)
if __name__=='__main__':
    import sys
    export('--verify' in sys.argv)
