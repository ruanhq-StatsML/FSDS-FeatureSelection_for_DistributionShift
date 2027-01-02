"""Read-only parity and coverage checks. From wide run python -B night/trees/verify_prefix.py."""
import os
for var in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
from contextlib import closing
import hashlib, json, sqlite3, zlib
import numpy as np
import treegrid as g
from scoring import forest, measure

def read(path, query):
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=60)) as con:
        return con.execute(query).fetchall()

def restore(row, checksum):
    *case,r,b=row
    rec=json.loads(zlib.decompress(b))
    x,s,seed,energy,perm=g.D.generate(tuple(case),r)
    assert rec[checksum]==hashlib.sha256(x.tobytes()+s.astype('<i8').tobytes()).hexdigest()
    assert rec['seed']==seed==2451+7919*r and rec['energy']==energy
    p=case[0]
    tie=np.random.default_rng(seed+107).random(p)[perm]
    w=np.lexsort((tie,-g.L.marg(x)['W1']))
    rand=np.argsort(np.random.default_rng([seed,554930]).random(p)[perm])
    idx={'full':np.arange(p)}
    for tag,order in [('W1',w),('random',rand)]:
        for pct in (20,50):
            d=(p*pct+99)//100
            if d>=len(s):idx[f'{tag}_{pct}']=np.sort(order[:d])
    assert int(np.isin(w[:len(s)],s).sum())==(rec['W1_hits'] if checksum=='sha' else rec['full']['W1']['hits'])
    return rec,x,s,seed,tie,idx

def legacy():
    rows=read(g.H/'ratio.sqlite',"SELECT * FROM data WHERE p=1000 AND n=100 AND mechanism='nonlinear' AND h=4 AND scheme='k10' ORDER BY r LIMIT 2")
    assert len(rows)==2
    for row in rows:
        rec,x,s,seed,tie,sets=restore(row,'hash')
        # Refit outside both queues. These validations are never counted as trial outputs.
        for tag in ['full','W1_20','W1_50']:
            old=rec[tag]['RF-OOB']
            v=g.evaluate(x,s,seed,tie,sets[tag],0.)['150']
            assert v['kept']/len(s)==old['kept'] and v['hits']==old['hits']
            for key in ['f1','frac','split']:
                assert abs(v[key]-old[key])<1e-12,(key,v[key],old[key])
        print('Historical matrix hash, W1 ranking, RF-OOB full/W1 at 150 trees matched',seed,flush=True)

def high():
    rows=read(g.T/'trees.sqlite',"SELECT * FROM runs WHERE p=2500 AND n=100 AND mechanism='nonlinear' AND h=4 AND scheme='k10' ORDER BY r LIMIT 1")
    assert rows
    rec,x,s,seed,tie,sets=restore(rows[0],'sha')
    assert set(sets)==set(rec['arms'])
    for tag,idx in sets.items():
        k=len(s);d=len(idx)
        y=np.ascontiguousarray(x[:,idx])
        local=np.flatnonzero(np.isin(idx,s))
        prev=np.zeros(4)
        for nt,info,sc in forest(y,local if len(local) else np.array([0]),seed,g.BUDGET):
            u=rec['arms'][tag][str(nt)]
            assert (u['kept'],u['d'])==(len(local),d)
            assert u['split_hits']==round(info['split']*len(local))
            assert u['true_splits']==round(info['mean_splits']*len(local))
            assert u['all_covered']==round(info['all_split']*d)
            assert u['split']==u['split_hits']/k and u['split_hits']<=len(local)
            assert u['split_cond']==(u['split_hits']/len(local) if len(local) else None)
            levels=np.array([u['split_hits'],u['true_splits'],u['all_covered'],u['n_splits']])
            assert np.all(levels>=prev);prev=levels
            score=np.full(x.shape[1],-1e8);score[idx]=sc['RF-OOB']
            z=measure(score,s,tie)
            for col in ['hits','f1','frac']:assert abs(z[col]-u[col])<1e-12,(tag,nt,col)
            assert u['hits']==u['hits_split']+u['hits_no_split']<=len(local)
            assert u['hits_split']<=u['split_hits'] and u['hits_no_split']<=len(local)-u['split_hits']
        print('Original multibudget forest matches',seed,tag,flush=True)

if __name__=='__main__':
    high()
    legacy()
    print('PASS')
