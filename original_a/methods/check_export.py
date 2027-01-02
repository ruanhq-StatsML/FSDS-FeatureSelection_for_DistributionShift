"""Verify exported scores, matching designs, labels, and archived cohort hashes."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,csv,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
BASE=Path(__file__).resolve().parent
sys.path[0:0]=[str(BASE.parent/'wide'),str(BASE.parent)]
from bridge import bridge,cases
def check(full=True):
    root=next(p for p in [BASE.parent/'wide',BASE.parent] if (p/'bridge.py').exists())
    d=defaultdict(list); nh=0
    for r in csv.DictReader((BASE/'scores.csv').open()):
        d[r['case'],int(r['rep']),r['method']].append(r)
    cnt=Counter()
    for (case,rep,name),rows in d.items():
        X,S,seed=bridge(case,rep)
        assert len(rows)==20 and [int(v['feature']) for v in rows]==list(range(20))
        assert all(int(r['truth'])==int(j in S) and int(r['seed'])==seed and np.isfinite(float(r['score'])) for j,r in enumerate(rows))
        cnt[name]+=1
        file=root/'grid'/f"bridge_{case}_{case}_{rep:03d}.json"
        if file.exists():
            assert json.loads(file.read_text())['x_sha']==hashlib.sha256(X.tobytes()).hexdigest()
            nh+=1
    print('Bridge method by seed by case',dict(cnt))
    print('Matched bridge matrix hashes',nh)
    if full:assert len(cnt)==6 and set(cnt.values())=={40}
    if not (BASE/'pool_scores.csv').exists():return
    d=defaultdict(list);nh=0
    for r in csv.DictReader((BASE/'pool_scores.csv').open()):
        d[r['suite'],r['panel'],r['kind'],r['level'],int(r['rep'])].append(r)
    counts=Counter()
    for (suite,panel,kind,level,rep),rows in d.items():
        file=root/'grid'/f'{suite}_{panel}_{kind}_{level}_{rep:03d}.json'
        assert [int(r['feature']) for r in rows]==list(range(len(rows)))
        assert all(0<=float(r['score'])<=1 for r in rows)
        if file.exists():
            obj=json.loads(file.read_text())
            assert all(r['x_sha']==obj['x_sha'] and int(r['seed'])==obj['seed'] and int(r['truth'])==int(j in obj['support']) for j,r in enumerate(rows))
            nh+=1
        counts[rep]+=1
    print('Pool DGP counts by replicate',dict(counts))
    print('Matched pool matrix hashes',nh)
    assert set(counts.values())=={420}
if __name__=='__main__':check('--partial' not in sys.argv)
