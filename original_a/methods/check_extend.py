"""Validate the supplemental FSL-Net scores using the paired benchmark generators."""
from fsl_extend import BASE, WIDE, groups, data, generate_more, np, sys
import csv, hashlib, json
from collections import Counter,defaultdict

def check(omit_modal=False, partial=False):
    src=BASE/'extend_scores.csv'
    with src.open() as f:
        rows=defaultdict(list)
        for row in csv.DictReader(f):
            task=tuple(row[s] for s in ('suite','panel','kind','level'))
            rows[(task,int(row['rep']))].append(row)
    expected={(t,r):label for label,tasks,reps in groups() if label!='modal' or not omit_modal for t in tasks for r in range(reps)}
    assert all(key in expected for key in rows)
    if not partial:assert set(rows)==set(expected)
    counts=Counter(); hashes=Counter(); nrows=0
    for (task,rep),arr in rows.items():
        label=expected[task,rep]
        generator=generate_more if task[0] in ('modal','sensitivity') else data
        X,supp,seed,*_=generator(task,rep)
        X=np.ascontiguousarray(X,dtype='f')
        sha=hashlib.sha256(X.tobytes()).hexdigest()
        assert len(arr)==X.shape[1]<=60
        for j,r in enumerate(arr):
            assert int(r['feature'])==j and int(r['seed'])==seed and r['x_sha']==sha
            assert int(r['truth'])==int(j in supp) and 0<=float(r['score'])<=1
        path=WIDE/'grid'/('_'.join(task)+f'_{rep:03d}.json')
        if path.exists():
            obj=json.loads(path.read_text())
            assert obj['x_sha']==sha and obj['n']==len(X)//2 and obj['p']==X.shape[1]
            assert obj['seed']==seed and obj['support']==supp.tolist()
            hashes[label]+=1
        counts[label]+=1
        nrows+=len(arr)
    print('Task and replicate pairs',dict(counts))
    print('Independent benchmark grid matches',dict(hashes))
    print('Feature scores and regenerated matrix hashes',nrows,sum(counts.values()))
if __name__=='__main__':check('--omit-modal' in sys.argv,'--partial' in sys.argv)
