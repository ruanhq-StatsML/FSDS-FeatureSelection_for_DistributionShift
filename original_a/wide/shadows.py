"""Post-benchmark comparison of three RF screening methods on the 420 original panel tasks."""
from cross import *
from collections import defaultdict
def fit(z):
    t,rep=z
    key='_'.join(t)+f'_{rep:03}'
    X,S,seed,edited=data(t,rep);X=np.ascontiguousarray(X,dtype='f')
    s=json.loads((BASE/'grid'/(key+'.json')).read_text())
    assert hashlib.sha256(X.tobytes()).hexdigest()==s['x_sha'] and s['support']==S.tolist()
    tie=np.random.default_rng(seed+107).random(X.shape[1])
    m=aux(X,S,seed,'shadow')
    return [dict(panel=t[1],kind=t[2],level=t[3],rep=rep,method=k,seed=seed,**measure(v,S,tie)) for k,v in m.items()]
if __name__=='__main__':
    t0=time.time(); data_tasks=[(t,i) for i in range(5) for t in task_list('pools')]
    rows=[]
    with mp.Pool(int(sys.argv[1])) as pool:
        for i,R in enumerate(pool.imap(fit,data_tasks,chunksize=2),1):
            rows+=R
            if i%100==0:print(i,round(time.time()-t0,2),flush=True)
    with open(BASE/'results/shadow_check.csv','w') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
