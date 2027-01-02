from engine import *
start=time.time();rows=[]
for task in task_list('uhd'):
    if task[2]=='corr':continue
    for rep in range(10):
        X,S,seed,*_=data(task,rep);X=np.ascontiguousarray(X,dtype='f')
        key=('_'.join(task)+f'_{rep:03}')
        row=measure(cmax(X),S,np.random.default_rng(seed+107).random(X.shape[1]))
        rows.append(dict(key=key,x_sha=hashlib.sha256(X.tobytes()).hexdigest(),method='CorrMax',trees=0,**row))
    print(len(rows),round(time.time()-start,2),flush=True)
(BASE/'results'/'corr_extra.json').write_text(json.dumps(rows))
