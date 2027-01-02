"""Follow-up contrast after inspecting the initial 5 repetitions.
Evaluate paired RF-OOB vs MDI and MMD under nonlinear injections on fresh random draws."""
from engine import *
if __name__=='__main__':
    start=time.time()
    for rep in range(100,115):
        for task in task_list('pools'):
            if task[2]!='nonlinear':continue
            now=('_'.join(task)+f'_{rep:03}')
            path=BASE/'grid'/('recheck'+now[5:]+'.json')
            if path.exists():continue
            X,S,seed,kedit=data(task,rep);X=np.ascontiguousarray(X,dtype='f')
            n=len(X)//2;p=X.shape[1]
            rows=all_scores(X,S,seed,trees=(150,),corr=True,hsic=True,et=True)
            item=dict(suite='recheck',panel=task[1],kind=task[2],level=task[3],n=n,p=p,k=len(S),rep=rep,seed=seed,edited_k=kedit,support=S.tolist(),x_sha=hashlib.sha256(X.tobytes()).hexdigest(),results=rows)
            tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(item,allow_nan=False));tmp.replace(path)
        print(rep,round(time.time()-start,2),flush=True)
