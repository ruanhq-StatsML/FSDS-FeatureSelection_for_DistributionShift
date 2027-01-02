from engine import *
import scoring_reference
for task in [task_list('bridge')[0],task_list('pools')[1],task_list('pools')[-1],task_list('week')[0],task_list('uhd')[0]]:
    X,S,seed,*_=data(task,0)
    ref=scoring_reference.all_scores(X,S,seed,(50,150),corr=X.shape[1]<=1200,hsic=X.shape[1]<=60)
    new=all_scores(X,S,seed,(50,150),corr=X.shape[1]<=1200,hsic=X.shape[1]<=60)
    assert ref==new,[(x,y) for x,y in zip(ref,new) if x!=y]
    print('identical',task,len(ref),flush=True)
