"""Brown-Forsythe statistic for the scale controls. Reuse the exact design and ties."""
from run import *
def bf_score(X):
    n=X.shape[0]//2
    def side(Z):
        z=np.abs(Z-np.median(Z,axis=0)).astype('d')
        return z.mean(0),z.var(0,ddof=1)
    m,v=side(X[:n]); m1,v1=side(X[n:])
    return abs(m-m1)/np.maximum(np.sqrt((v+v1)/n),1e-15)
def score_disp(idx,rep):
    s,t,a,n,p,k,_=grid()[idx]
    path=BASE/'raw'/f'bf_{idx:03}_{rep:03}_150.json'
    if path.exists():return
    X,S,pr,act=make(s,t,a,n,p,k,rep)
    seed=2451+7919*rep
    tie=np.random.default_rng(seed+107).random(p)
    d=dict(idx=idx,rep=rep,seed=seed,trees=150,source=s,kind=t,a=a,n=n,p=p,k=k,
      support=S.tolist(),altered=act.tolist(),mode='bf',scores={'BF':metrics(bf_score(X),S,pr,tie)})
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(d));tmp.replace(path)
if __name__=='__main__':
    for b in range(20):
        for i,(source,kind,*_) in enumerate(grid()):
            if kind in ('null','spread','local','shuffle','drop','insert'):score_disp(i,b)
        print(b,flush=True)
