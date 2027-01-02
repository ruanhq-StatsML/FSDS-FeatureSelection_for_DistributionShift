"""Check regeneration, pairing, X-only fit parity, method budgets and power on fixed seeds."""
import ratio as A
from hard_run import *
def main():
    assert list(L.SN)==list(SN)
    assert len(set(grid()))==len(set(plan()))==23520
    assert len(set(A.plan_r()))==15435
    assert len(set(original()))==5040
    signs=[]
    for b in [0,7,8,32]:
        X,s,w,seed=L.base(b,0)
        Y,t,v,f=base(b,0)
        assert np.array_equal(X,Y) and np.array_equal(s,t[:30]) and np.array_equal(w,v[:30]) and f==seed
    for name in CASES:
        x,s,seed,p=materialize((0,10,name,3),10)
        a=base(0,10)[0]
        assert np.array_equal(x[:100],a[:100])
        assert np.array_equal(np.flatnonzero(np.any(a!=x,axis=0)),np.sort(s))
        y,_,_,q=materialize((0,10,name,5),10)
        assert abs(q/p-100)<.001
    rng=np.random.default_rng(998)
    z=rng.normal(size=(60000,5))
    for name in CASES:
        g=gfun(z,name,109)
        u=np.mean(g**2)
        assert abs(u-1)<.1,(name,u)
        print(name,round(u,5))
    for tag in ('linear','nonlinear','highly_complex','H3','triple'):
        x,s,seed,_,u=A.generate((100,100,tag,4,'k10'),3)
        y,t,f,_,v=A.generate((400,400,tag,4,'k10'),3)
        assert np.array_equal(x[:,np.argsort(u)],y[np.r_[0:100,400:500]][:,np.argsort(v)[:100]])
    x,s,z,q,u=A.generate((100,100,'gated',5,'dense'),0)
    y,t,f,b,v=A.generate((100,100,'gated',5,'dense_energy'),0)
    assert np.array_equal(s,t) and np.isclose(q/b,4)
    from scipy.stats import rankdata
    q0=sqlite3.connect('file:'+str(H/'ratio.sqlite')+'?mode=ro',uri=True)
    p,n,m,h,a,r,raw=q0.execute('SELECT * FROM data ORDER BY p,n,r LIMIT 1').fetchone()
    rec=unpack(raw);x,s,seed,q,perm=A.generate((p,n,m,h,a),r)
    assert rec['hash']==hashlib.sha256(x.tobytes()+s.astype('<i8').tobytes()).hexdigest()
    ties=np.random.default_rng(seed+107).random(p)[perm]
    for lane in ['forest','hsic','other','mmd']:
        ref=L.one(lane,x,s,seed,ties)
        for method,met in ref.items():
            for col in ('f1','auc','frac','adjusted'):assert abs(rec['full'][method][col]-met[col])<1e-10
    for pct in [20,50]:
        sel=np.sort(np.lexsort((ties,-L.marg(x)['W1']))[:(pct*p+99)//100])
        keep=np.isin(sel,s)
        xx=np.ascontiguousarray(x[:,sel])
        _,_,scores=L.forest(xx,np.arange(len(sel)),seed,(150,))[0]
        scores.update(L.hs(xx))
        for name,v in scores.items():
            info=rec['W1_'+str(pct)][name]
            idx=sel[np.lexsort((ties[sel],-v))[:len(s)]]
            assert info['kept']==keep.sum()/len(s) and info['hits']==np.isin(idx,s).sum()
    print('OK. Full model, reduced refits, dimensions, seed couplings, spike supports and energy.')
if __name__=='__main__':main()
