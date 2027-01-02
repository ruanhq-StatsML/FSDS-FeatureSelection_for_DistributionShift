"""Match the existing RF-Boruta and BorutaPy methods to two prespecified 10k panels."""
from pathlib import Path
import sys,os,hashlib,fcntl,time,sqlite3,traceback,multiprocessing as mp
Z=Path(__file__).resolve().parent
sys.path.insert(0,str(Z.parent/'hard'))
import ratio as D
from fastlabel import fast as ft,mdi
import numpy as np
def sequential_mdi(trees):
    """Equally weighted tree importances, same float64 row order as fastlabel.mdi."""
    p=trees[0].tree_.n_features
    total=np.zeros(p,dtype=np.float64)
    count=0
    for t in trees:
        if t.tree_.node_count>1:
            total+=t.tree_.compute_feature_importances()
            count+=1
    if count==0:return total
    total/=count
    return total/total.sum()
def setup_boruta():
    import quickpass as qp
    for p,n,t in [(100,100,105),(20000,40,47)]:
        X=np.random.default_rng(2451).standard_normal((n,p),dtype='f')
        trees=ft(X,2451,t,depth=5).estimators_
        assert np.array_equal(mdi(trees),sequential_mdi(trees))
    qp.switch(qp.DenseRF)
    qp.mdi=sequential_mdi
    print('BorutaPy MDI parity PASS',flush=True)
    return qp.aux
def shadow(X,seed):
    # Exact RF-Boruta arm from cross.aux; excludes separate shadow/PIMP arms.
    p=X.shape[1];rng=np.random.default_rng(seed+3);wins=np.zeros(p);cum=np.zeros(p)
    for it in range(5):
        A=np.apply_along_axis(rng.permutation,0,X)
        v=mdi(ft(np.ascontiguousarray(np.hstack((X,A))),seed+3+it,100).estimators_)
        wins+=v[:p]-v[p:].max()>0;cum+=v[:p]
    return wins+cum/(cum.max()+1e-12)*1e-3
def conn():
    q=sqlite3.connect(Z/'bmatch.sqlite',timeout=90)
    q.execute('CREATE TABLE IF NOT EXISTS bench(mechanism text,rep int,method text,seed int,sha text,f1 real,frac real,auc real,cpu real,PRIMARY KEY(mechanism,rep,method)) WITHOUT ROWID')
    return q
def loop(i,workers,method):
    q=conn()
    if method=='BorutaPy':aux=setup_boruta()
    for m in ('linear','nonlinear'):
        for r in range(i,30,workers):
            if q.execute('select 1 from bench where mechanism=? and rep=? and method=?',(m,r,method)).fetchone():continue
            X,S,seed,_,perm=D.generate((10000,100,m,4,'k10'),r)
            sha=hashlib.sha256(X.tobytes()+S.astype('<i8').tobytes()).hexdigest()
            tie=np.random.default_rng(seed+107).random(X.shape[1])[perm]
            try:
                t=time.process_time()
                if method=='RF-Boruta':v=shadow(X,seed)
                else:
                    v=aux(X,S,seed,'boruta')['BorutaPy']
                sec=time.process_time()-t
                z=D.L.measure(v,S,tie)
                q.execute('insert into bench values(?,?,?,?,?,?,?,?,?)',(m,r,method,seed,sha,z['f1'],z['frac'],z['auc'],sec));q.commit()
                print(m,r,method,round(sec,3),flush=True)
            except Exception:
                q.rollback()
                with open(Z/'errors.log','a') as f:print(m,r,method,traceback.format_exc(),file=f)
                raise
if __name__=='__main__':
    ff=(Z/'bmatch.lock').open('a')
    try:fcntl.flock(ff,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:sys.exit('bmatch active')
    for name,nj in [('RF-Boruta',2),('BorutaPy',1)]:
        ps=[mp.get_context('fork').Process(target=loop,args=(i,nj,name)) for i in range(nj)]
        for p in ps:p.start()
        for p in ps:p.join()
        if any(p.exitcode for p in ps):raise SystemExit(1)
