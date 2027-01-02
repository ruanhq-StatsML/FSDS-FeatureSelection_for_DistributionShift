"""One restartable stream for the remaining expensive comparators.
A single writer, minimum disk overhead, grouped trial-method BLOBs, one transaction per result.
"""
from large import *
import sqlite3,zlib
LANES=('mmd','hsic','shadow','boruta','datafix','fsl','holdout','fixed','index','loco')
def db():
    con=sqlite3.connect(ROOT/'slow.sqlite',timeout=45)
    con.execute('CREATE TABLE IF NOT EXISTS runs(b INT,r INT,j INT,mode TEXT,seconds REAL,metrics BLOB,PRIMARY KEY(b,r,j,mode)) WITHOUT ROWID')
    return con
def replay():
    ROOT.mkdir(exist_ok=True,parents=True)
    f=(ROOT/'slow.lock').open('a')
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    con=db();success=0;start=time.time()
    # Fix the same primary panel of (b,j) for every repetition, including all intensities,
    # signal depths and support sizes. Spread long jobs across dimensions and sample sizes.
    for i in range(L):
        for r in range(REPS):
            for b in batches():
                j=int(order(b,r,'forest')[i])
                for lane in LANES:
                    if con.execute('SELECT 1 FROM runs WHERE b=? AND r=? AND j=? AND mode=?',(b,r,j,lane)).fetchone():continue
                    t=time.time()
                    try:
                        X,S,seed,power=materialize(b,r,j)
                        tie=np.random.default_rng(seed+107).random(X.shape[1])
                        res=one(lane,X,S,seed,tie)
                        arr=np.array([[res[m].get(k,np.nan) for k in FIELDS] for m in METHODS[lane]],dtype='<f8')
                        arr[:,-1]=power
                        assert np.isfinite(arr[:,:7]).all()
                        con.execute('INSERT INTO runs VALUES (?,?,?,?,?,?)',(b,r,j,lane,time.time()-t,zlib.compress(arr.tobytes())))
                        con.commit();success+=1
                        print(lane,b,r,j,round(time.time()-t,2),success,round(time.time()-start,2),flush=True)
                        del X
                    except Exception:
                        con.rollback()
                        with open(ROOT/'errors.log','a') as w:w.write(repr((b,r,j,lane))+' '+traceback.format_exc()+'\n')
if __name__=='__main__':replay()
