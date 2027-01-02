"""From wide/ after source env.sh. Repair a failed FSL-Net cell, using the actual slow.lock."""
import sys,os,fcntl,time,sqlite3,zlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
def recover(b,r,j):
    root=Path('night/large')
    with (root/'slow.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:print('Active worker, skip');return
        if (Path('night/census/STOP').exists() or Path('night/arch/PAUSE').exists()):return
        import large as L,slower
        assert root.resolve()==L.ROOT.resolve()
        db=slower.db()
        key=(b,r,j,'fsl')
        if db.execute('select 1 from runs where b=? and r=? and j=? and mode=?',key).fetchone():
            print('Already committed');return
        import stream_fsl as sf
        import fsl_port
        fsl_port.predict=sf.predict
        start=time.time()
        X,S,seed,power=L.materialize(b,r,j)
        tie=np.random.default_rng(seed+107).random(X.shape[1])
        print(key,seed,X.shape,flush=True)
        res=L.one('fsl',X,S,seed,tie)
        assert set(res)==set(L.METHODS['fsl'])
        arr=np.array([[res[m].get(k,np.nan) for k in L.FIELDS] for m in L.METHODS['fsl']],dtype='<f8')
        arr[:,-1]=power
        assert np.isfinite(arr[:,:7]).all()
        with db:db.execute('INSERT INTO runs VALUES (?,?,?,?,?,?)',(*key,time.time()-start,zlib.compress(arr.tobytes())))
        assert zlib.decompress(db.execute('SELECT metrics FROM runs WHERE b=? and r=? and j=? and mode=?',key).fetchone()[0])==arr.tobytes()
        db.close();print('Committed',key,round(time.time()-start,2),flush=True)
if __name__=='__main__':recover(*map(int,sys.argv[1:]))
