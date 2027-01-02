"""Prioritize complete panels at n=100, p=500 inside the same grid.
Jobs share the original locks/checkpoints; no new cell IDs or estimator versions.
"""
from slower import *
def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    lock=(ROOT/'front.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    con=db();t0=time.time()
    for lane in ('other','forest'):(ROOT/lane).mkdir(exist_ok=True)
    b=0
    for h in (4,5,3,6,2,1,0):
        wanted=[j for j,(z,m,k) in enumerate(PARAMS) if z==h and k==10]
        order0=order(b,0,'forest')
        block=int(np.nonzero(order0==wanted[0])[0][0])//3
        assert sorted(order0[3*block:3*block+3])==wanted
        for r in range(REPS):
            for lane in ['forest','other']:run((lane,b,r,block))
            for j in wanted:
                X,S,seed,power=materialize(b,r,j);tie=np.random.default_rng(seed+107).random(X.shape[1])
                for lane in ['mmd','hsic']:
                    insert(con,b,r,j,X,S,seed,power,tie,lane)
            print('core',h,r,round(time.time()-t0,1),flush=True)
    # Now prioritize fully paired results on all slower methods.
    for h in (4,5,3,6,2,1,0):
        for j in [j for j,(z,m,k) in enumerate(PARAMS) if z==h and k==10]:
            for r in range(REPS):
                X,S,seed,power=materialize(b,r,j);tie=np.random.default_rng(seed+107).random(X.shape[1])
                for lane in LANES:insert(con,b,r,j,X,S,seed,power,tie,lane)
                print('all',j,r,round(time.time()-t0,1),flush=True)
def insert(con,b,r,j,X,S,seed,power,tie,lane):
    if con.execute('SELECT 1 FROM runs WHERE b=? AND r=? AND j=? AND mode=?',(b,r,j,lane)).fetchone():return
    t=time.time()
    try:
        q=one(lane,X,S,seed,tie)
        a=np.array([[q[m].get(k,np.nan) for k in FIELDS] for m in METHODS[lane]],dtype='<f8')
        a[:,-1]=power;assert np.isfinite(a[:,:7]).all()
        con.execute('INSERT OR IGNORE INTO runs VALUES (?,?,?,?,?,?)',(b,r,j,lane,time.time()-t,zlib.compress(a.tobytes())))
        con.commit()
    except Exception:
        con.rollback()
        with open(ROOT/'errors.log','a') as w:w.write(repr((b,r,j,lane))+' '+traceback.format_exc()+'\n')
if __name__=='__main__':main()
