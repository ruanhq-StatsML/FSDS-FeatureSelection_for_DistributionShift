"""Single fork pool and SQLite writer for the two distinct sets of scores."""
from interaction import *
def both(t):
    mode,task=t
    return mode,(supplemental(task) if mode=='diagnostic' else evaluate(task))
def main(njobs):
    locks=[]
    for name in ['run.lock','diag.lock']:
        lock=(HERE/name).open('a')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        locks.append(lock)
    for N in (200,400):
        moments(np.random.default_rng(987).normal(size=(N,12)),check=True)
    with mp.get_context('fork').Pool(njobs) as pool:
        db=connect()
        db.execute('create table if not exists diagnostic(name text,p int,n int,k int,r int,data blob,primary key(name,p,n,k,r)) without rowid')
        modes=('runs','diagnostic')
        old={t:set(db.execute(f'select name,p,n,k,r from {t}')) for t in modes}
        for c in CELLS:
            tasks=[(mode,(*c,r)) for r in range(30) for mode in modes if (*c,r) not in old[mode]]
            print(time.strftime('%FT%TZ',time.gmtime()),c,len(tasks),'missing method groups',flush=True)
            for i,(t,(task,raw)) in enumerate(pool.imap_unordered(both,tasks,chunksize=1)):
                while True:
                    try:
                        db.execute(f'insert into {t} values (?,?,?,?,?,?)',(*task,raw));db.commit();break
                    except sqlite3.OperationalError as e:
                        db.rollback()
                        if 'full' not in str(e) and 'locked' not in str(e):raise
                        time.sleep(15)
                if i%10==9:print(time.strftime('%FT%TZ',time.gmtime()),c,i+1,'added',flush=True)
        print('complete',flush=True)
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 2)
