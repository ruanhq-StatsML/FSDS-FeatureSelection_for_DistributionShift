"""Optional disjoint-tail workers. Skip finished jobs. Deterministic, atomic outputs."""
from large import *
if __name__=='__main__':
    lane='marginal';t=time.time()
    lock=(ROOT/'boost.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with mp.Pool(int(sys.argv[1])) as pool:
        it=pool.imap_unordered(trial,(z for z in reversed(list(schedule(lane))) if not path(*z).exists()),chunksize=1)
        for i,x in enumerate(it):
            if not i%25:print(i,round(time.time()-t,2),flush=True)
