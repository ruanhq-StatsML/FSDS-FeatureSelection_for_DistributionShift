"""Resume only unfinished independent workers, throttle new starts if memory is tight."""
import time,fcntl,sys,subprocess,os,sqlite3,shutil,collections
from pathlib import Path
from contextlib import closing
D=Path(__file__).resolve().parent;W=D.parents[1];N=W/'night'
def mem():
    return next(int(x.split()[1])//1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
def locked(path):
    with path.open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        return False
def count(path,table):
    if not path.exists():return 0
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=90)) as db:
        return db.execute('select count(*) from '+table).fetchone()[0]
def summary():
    stats={}
    for key,lock in [('bmatch',D/'bmatch.lock'),('slow',N/'large/slow.lock'),('census',N/'census/runner.lock')]:
        if locked(lock):stats[key]='active';continue
        f,tab,n={'bmatch':(D/'bmatch.sqlite','bench',120),'slow':(N/'large/slow.sqlite','runs',1512000),'census':(N/'census/runs.sqlite3','completed',7453)}[key]
        stats[key]='complete' if count(f,tab)==n else 'idle'
    return stats
def run():
    if '--start' not in sys.argv:
        print(summary(),'guard',locked(D/'guard.lock'),'RAM',mem(),flush=True);return
    f=(D/'guard.lock').open('a')
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:print('guard already active');return
    env=dict(os.environ,MALLOC_ARENA_MAX='1',MALLOC_TRIM_THRESHOLD_='65536',NUMEXPR_NUM_THREADS='1')
    last=collections.defaultdict(float);children={};old=None
    while True:
        states=summary()
        if states!=old:print(time.strftime('%FT%TZ',time.gmtime()),states,'RAM',mem(),flush=True);old=states
        if all(t=='complete' for t in states.values()):break
        if (N/'census/STOP').exists() or (N/'arch/PAUSE').exists():break
        for k,s in states.items():
            if s!='idle' or time.time()-last[k]<120:continue
            if k in children:
                code=children[k].poll()
                if code is None:continue
                print('exited',k,code,flush=True)
                del children[k]
            if mem() < {'census':1350,'slow':1210,'bmatch':1100}[k] or shutil.disk_usage(D).free<(105 if k=='census' else 75)*2**20:continue
            cmd,log={'census':(['repeat_cross_compact.py','--jobs','1'],N/'census/run.log'),
                    'slow':([str(D/'resume_slow.py')],N/'slow.log'),'bmatch':([str(D/'bmatch.py')],D/'bmatch.log')}[k]
            with log.open('a') as w:
                children[k]=subprocess.Popen([sys.executable,'-Bu',*cmd],stdout=w,stderr=w,stdin=subprocess.DEVNULL,cwd=W,env=env)
            last[k]=time.time()
            print('launch',k,flush=True)
            break
        time.sleep(25)
if __name__=='__main__':run()
