"""Restart only an unfinished and idle primary 21-cell panel."""
from guard import *
with (D/'front_retry.lock').open('a') as h:
    try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:sys.exit(0)
    while not (N/'arch/PAUSE').exists() and not (N/'census/STOP').exists():
        if not locked(N/'large/front.lock') and mem()>1210 and shutil.disk_usage(D).free>100*2**20:
            db=N/'large/slow.sqlite'
            if db.exists():
                with closing(sqlite3.connect(db.as_uri()+'?mode=ro',uri=True,timeout=90)) as c:
                    if c.execute('select count(*) from runs where b=0 and j%6=1').fetchone()[0]==6300:break
            with (N/'front.log').open('a') as f:
                p=subprocess.run([sys.executable,'-Bu','headstart.py'],stdout=f,stderr=f,cwd=W,env=dict(os.environ,MALLOC_ARENA_MAX='1',MALLOC_TRIM_THRESHOLD_='65536'))
            if not p.returncode:break
            time.sleep(55)
        time.sleep(20)
