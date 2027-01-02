"""Back off on repeated resource pressure, skip an existing owner and keep all trial budgets."""
from guard import *
with (D/'archive_retry.lock').open('a') as h:
    try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:sys.exit(0)
    import json
    while not (N/'arch/PAUSE').exists():
        meta=N/'arch/status.json'
        if meta.exists() and json.loads(meta.read_text()).get('remaining')==0:break
        if not locked(N/'arch/run.lock') and mem()>1500 and shutil.disk_usage(D).free>75*2**20:
            with (N/'arch/controller.log').open('a') as lg:
                p=subprocess.run([sys.executable,'-Bu','repeat_archive.py','--jobs','1'],cwd=W,stdout=lg,stderr=lg,env=dict(os.environ,MALLOC_ARENA_MAX='1',MALLOC_TRIM_THRESHOLD_='65536'))
            if p.returncode==0:break
            time.sleep(60)
        time.sleep(20)
