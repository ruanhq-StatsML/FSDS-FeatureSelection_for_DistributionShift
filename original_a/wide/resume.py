"""Start incomplete workers only. Every worker acquires its own advisory lock."""
import sys,os,fcntl,subprocess,time
from pathlib import Path
here=Path(__file__).resolve().parent;os.chdir(here)
root=here/'night'
for s in ['arch','census','large']:(root/s).mkdir(parents=True,exist_ok=True)
def active(path):
    with open(path,'a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
    return False
def check():
    jobs=[
    ('arch/run.lock','arch/controller.log','python -Bu repeat_archive.py --jobs 1'),
    ('census/runner.lock','census/run.log','python -Bu repeat_cross.py --jobs 2'),
    ('large/forest.lock','forest.log','python -Bu large.py forest 3'),
    ('large/slow.lock','slow.log','python -Bu slower.py'),
    ('large/front.lock','front.log','python -Bu headstart.py')]
    if len(list((root/'large/marginal').glob('*.npz')))<1200:
        jobs.append(('large/marginal.lock','marginal.log','python -Bu large.py marginal 2'))
    else:
        jobs.append(('large/other.lock','other.log','python -Bu large.py other 2'))
    for p,log,cmd in jobs:
        name=p.split('/')[-1]
        if active(root/p):
            print(p,'locked by a live worker');continue
        if '--start' not in sys.argv:print(p,'idle');continue
        if (root/'arch/PAUSE').exists() or (root/'census/STOP').exists():
            raise SystemExit('Pause marker present. Inspect before continuing.')
        with (root/log).open('a') as f:
            pr=subprocess.Popen(['bash','-c','source env.sh; exec '+cmd],cwd=here,stdout=f,stderr=f,stdin=subprocess.DEVNULL)
        print('launched',cmd,'pid',pr.pid,flush=True);time.sleep(.25)
if __name__=='__main__':
    check()
    if '--start' in sys.argv:
        while True:
            time.sleep(90)
            if not active(root/'large/marginal.lock') and len(list((root/'large/marginal').glob('*.npz')))==1200 and not active(root/'large/other.lock') and len(list((root/'large/other').glob('*.npz')))<50400:
                check()
            if not any(active(root/p) for p in ['census/runner.lock','arch/run.lock','large/slow.lock','large/forest.lock','large/front.lock','large/other.lock','large/marginal.lock']):break
