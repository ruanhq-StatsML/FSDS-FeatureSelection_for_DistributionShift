"""Call from wide after source env.sh. Probe file locks before restarting."""
from report import H,F,R,active,mirror,O
import subprocess,sys,os,time,json,fcntl,sqlite3,shutil
def locked(p):
    with open(p,'a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        return False
def isdone(name):
    if name=='retention':return len(list((R/'blocks').glob('b*.npz')))==40
    path=H/('ratio.sqlite' if name=='ratio' else 'hard.sqlite')
    if not path.exists():return False
    with sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True,timeout=120) as db:
        if name=='ratio':return db.execute('SELECT count(*) FROM data').fetchone()[0]==463050
        if name=='slow':return db.execute("SELECT count(*) FROM runs WHERE mode NOT IN ('core','old')").fetchone()[0]==23520*30*8
        return db.execute("SELECT count(*) FROM runs WHERE mode=?",(name,)).fetchone()[0]==(23520 if name=='core' else 5040)*30
def main():
    flag='--start' in sys.argv
    if not flag and '--sync' not in sys.argv:
        print('Read-only status. Specify --sync or --start to restore verified retention blocks.')
    else:mirror()
    todo=[]
    for name in ['core','old','slow','ratio','retention']:
        busy=active(name) if name!='retention' else locked(R/'run.lock')
        state='locked' if busy else ('complete' if isdone(name) else 'idle')
        print(name,state,flush=True)
        if state=='idle':todo.append(name)
    print('free MiB',int(shutil.disk_usage(H).free/1024**2))
    if not flag or not todo:return
    cmds=[]
    parts=[k for k in todo if k in ('core','old','slow')]
    if parts:cmds.append((H/'controller.log',[H/'start.py',*parts]))
    if 'ratio' in todo:cmds.append((H/'ratio.log',[H/'ratio.py','2']))
    if 'retention' in todo:cmds.append((R/'run.log',[R/'audit.py']))
    children=[]
    for log,args in cmds:
        with log.open('a') as f:
            children.append(subprocess.Popen([sys.executable,'-Bu',*args],stdout=f,stderr=f,stdin=subprocess.DEVNULL,cwd=F))
    for sub in children:sub.wait()
    if any(s.returncode for s in children):raise SystemExit(1)
if __name__=='__main__':main()
