import multiprocessing as mp, os,sys
from hard_run import H,start
def work(name,n):
    with open(H/(name+'.log'),'a',buffering=1) as f:
        os.dup2(f.fileno(),1);os.dup2(f.fileno(),2)
        start(name,n)
if __name__=='__main__':
    jobs={'core':2,'old':1,'slow':1}
    ps=[mp.get_context('fork').Process(target=work,args=(m,n)) for m,n in jobs.items() if len(sys.argv)<2 or m in sys.argv[1:]]
    for p in ps:p.start()
    for p in ps:p.join()
    if any(p.exitcode for p in ps):raise SystemExit(1)
