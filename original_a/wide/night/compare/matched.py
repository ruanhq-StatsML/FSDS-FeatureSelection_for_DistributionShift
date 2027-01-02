"""Across-seed stability, paired only within identical matrices. Run from wide."""
from pathlib import Path
from statistics import fmean as avg,stdev
import math,sys,os,sqlite3,csv,zlib,json,itertools,struct
from contextlib import closing
C=Path(__file__).resolve().parent
N=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else C.parent
O=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else C/'summaries'
O.mkdir(exist_ok=True,parents=True)
def connect(s):
    return closing(sqlite3.connect((N/s).as_uri()+'?mode=ro',uri=True,timeout=120))
def write(name,rr):
    if not rr:return
    tmp=O/f'.{name}.{os.getpid()}.tmp'
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    tmp.replace(O/name)
def decode(blob):return json.loads(zlib.decompress(blob))
def interval(x):
    h=2.04522964213*stdev(x)/math.sqrt(len(x))
    return avg(x),avg(x)-h,avg(x)+h
rows=[];tests=[];counts=[]
def export(grid,p,n,k,snr,mechanism,values):
    info=dict(grid=grid,p=p,n=n,ratio=p/n,k=k,snr=snr,mechanism=mechanism,random=k/p)
    methods={m:[q[i] for i in range(30)] for m,q in values.items() if set(q)==set(range(30))}
    counts.append(dict(**info,**{m:len(values.get(m,{})) for m in ['RF-OOB','RF-Boruta','BorutaPy']}))
    if 'RF-OOB' not in methods:return
    z=methods['RF-OOB']
    for m,q in methods.items():
        sd=stdev(q);mu,lo,hi=interval(q);d,dl,dh=interval([u-v for u,v in zip(z,q)])
        rows.append(dict(**info,method=m,seeds=30,F1=mu,sd=sd,mean_lowest3=avg(sorted(q)[:3]),zero_hits=sum(t==0 for t in q),lo=lo,hi=hi,
            RF150_minus_method=d,diff_lo=dl,diff_hi=dh,RF150_wins=sum(u>v for u,v in zip(z,q)),ties=sum(u==v for u,v in zip(z,q)),RF150_losses=sum(u<v for u,v in zip(z,q))))
        for i,f in enumerate(q):tests.append(dict(**info,seed=2451+7919*i,method=m,F1=f))
with connect('trees/trees.sqlite') as tr,connect('compare/bmatch.sqlite') as b:
    for name in ('linear','nonlinear'):
        q={r:decode(blob) for r,blob in tr.execute("SELECT r,record FROM runs where p=10000 and n=100 and mechanism=? and h=4 and scheme='k10'",(name,))}
        v={'W1':{i:t['W1_hits']/10 for i,t in q.items()}}
        for tag in ('full','W1_20','W1_50'):
            for nt in ('50','150','300','600'):
                label='RF-OOB' if tag=='full' and nt=='150' else tag+'_'+nt
                v[label]={i:t['arms'][tag][nt]['f1'] for i,t in q.items()}
        for i,m,seed,sha,f1 in b.execute('select rep,method,seed,sha,f1 from bench where mechanism=?',(name,)):
            if i not in q:continue
            assert seed==q[i]['seed'] and sha==q[i]['sha']
            v.setdefault(m,{})[i]=f1
        export('ratio',10000,100,10,.1,name,v)
with connect('hard/hard.sqlite') as db:
    for b,k,m,h in db.execute("SELECT DISTINCT b,k,name,h FROM runs WHERE mode='boruta' or mode='shadow'").fetchall():
        by={};hashes={}
        for mo,i,blob in db.execute("SELECT mode,r,packed FROM runs WHERE b=? AND k=? AND name=? AND h=? AND mode IN ('core','shadow','boruta')",(b,k,m,h)):
            t=decode(blob)
            assert t['seed']==2451+7919*i and hashes.setdefault(i,t['hash'])==t['hash']
            for name,s in t['full' if mo=='core' else mo].items():
                if name in ('RF-OOB','RF-Boruta','BorutaPy','RF-Shadow','W1','MMD-LOCO'):by.setdefault(name,{})[i]=s['f1']
        export('hard',(b//8+1)*500,100+200*(b%8),k,10.**(h-5),m,by)
# The large-grid RF data are in block files and share the original deterministic (cell, rep) key.
import numpy as np
with connect('large/slow.sqlite') as db:
    for j, in db.execute("SELECT DISTINCT j FROM runs WHERE b=0 AND mode='boruta' GROUP BY j HAVING count(*)=30").fetchall():
        by={}
        for i,mo,blob in db.execute("SELECT r,mode,metrics from runs where b=0 and j=? and mode in ('shadow','boruta','mmd')",(j,)):
            s=np.frombuffer(zlib.decompress(blob),'<f8').reshape(-1,11)
            for ix,name in enumerate({'shadow':['RF-Shadow','RF-Boruta','RF-PIMP'],'boruta':['BorutaPy'],'mmd':['MMD-LOCO']}[mo]):
                by.setdefault(name,{})[i]=s[ix,0]
        for lane,idx,name in [('forest',0,'RF-OOB'),('marginal',4,'W1')]:
            for f in (N/'large'/lane).glob('00_*.npz'):
                i=int(f.stem.split('_')[1])
                with np.load(f) as z:
                    mask=np.flatnonzero(z['indices']==j)
                    if len(mask):
                        assert len(mask)==1 and i not in by.setdefault(name,{})
                        by[name][i]=z['values'][mask[0],idx,0]
        export('large',500,100,5+5*(j%6),10.**(j//18-5),('linear','nonlinear','highly_complex')[(j//6)%3],by)
write('paired_stability.csv',rows);write('stability_seeds.csv',tests);write('matched_counts.csv',counts)
for r in rows:
    if r['method'] in ('RF-OOB','RF-Boruta','BorutaPy','W1','W1_20_600','full_600'):
        print(r['grid'],r['mechanism'],r['method'],*[round(r[k],4) for k in ('F1','sd','mean_lowest3','zero_hits','diff_lo','diff_hi')])
