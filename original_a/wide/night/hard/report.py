"""Read-only snapshot, completed seeds only. Run after source env.sh in wide."""
import sys,os,sqlite3,collections,json,csv,zlib,time,fcntl,shutil,itertools,math
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
F=H.parents[1]; R=F.parent/'retention'
O=H/'summaries';O.mkdir(exist_ok=True)
def active(name):
    with (H/(name+'.lock')).open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        return False
def save(name,rows):
    if not rows:return
    p=O/name;t=p.with_suffix('.%s.tmp'%os.getpid())
    with t.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    t.replace(p)
def mirror():
    (H/'screen_blocks').mkdir(exist_ok=True)
    (R/'blocks').mkdir(exist_ok=True,parents=True)
    for x,y in [(H/'screen_blocks',R/'blocks'),(R/'blocks',H/'screen_blocks')]:
        for p in sorted(x.glob('b*.npz')):
            d=y/p.name
            if not d.exists():
                t=d.with_suffix('.%s.tmp'%os.getpid());shutil.copyfile(p,t);t.replace(d)
            elif p.read_bytes()!=d.read_bytes():
                with np.load(p) as u,np.load(d) as v:
                    assert all(np.array_equal(u[k],v[k]) for k in u.files)
def agg(a):
    return float(np.mean(a))
def main():
    mirror()
    if not (H/'hard.sqlite').exists():print('No hard database yet');return
    db=sqlite3.connect('file:'+str(H/'hard.sqlite')+'?mode=ro',uri=True,timeout=90)
    assert db.execute('pragma quick_check').fetchone()[0]=='ok'
    totals=collections.Counter();stats=[];full=[];paired=[];done=collections.Counter()
    old0=collections.defaultdict(dict)
    if (F/'night/summaries/paired_grid.csv').exists():
        with open(F/'night/summaries/paired_grid.csv') as f:
            for row in csv.DictReader(f):
                if int(row['reps'])==30:old0[(int(row['n_features']),int(row['n_samples_per_domain']),int(row['n_shifted_features']),row['mechanism'],int(round(math.log10(float(row['SNR']))))+5)][row['method']]=float(row['f1'])
    check=0
    sql='SELECT b,k,name,h,mode,r,packed FROM runs ORDER BY b,k,name,h,mode,r'
    with db:
        for key,group in itertools.groupby(db.execute(sql),lambda r:r[:4]):
            b,k,name,h=key;p=(b//8+1)*500;n=100+(b%8)*200
            arms=collections.defaultdict(dict); hashes={}; modes={}
            for _,_,_,_,mode,r,blob in group:
                obj=json.loads(zlib.decompress(blob));assert 0<=r<30 and 2451+7919*r==obj['seed']
                assert hashes.setdefault(r,obj['hash'])==obj['hash']
                assert r not in arms[mode]
                arms[mode][r]=obj
            for mode,part in arms.items():
                totals[mode]+=len(part);done[mode]+=int(len(part)==30)
                modes[mode]=sorted(part)
            old='old' in arms
            info=dict(grid='base' if old else 'hard',p=p,n_per_domain=n,k=k,case=name,SNR=10.**(h-5),chance=k/p)
            both=set(range(30))
            for g in ('core','shadow','boruta','datafix','fsl','holdout','loco','fixed','index'):both.intersection_update(modes.get(g,[]))
            totals['all37']+=len(both);done['all37']+=int(len(both)==30)
            stats.append(dict(**info,**{g:len(modes.get(g,[])) for g in ('old','core','shadow','boruta','datafix','fsl','holdout','loco','fixed','index')},all37=len(both)))
            for mode,part in arms.items():
                if len(part)!=30:continue
                obs=[part[i] for i in range(30)]
                branch='full' if mode in ('old','core') else mode
                for m in obs[0][branch]:
                    a=[r[branch][m] for r in obs]
                    f=np.array([v['f1'] for v in a])
                    typ='X_replay' if old else mode if mode in ['fixed','index'] else 'X'
                    full.append(dict(**info,scope=typ,method=m,reps=30,f1=agg(f),auc=agg([v['auc'] for v in a]),frac=agg([v['frac'] for v in a]),adjusted=agg([v['adjusted'] for v in a]),mcse=float(f.std(ddof=1)/np.sqrt(30)),energy=agg([r['empirical_power'] for r in obs])))
                    ref=old0.get((p,n,k,name,h),{})
                    if old and m in ref:
                        assert abs(ref[m]-agg(f))<1e-7,(info,m)
                        check+=1
                if mode not in ('old','core'):continue
                for tag in ('W1_20','W1_50'):
                    if tag not in obs[0]:continue
                    for m in ('RF-OOB','HSICmed','HSIC1','RF-MDI'):
                        a=[r[tag][m] for r in obs];b0=[r['full'][m] for r in obs]
                        x=np.array([v['f1'] for v in a]);y=np.array([v['f1'] for v in b0]);d=x-y
                        w1=agg([r['full']['W1']['f1'] for r in obs])
                        hw=2.045229642*d.std(ddof=1)/np.sqrt(30)
                        assert all(0<=v['f1']<=v['kept']<=1 for v in a)
                        cut=lambda u,q:agg([r[q] for r in u]) if q in u[0] else ''
                        cpu0=cut(b0,'fit_cpu');cpu1=cut(a,'fit_cpu')+cut(obs,'screen_cpu')
                        paired.append(dict(**info,screen=tag,d=a[0]['d'],method=m,reps=30,retention=cut(a,'kept'),all_survive=agg([v['kept']==1 for v in a]),f1_full=agg(y),f1_screen=agg(x),diff=agg(d),lo=agg(d)-hw,hi=agg(d)+hw,win=int(sum(d>0)),tie=int(sum(d==0)),loss=int(sum(d<0)),W1_alone=w1,diff_vs_W1=agg(x)-w1,auc_full=cut(b0,'auc'),auc_screen=cut(a,'auc'),frac_full=cut(b0,'frac'),frac_screen=cut(a,'frac'),split_full=cut(b0,'split'),split_screen=cut(a,'split'),cpu_full=cpu0,cpu_screen=cpu1,cpu_ratio=cpu1/cpu0))
    db.close()
    save('counts.csv',stats);save('methods30.csv',full);save('screen30.csv',paired)
    summary=dict(utc=time.strftime('%FT%TZ',time.gmtime()),locks={k:active(k) for k in ['core','old','slow']},hard_designs=23520,old_screen_designs=5040,retention_designs=126*len(list((H/'screen_blocks').glob('b*.npz'))),seed_counts=dict(totals),complete_settings=dict(done),matched_base_means=check)
    tmp=O/f'.{os.getpid()}.tmp';tmp.write_text(json.dumps(summary,indent=2));tmp.replace(O/'status.json')
    print(summary)
if __name__=='__main__':main()
