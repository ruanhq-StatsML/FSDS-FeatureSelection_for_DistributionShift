"""Report complete, paired design rows. Dependencies: Python 3.12 stdlib only."""
import os,sys,math,fcntl,sqlite3,csv,zlib,json,time,statistics as st,gzip,itertools
from pathlib import Path
T=Path(__file__).resolve().parent
def active():
    with (T/'trees.lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        return False
mean=st.fmean
def ci(x):
    half=2.045229642132703*st.stdev(x)/math.sqrt(len(x))
    return mean(x),mean(x)-half,mean(x)+half
def contrast(x,y):
    return ci([a-b for a,b in zip(x,y,strict=True)])
def packmetric(lab,data,out):
    out[lab],out[lab+'_lo'],out[lab+'_hi']=ci(data)
def metadata(p,n,m,h,a):
    k=10 if a=='k10' else 2*p//5
    return dict(p=p,n_per_domain=n,p_over_n=p/n,p_over_total=p/(n*2),mechanism=m,reference_SNR=10.**(h-5),scheme=a,k=k,chance=k/p,
            SNR_per_column=10.**(h-5)*(10/k if a=='dense_energy' else 1))
def records(c,part):
    meta=metadata(*c);p=meta['p'];k=meta['k']
    screens=['full']+(['W1_20','random_20'] if meta['scheme']=='k10' else [])+['W1_50','random_50']
    budgets=[50,150,300,600]
    for r,o in part.items():
        assert 0<=r<30 and o['seed']==2451+7919*r and o['k']==k
        assert sorted(o['arms'])==sorted(screens)
        assert 0<=o['W1_hits']<=k
        for name in screens:
            b=o['arms'][name]
            assert sorted(map(int,b))==budgets
            last=prev=0
            for t in budgets:
                v=b[str(t)]
                assert v['hits_split']+v['hits_no_split']==v['hits']
                assert 0<=v['hits_split']<=v['split_hits']<=v['kept']<=k
                assert v['hits']<=v['kept'] and v['f1']==v['hits']/k
                assert v['split']==v['split_hits']/k and v['split_hits']>=last and v['all_covered']>=prev
                assert v['d']==(p if name=='full' else (p*int(name.split('_')[-1])+99)//100)
                last,prev=v['split_hits'],v['all_covered']
    assert len({v['sha'] for v in part.values()})==len(part)
    if len(part)!=30:return [],[]
    rows=[];pairs=[];obs=[part[r] for r in range(30)];vals={}
    for name,t in itertools.product(screens,budgets):
        v=[o['arms'][name][str(t)] for o in obs]
        g=lambda a:[u[a] for u in v]
        kept=sum(g('kept'));cov=sum(g('split_hits'));correct=sum(g('hits_split'))
        z=dict(**meta,reps=30,screen=name,width=v[0]['d'],n_trees=t,W1_only=mean(o['W1_hits']/k for o in obs),retained=kept/(30*k))
        packmetric('coverage',g('split'),z);packmetric('F1',g('f1'),z)
        z.update(coverage_given_retained=cov/kept if kept else None,
            hit_given_split=correct/cov if cov else None,F1_without_unsplit_hits=correct/(30*k),
            all_p_coverage=mean(g('all_covered'))/p,mean_split_nodes_per_true=mean(g('true_splits'))/k,
            mean_discarded=k-kept/30,mean_retained_not_split=(kept-cov)/30,mean_split_not_topk=(cov-correct)/30,
            mean_topk_hits=mean(g('hits')),mean_unsplit_hits=mean(g('hits_no_split')),mean_topk_zero_scores=mean(g('zero_top')),
            F1_fractional=mean(g('frac')),F1_adjusted=(mean(g('f1'))-k/p)/(1-k/p),
            cpu_sec=mean(g('cpu_sec')),growth_cpu_sec=mean(g('grow_sec')),permutation_cpu_sec=mean(g('score_sec')),
            screen_cpu_sec=mean(g('screen_sec')),empirical_energy=mean(o['energy'] for o in obs),screen_equals_k=int(v[0]['d']==k))
        assert abs(k-z['mean_discarded']-z['mean_retained_not_split']-z['mean_split_not_topk']+z['mean_unsplit_hits']-z['mean_topk_hits'])<1e-8
        vals[name,t]={j:g(j) for j in ('f1','split','frac','cpu_sec')}
        rows.append(z)
    def comp(na,ta,nb,tb,label):
        x=vals[na,ta];y=vals[nb,tb]
        a=dict(**meta,reps=30,comparison=label,screen_A=na,trees_A=ta,screen_B=nb,trees_B=tb)
        for j in ['f1','split','frac']:
            a[j+'_A']=mean(x[j]);a[j+'_B']=mean(y[j])
            diffs=[u-v for u,v in zip(x[j],y[j])]
            packmetric(j+'_diff_A_minus_B',diffs,a)
        a['A_wins']=sum(u>v for u,v in zip(x['f1'],y['f1']))
        a['ties']=sum(u==v for u,v in zip(x['f1'],y['f1']))
        a['B_wins']=30-a['A_wins']-a['ties']
        a['cpu_ratio_A_over_B']=mean(x['cpu_sec'])/mean(y['cpu_sec'])
        pairs.append(a)
    for name in screens:
        for t in budgets:
            if t!=150:comp(name,t,name,150,'trees_within_screen')
            if name.startswith('W1'):
                comp(name,t,'full',t,'screen_at_fixed_trees')
                comp(name,t,'random'+name[2:],t,'screen_against_random')
                if t>150:
                    comp(name,150,'full',t,'screen_against_more_trees')
                    comp(name,t,'full',150,'both_against_baseline')
    return rows,pairs
def main():
    import argparse
    pa=argparse.ArgumentParser()
    pa.add_argument('--db',type=Path,default=T/'trees.sqlite')
    pa.add_argument('--out',type=Path,default=T/'summaries')
    pa.add_argument('--seeds',action='store_true')
    a=pa.parse_args();out=a.out;out.mkdir(exist_ok=True,parents=True)
    if not a.db.exists():print('No committed rows');return
    tmp={};streams={};writers={}
    def add(name,row):
        if name not in writers:
            final=out/name;t=out/f'.{name}.{os.getpid()}.tmp'
            tmp[final]=t;streams[name]=(gzip.open(t,'wt',newline='') if name.endswith('.gz') else open(t,'w',newline=''))
            w=writers[name]=csv.DictWriter(streams[name],fieldnames=list(row));w.writeheader()
        writers[name].writerow(row)
    db=sqlite3.connect('file:'+str(a.db.resolve())+'?mode=ro',uri=True,timeout=90)
    assert db.execute('PRAGMA quick_check').fetchone()[0]=='ok'
    total=nc=rc=high=0
    heads=db.execute('SELECT DISTINCT p,n,mechanism,h,scheme FROM runs ORDER BY n,p,mechanism,h,scheme').fetchall()
    for c in heads:
        rr={r:json.loads(zlib.decompress(raw)) for r,raw in db.execute('SELECT r,record FROM runs WHERE p=? AND n=? AND mechanism=? AND h=? AND scheme=?',c)}
        vals,pairs=records(c,rr)
        nc+=int(len(rr)==30);high+=int(len(rr)==30 and c[0]/c[1]>=10);total+=len(rr)
        rc+=sum(4*len(o['arms']) for o in rr.values())
        meta=metadata(*c)
        todate=lambda dt:time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(dt))
        add('counts.csv',dict(**meta,paired_seeds=len(rr),first_utc=todate(min(u['begin'] for u in rr.values())),last_utc=todate(max(u['begin']+u['wall'] for u in rr.values())),observed_cpu_s=sum(u['cpu'] for u in rr.values())))
        for row in vals:add('curves30.csv',row)
        for row in pairs:add('paired30.csv',row)
        if a.seeds:
            for r,o in sorted(rr.items()):
                for name,arm in o['arms'].items():
                    for nt,v in arm.items():
                        add('seeds.csv.gz',dict(**meta,rep=r,seed=o['seed'],sha256_X_S=o['sha'],screen=name,n_trees=int(nt),W1_hits=o['W1_hits'],start_utc=todate(o['begin']),**v))
    db.close()
    for f in streams.values():f.close()
    for dst,f in tmp.items():f.replace(dst)
    info=dict(utc=time.strftime('%FT%TZ',time.gmtime()),planned_cells=15435,planned_draws=463050,
              committed_draws=total,method_budget_records=rc,cells_with_30=nc,ratio_ge10_with_30=high,partial_cells=len(heads)-nc)
    t=out/f'.status.{os.getpid()}.tmp';t.write_text(json.dumps(info,indent=2));t.replace(out/'status.json')
    print(info)
if __name__=='__main__':main()
