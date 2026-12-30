"""Read an immutable or live run in short transactions. No pooling across cells."""
import math, statistics as st, sqlite3, json, zlib, gzip, csv, sys, itertools
from pathlib import Path
B=Path(__file__).resolve().parent
W=B.parents[1]
out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
source=(B/'dependency.sqlite') if len(sys.argv)==2 else Path(sys.argv[2])
def write(path,rows):
    if not rows:return
    with (out/path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ci(a):
    assert len(a)==30
    m=st.fmean(a);q=2.045229642132703*st.stdev(a)/math.sqrt(30)
    return m,m-q,m+q
def stats(a,txt):
    m,l,h=ci(a)
    return {txt:m,txt+'_lo':l,txt+'_hi':h}
base=sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True,timeout=90)
assert base.execute('pragma quick_check').fetchall()==[('ok',)]
def data(t):
    res={}
    for *c,r,d in base.execute('select name,p,n,k,r,data from '+t+' order by name desc,p,k,r'):
        z=json.loads(zlib.decompress(d))
        assert 0<=r<30 and z['seed']==2451+7919*r and len(z['sha'])==64
        res.setdefault(tuple(c),{})[r]=z
    return res
a,b=data('runs'),data('diagnostic');base.close()
raw=[];cells=[];pairs=[];counts=[];xmap={}
for c in a:
    name,p,n,k=c
    idx=dict(DGP=name,p=p,n_per_domain=n,k=k,p_over_n=p/n,chance=k/p)
    rr=sorted(set(a[c])&set(b.get(c,{})))
    counts.append(dict(**idx,core=len(a[c]),diagnostic=len(b.get(c,{})),paired=len(rr)))
    if len(rr)!=30:continue
    methods={}
    for r in rr:
        u=a[c][r];v=b[c][r]
        assert u['sha']==v['sha'] and u['seed']==v['seed']
        assert not u['rows'].keys() & v['rows'].keys()
        S=u['support'];assert len(S)==k and len(set(S))==k
        for m,s in {**u['rows'],**v['rows']}.items():
            assert len(set(s['top']))==len(s['top'])==k and min(s['top'])>=0 and max(s['top'])<p
            assert s['selected']==[j for j,z in enumerate(S) if z in s['top']]
            assert 0<=s['hits']==len(s['selected'])<=s['kept']<=k
            if 'split' in s:assert 0<=s['split']<=s['kept']
            rec=dict(**idx,rep=r,seed=u['seed'],sha=u['sha'],method=m,hits=s['hits'],F1=s['hits']/k,
                     kept=s['kept']/k,coverage=s.get('split',0)/k if 'split' in s else '',domain_auc=s.get('domain_auc',''))
            for group,i,j in [('three_way',0,3),('sine_pair',3,5),('tail_pair',5,7)]:
                rec[group]=sum(i<=e<j for e in s['selected'])/(j-i) if name=='MixedOrder' else ''
            raw.append(dict(**rec,truth0=' '.join(map(str,S)),top0=' '.join(map(str,s['top']))))
            methods.setdefault(m,[]).append(rec)
            if p==12:xmap[m,r]=s['hits']
    expected=17+4 if p==12 else (25+8 if k>p*.2 else 33+12)
    assert len(methods)==expected,(c,len(methods),expected)
    def values(m,x):return [u[x] for u in methods[m]]
    for m,records in methods.items():
        f=values(m,'F1')
        def avg(col):
            x=values(m,col)
            return '' if x[0]=='' else st.fmean(x)
        q=dict(**idx,method=m,reps=30,**stats(f,'F1'),adjusted=(st.fmean(f)-k/p)/(1-k/p),
               retained=avg('kept'),coverage=avg('coverage'),mean_hits=avg('hits'),perfect=sum(z==1 for z in f),
               mean_domain_auc=avg('domain_auc'),three_way=avg('three_way'),sine_pair=avg('sine_pair'),tail_pair=avg('tail_pair'))
        cells.append(q)
    targets=[('full_600','full_150'),('PairTriple','Pair'),('PairTriple','full_150'),('PairTriple','CorrMax'),
             ('PairTriple','W1'),('PairTriple','PermutedLabels'),('PairTriple','Triple'),('PairTriple','PairTriple_20_600')]
    for pct in [20,50]:
        for t in [50,150,300,600]:
            suffix=f'_{pct}_{t}'
            for one,two in [('W1','random'),('PairTriple','W1'),('PairTriple','random')]:
                targets.append((one+suffix,two+suffix))
            for tag in ['W1','PairTriple']:
                targets.append((tag+suffix,'full_'+str(t)))
    for left,right in targets:
        if left not in methods or right not in methods: continue
        v=[x-y for x,y in zip(values(left,'F1'),values(right,'F1'),strict=True)]
        pairs.append(dict(**idx,A=left,B=right,n_paired=30,**stats(v,'F1_A_minus_B'),
                          wins=sum(e>0 for e in v),ties=sum(e==0 for e in v),losses=sum(e<0 for e in v)))
assert len({(x['DGP'],x['p'],x['n_per_domain'],x['k'],x['rep'],x['method']) for x in raw})==len(raw)
write('cells.csv',cells);write('paired.csv',pairs);write('actual.csv',counts);write('per_seed.csv',raw)
if xmap and (W/'results/replicates.csv').exists():
    checks={}
    def scan(f):
        for row in csv.DictReader(f):
            if row['panel']!='MixedOrder':continue
            m=row['method'];tag='full_150' if m=='RF-OOB' else m
            j=int(row['rep'])
            if (tag,j) in xmap:
                assert (tag,j) not in checks and int(row['seed'])==2451+7919*j
                assert xmap[tag,j]==int(float(row['hits']))
                checks[tag,j]=dict(method=tag,rep=j,hits=xmap[tag,j],prior_hits=row['hits'])
    with (W/'results/replicates.csv').open() as f:scan(f)
    for path in (W/'night/arch/cells').glob('*week*.csv.gz'):
        with gzip.open(path,'rt') as f:scan(f)
    write('overlap.csv',list(checks.values()))
    print('Original identical hits',len(checks))
for q in counts:print(q['DGP'],q['p'],q['k'],q['paired'])
if (out/'transfer_seed.csv').exists():
    alt=list(csv.DictReader((out/'transfer_seed.csv').open()))
    x=[]
    for name,grp in itertools.groupby(alt,lambda t:t['name']):
        g=list(grp)
        assert sorted(int(d['rep']) for d in g)==list(range(30)) and all(int(d['seed'])==2451+7919*int(d['rep']) for d in g)
        ms=list(g[0])[9:]
        ms=['Pair','Triple','PairTriple','RF-OOB','W1','HSIC1','HSICmed','W1_20_150','W1_50_150']
        score={k:st.fmean(float(t[k]) for t in g) for k in ms}
        x.append(dict(DGP=name,p=500,n_per_domain=100,k=10,SNR=.1,n_paired=30,chance=.02,**score,
            **stats([float(v['PairTriple'])-float(v['RF-OOB']) for v in g],'difference_vs_RF')))
    write('transfer.csv',x)
