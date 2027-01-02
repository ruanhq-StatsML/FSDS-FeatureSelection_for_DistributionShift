"""Completed cells only. Paired intervals are pointwise MC intervals by seed."""
from report import H,O,active,agg,save
import itertools,sqlite3,json,zlib,os,time
import numpy as np
def ci(d):
    h=2.045229642*np.std(d,ddof=1)/np.sqrt(30);m=agg(d)
    return m,m-h,m+h
def describe(p,n,m,h,a):
    k=10 if a=='k10' else p*2//5
    snr=10.**(h-5);local=snr*(10/k if a=='dense_energy' else 1.)
    return dict(p=p,n_per_domain=n,p_over_n=p/n,p_over_total=p/(2*n),case=m,reference_SNR=snr,scheme=a,k=k,SNR_per_column=local,total_energy=local*k,chance=k/p)
def main():
    if not (H/'ratio.sqlite').exists():print('no ratio database');return
    tbl=[];means=[];counts=[];pairs=[];vectors={};var=[];seconds=0
    db=sqlite3.connect('file:'+str(H/'ratio.sqlite')+'?mode=ro',uri=True,timeout=120)
    assert db.execute('PRAGMA quick_check').fetchone()[0]=='ok'
    for key,group in itertools.groupby(db.execute('SELECT p,n,mechanism,h,scheme,r,record FROM data ORDER BY p,n,mechanism,h,scheme,r'),lambda q:q[:5]):
        info=describe(*key)
        records={r:json.loads(zlib.decompress(blob)) for *_,r,blob in group}
        assert all(z['seed']==2451+7919*r and 0<=r<30 and len(z['full'])==14 for r,z in records.items())
        assert len(set(z['hash'] for z in records.values()))==len(records)
        cpu=sum(z['cpu'] for z in records.values());seconds+=cpu
        counts.append(dict(**info,paired_draws=len(records),cpu_s=cpu,first_utc=time.strftime('%FT%TZ',time.gmtime(min(z['begin'] for z in records.values())))))
        if len(records)<30:continue
        rr=[records[r] for r in range(30)]
        side=lambda g,m,f:np.array([q[g][m][f] for q in rr])
        for m in rr[0]['full']:
            avg=lambda f:agg(side('full',m,f))
            means.append(dict(**info,method=m,reps=30,f1=avg('f1'),auc=avg('auc'),frac=avg('frac'),adjusted=avg('adjusted'),mcse=side('full',m,'f1').std(ddof=1)/np.sqrt(30),observed_snr=agg([q['energy'] for q in rr])))
        for pct in (20,50):
            if 'W1_'+str(pct) not in rr[0]:continue
            for m in ('RF-OOB','HSICmed','HSIC1','RF-MDI'):
                t='W1_'+str(pct);f='full';base='random_'+str(pct)
                x,y,z=[side(key0,m,'f1') for key0 in (t,f,base)]
                w=side(f,'W1','f1')
                d,lo,hi=ci(x-y);dr,lr,hr=ci(x-z);dw,lw,hw=ci(x-w)
                t1=agg(side(t,m,'fit_cpu'))+agg([q['screen_cpu'] for q in rr]);t0=agg(side(f,m,'fit_cpu'))
                assert np.all(x<=side(t,m,'kept')) and np.all(z<=side(base,m,'kept'))
                sp=lambda g:agg(side(g,m,'split')) if m.startswith('RF-') else ''
                tbl.append(dict(**info,screen=t,d=rr[0][t][m]['d'],method=m,reps=30,retention=agg(side(t,m,'kept')),random_retention=agg(side(base,m,'kept')),f1_full=agg(y),f1_screen=agg(x),f1_random_screen=agg(z),W1_alone=agg(w),diff=d,lo=lo,hi=hi,diff_random=dr,lo_random=lr,hi_random=hr,diff_W1=dw,lo_W1=lw,hi_W1=hw,win=int(sum(x>y)),tie=int(sum(x==y)),loss=int(sum(x<y)),adjusted_full=agg(side(f,m,'adjusted')),adjusted_screen=agg(side(t,m,'adjusted')),auc_full=agg(side(f,m,'auc')),auc_screen=agg(side(t,m,'auc')),split_full=sp(f),split_screen=sp(t),split_random=sp(base),cpu_full=t0,cpu_screen=t1,cpu_ratio=t1/t0))
                if m in ('RF-OOB','HSIC1','HSICmed'):vectors.setdefault((*key[2:],pct,m),{})[key[:2]]=(x,y,z,w,side(t,m,'adjusted'),side(f,m,'adjusted'))
    db.close()
    for (name,h,scheme,pct,m),data in vectors.items():
        for (p,n),(pp,nn) in itertools.combinations(sorted(data),2):
            kind='fixed_n' if n==nn else 'fixed_p' if p==pp else 'fixed_ratio' if p*nn==pp*n else None
            if kind is None:continue
            xa,ya,za,wa,qa,sa=data[p,n];xb,yb,zb,wb,qb,sb=data[pp,nn]
            d,lo,hi=ci((xb-yb)-(xa-ya));adj,al,ah=ci((qb-sb)-(qa-sa))
            pairs.append(dict(case=name,reference_SNR=10.**(h-5),scheme=scheme,screen_pct=pct,method=m,contrast=kind,pA=p,nA=n,ratioA=p/n,pB=pp,nB=nn,ratioB=pp/nn,seeds=30,fullA=agg(ya),fullB=agg(yb),screenA=agg(xa),screenB=agg(xb),gainA=agg(xa-ya),gainB=agg(xb-yb),gainB_minus_gainA=d,lo=lo,hi=hi,adjusted_gain_change=adj,adj_lo=al,adj_hi=ah))
    save('ratio_methods30.csv',means);save('ratio_screen30.csv',tbl);save('ratio_contrasts30.csv',pairs);save('ratio_counts.csv',counts)
    report=dict(utc=time.strftime('%FT%TZ',time.gmtime()),locked=active('ratio'),target_settings=15435,target_draws=463050,actual_draws=sum(x['paired_draws'] for x in counts),settings_with_30=sum(x['paired_draws']==30 for x in counts),observed_cpu_seconds=seconds)
    temp=O/f'ratio.{os.getpid()}.tmp';temp.write_text(json.dumps(report,indent=2));temp.replace(O/'ratio_status.json')
    print(report)
if __name__=='__main__':main()
