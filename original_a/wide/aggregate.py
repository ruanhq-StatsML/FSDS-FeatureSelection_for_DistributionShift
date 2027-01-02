from engine import *
import pandas as pd
from collections import Counter
from controls import tasks as control_tasks
from broaden import more
HERE=BASE/'results'; META=['suite','panel','kind','level','n','p','k']
ID=META+['rep','seed']; MD=['method','trees']
CK=META+MD
F=['hits','f1','frac','auc','adjusted','precision10','zeros','split','all_split','mean_splits','domain_auc','edited_k']
def save(frame,file):
    frame.to_csv(HERE/(file+'.csv'),float_format='%.10g',index=False)
def grid():
    report={}
    for path in sorted((BASE/'grid').glob('*.json')):
        obj=json.loads(path.read_text()); key=path.stem
        assert key=='_'.join(str(obj[k]) for k in META[:4])+f"_{obj['rep']:03}"
        assert obj['seed']==2451+7919*obj['rep']
        assert obj['k']==len(set(obj['support'])) and min(obj['support'])>=0 and max(obj['support'])<obj['p']
        report[key]=obj
    extra=BASE.parent/'methods'
    for path in (extra/'raw').glob('*.json'):
        d=json.loads(path.read_text());name=d['case']
        key=f"bridge_{name}_{name}_{d['rep']:03}";obj=report[key]
        assert obj['support']==d['S'] and obj['seed']==d['seed']
        tie=np.random.default_rng(obj['seed']+107).random(obj['p'])
        obj['results'].append(dict(method=d['method'],trees=0,**measure(np.asarray(d['score']),np.array(d['S']),tie)))
    path=HERE/'corr_extra.json'
    if path.is_file():
        for row in json.loads(path.read_text()):
            key=row.pop('key')
            if key not in report:continue
            obj=report[key]
            assert row.pop('x_sha')==obj['x_sha']
            obj['results'].append(row)
    for name in ['pool_scores','extend_scores']:
        path=extra/(name+'.csv')
        if not path.is_file():continue
        out={}
        for d in csv.DictReader(open(path)):
            key='_'.join(d[k] for k in META[:4])+f"_{int(d['rep']):03}"
            if key not in report:continue
            obj=report[key]; assert obj['x_sha']==d['x_sha'] and obj['seed']==int(d['seed'])
            score,sup=out.setdefault(key,([],[]));assert int(d['feature'])==len(score)
            if int(d['truth']):sup.append(len(score))
            score.append(float(d['score']))
        for key,(score,sup) in out.items():
            obj=report[key];assert sorted(obj['support'])==sup and len(score)==obj['p']
            tie=np.random.default_rng(obj['seed']+107).random(obj['p'])
            obj['results'].append(dict(method='FSL-Net-NP',trees=0,**measure(np.asarray(score),np.array(sup),tie)))
    R=[]
    for key,obj in report.items():
        small={k:obj[k] for k in ID+['edited_k']}
        assert len(obj['results'])==len(set((t['method'],t['trees']) for t in obj['results']))
        for t in obj['results']:R.append(dict(**small,**t))
    D=pd.DataFrame(R);return D
def orig():
    a=pd.read_csv(BASE/'baseline/results/replicates.csv',keep_default_na=False,na_values=['']).query('rep<20').copy()
    new=[]
    for path in sorted((BASE/'patch').glob('*.json')):
        d=json.loads(path.read_text());o=json.loads((BASE/'baseline/raw'/path.name.replace('mmd_','main_')).read_text())
        for col in ['support','seed','altered','idx','source','kind','a','n','p','k','rep']:assert o[col]==d[col]
        assert 'MMD' not in o['scores']
        small={k:d[k] for k in ['idx','source','kind','a','n','p','k','rep','seed']}
        new.append(dict(**small,method='MMD',altered_k=int(np.count_nonzero(d['altered'])),n_edited=sum(d['altered']),**{k:v for k,v in d['scores']['MMD'].items() if not isinstance(v,list)}))
    a=pd.concat([a,pd.DataFrame(new)],ignore_index=True)
    assert not a.duplicated(['idx','rep','method']).any()
    save(a.sort_values(['idx','method','rep']),'original72_reps')
    a=a.rename(columns={'source':'panel','frac_f1':'frac','altered_k':'edited_k'})
    a['level']=a.apply(lambda r:f"{int(r.idx):02} / {r.a:g}",axis=1)
    a['suite']='original';a['adjusted']=(a.f1-a.k/a.p)/(1-a.k/a.p)
    a['trees']=np.where(a.method.isin(['RF-OOB','RF-MDI']),150,0)
    return a
rng=np.random.default_rng(40841)
@lru_cache(None)
def boot(n):
    return rng.integers(0,n,size=(10000,n))
@lru_cache(None)
def weights(n):
    m=boot(n);out=np.zeros((len(m),n))
    for j in range(n):out[np.arange(len(m)),m[:,j]]+=1.
    return out.T/n
def stats(v):
    v=np.array(v,float)
    if not np.isfinite(v).all():return [np.nan]*3
    y=v@weights(len(v))
    return [v.mean(),*np.quantile(y,[.025,.975])]
def merge(D):
    # Resample seed indices jointly in every setting, keeping the matrices fixed.
    C=D.groupby(CK,sort=True)
    G=C[F].mean().reset_index();G['reps']=C.size().values
    G['chance']=G.k/G.p; G['excess']=G.f1-G.chance
    for col in ['f1','auc']:
        arr=C[col].apply(list)
        for n,loc in G.groupby('reps').groups.items():
            loc=np.asarray(loc);index=boot(n)
            for ix in np.array_split(loc,max(1,len(loc)//64)):
                v=np.array(arr.iloc[ix].tolist(),float)
                ci=np.quantile(v@weights(n),[.025,.975],axis=1)
                G.loc[ix,col+'_lo']=ci[0];G.loc[ix,col+'_hi']=ci[1]
    return G
def compare(D):
    B=D[D.trees.isin([0,150])&(D.k<D.p)].copy()
    R=B[B.method=='RF-OOB'][ID+['f1','frac','auc']].rename(columns=lambda k:k+'_rf' if k not in ID else k)
    P=B[B.method!='RF-OOB'].merge(R,on=ID,validate='many_to_one')
    for col in ['f1','frac','auc']:P[col+'_diff']=P[col+'_rf']-P[col]
    FIELDS=['f1','frac','auc','f1_diff','frac_diff','auc_diff']
    def grouped(P,keys):
        if keys==META+['method']:
            h=P.groupby(keys)
            Z=h[FIELDS+['f1_rf','frac_rf']].mean().reset_index()
            Z['reps']=h.size().values;Z['cells']=1
            for col,pref in [('f1_diff',''),('frac_diff','frac_')]:
                arr=h[col].apply(list)
                for n,loc in Z.groupby('reps').groups.items():
                    for ix in np.array_split(np.asarray(loc),max(1,len(loc)//100)):
                        v=np.array(arr.iloc[ix].tolist())
                        ci=np.quantile(v@weights(n),[.025,.975],axis=1)
                        Z.loc[ix,pref+'lo']=ci[0];Z.loc[ix,pref+'hi']=ci[1]
            return Z
        rows=[]
        for z,b in P.groupby(keys):
            g=b.groupby('rep')[FIELDS].mean()
            r=dict(zip(keys,z),reps=len(g),cells=len(b)//len(g),**dict(g.mean()))
            r['f1_rf']=r['f1']+r['f1_diff'];r['frac_rf']=r['frac']+r['frac_diff']
            r['lo'],r['hi']=stats(g.f1_diff)[1:]
            r['frac_lo'],r['frac_hi']=stats(g.frac_diff)[1:]
            rows.append(r)
        return pd.DataFrame(rows)
    X=grouped(P,META+['method']);save(X,'paired_by_case')
    Y=P.query('suite in ["pools","extra","recheck","bridge","modal"]')
    save(grouped(Y,['suite','kind','level','method']),'paired_panels')
    Z=P.query('suite=="original" and kind!="null"')
    save(grouped(Z,['panel','kind','method']),'paired_original')
    # Paired tree-prefix comparisons, a shared fit up to the largest prefix.
    b=D.query('method=="RF-OOB" and trees>0')
    tab=[]
    for z,g in b.groupby(META):
        if g.trees.nunique()==1:continue
        v=g.pivot(index='rep',columns='trees',values=['split','all_split','f1','auc','domain_auc','frac'])
        for t in g.trees.unique():
            if t==150:continue
            row=dict(zip(META,z),trees=t,reps=len(v))
            for field in v.columns.levels[0]:
                x=stats(v[field,t]-v[field,150]);row.update({field+'_delta':x[0],field+'_lo':x[1],field+'_hi':x[2]})
            tab.append(row)
    save(pd.DataFrame(tab),'paired_trees')
def controls(D):
    key=['suite','panel','level','rep','method','seed','n','p','k']
    B=D[D.trees.isin([0,150])].copy()
    x=B[B.kind.isin(['shuffle','shuffle50','shuffle100','drop'])].merge(B[B.kind=='clean'][key+['f1','auc','frac']],on=key,suffixes=('','_null'),validate='many_to_one')
    for col in ['f1','auc','frac']:x[col+'_gain']=x[col]-x[col+'_null']
    def agg(keys):
        rows=[]
        for z,b in x.groupby(keys):
            g=b.groupby('rep')[['f1','f1_null','frac','frac_null','auc','auc_null','f1_gain','frac_gain','auc_gain']].mean()
            d=dict(zip(keys,z),cells=len(b)//len(g),reps=len(g),**dict(g.mean()))
            d['gain_lo'],d['gain_hi']=stats(g.f1_gain)[1:]
            rows.append(d)
        return pd.DataFrame(rows)
    save(agg(META+['method']),'matched_clean')
    save(agg(['suite','kind','level','method']),'matched_means')
def main():
    a=orig();d=grid()
    print(d[d.method.eq('MMD')].groupby(['suite','kind']).size().to_string(),flush=True)
    print('Old72 MMD',len(a.query('method=="MMD"')),flush=True)
    D=pd.concat([d,a],ignore_index=True)[ID+MD+F].sort_values(ID+MD).reset_index(drop=True)
    assert not D.duplicated(ID+MD).any()
    D['method']=D.method.replace({'MMD':'MMD-LOCO'})
    save(D,'replicates')
    G=merge(D);save(G,'all_settings')
    print(G.groupby('suite').agg(rows=('method','size'),methods=('method','nunique'),panels=('panel','nunique')).to_string(),flush=True)
    print('Total settings',len(G[META].drop_duplicates()),'trials',len(D[ID].drop_duplicates()),flush=True)
    compare(D);controls(D)
    if '--final' in sys.argv:
        assert len(a.query('method=="MMD"'))==1440
        assert G.query('suite=="bridge" and trees in [0,150]').shape[0]==160
        assert len(d.query('method=="MMD"'))==40+2100+120+260+1000+610+615+1575
        assert len(G[G.method=='MMD-LOCO'])==len(G[META].drop_duplicates())
        assert G.query('suite=="pools" and kind!="clean" and trees in [0,150]').shape[0]==420*15
        assert G.query('suite in ["uhd","stress"] and kind!="clean" and trees in [0,150]').shape[0]==34*12
        assert not G.query('k==p').f1.notna().any()
        assert not G.query('k<p').f1.isna().any()
        print('Verified aggregates and coverage.')
if __name__=='__main__':main()
