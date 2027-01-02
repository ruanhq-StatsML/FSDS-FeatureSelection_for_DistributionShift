from aggregate import *
def read(n):
    return pd.read_csv(HERE/(n+'.csv'),keep_default_na=False,na_values=[''],dtype={'level':str})
def context():
    G=read('all_settings');D=read('replicates')
    tab=G[G.trees.isin([150,0])].copy(); d=D[D.trees.isin([150,0])].copy()
    clusters=pd.read_csv(BASE/'sources'/'pools.csv').set_index('dataset').cluster
    tab['cluster']=tab.panel.map(clusters).fillna(tab.panel)
    settings=tab[META].drop_duplicates()
    subsets={
        'panels420':'suite=="pools" and kind!="clean"',
        'panels_sparse':'suite=="pools" and level=="sparse" and kind!="clean"',
        'panels_dense':'suite=="pools" and level=="dense" and kind!="clean"',
        'panel_recheck':'suite=="recheck"',
        'bridge8':'suite=="bridge"',
        'gaussian19':'(suite=="uhd" or suite=="stress") and panel=="Gaussian"',
        'gaussian_sparse':'(suite=="uhd" or suite=="stress") and panel=="Gaussian" and k==10',
        'gaussian_dense':'(suite=="uhd" or suite=="stress") and panel=="Gaussian" and k==4000',
        'Pick_RAG':'suite=="uhd" and panel!="Gaussian" and kind!="clean"',
        'archive64':'suite=="original" and kind!="null"',
        'weekly92':'suite=="week" and k<p',
        'weekly_small':'suite=="week" and k<p and p<=60',
        'extra24':'suite=="extra" and kind!="clean"',
        'sensitivity':'suite=="sensitivity"',
        'modal':'suite=="modal" and kind!="clean"'}
    rows=[];ci=[]
    for name,query in subsets.items():
        a=tab.query(query).copy();b=d.query(query).copy()
        if a.empty:continue
        count=len(a[META].drop_duplicates())
        sizes=a.groupby('method').size();shared=sizes[sizes==count].index
        a=a[a.method.isin(shared)].copy();b=b[b.method.isin(shared)].copy()
        if a.empty:continue
        a['win']=a.f1==a.groupby(META).f1.transform('max')
        a['credit']=a.win/a.groupby(META).win.transform('sum')
        a['rank']=a.groupby(META).f1.rank(ascending=False,method='average')
        a['regret']=a.groupby(META).f1.transform('max')-a.f1
        v=b.pivot_table(index='rep',columns='method',values='f1')
        for m,g in a.groupby('method'):
            q=dict(group=name,method=m,settings=count,competitors=len(shared),**dict(g[['f1','adjusted','excess','auc','frac','chance','credit','rank','regret']].mean()))
            q['cluster_macro']=g.groupby('cluster').f1.mean().mean()
            if 'RF-OOB' in v.columns:
                q['rf_diff'],q['lo'],q['hi']=stats(v['RF-OOB']-v[m])
            rows.append(q)
    save(pd.DataFrame(rows).sort_values(['group','f1'],ascending=[True,False]),'leaderboards')
    pools=tab.query('suite in ["recheck","pools"]')
    av=pools.groupby(['suite','kind','level','method'])[['f1','frac','auc','adjusted','excess','chance']].mean().reset_index()
    save(av.sort_values(['suite','kind','level','f1'],ascending=[True,True,False,False]),'panel_means')
    av2=pools.groupby(['suite','kind','level','cluster','method'])[['f1','frac','auc','adjusted','chance']].mean().reset_index()
    save(av2,'panel_cluster_means')
    out=[]
    for key,g in tab.groupby(META):
        r=dict(zip(META,key));r['methods']=len(g);r['chance']=g.chance.mean()
        typ='all_shifted' if r['p']==r['k'] else ('clean' if r['kind'] in ('clean','null') else 'rankable')
        r['target']=typ;r['reps']=int(g.reps.max())
        for m in ['RF-OOB','RF-MDI','MMD-LOCO','KS','Welch','BF','VarGap','CorrMax','HSIC1','HSICmed','W1','FSL-Net-NP']:
            t=g[g.method.eq(m)]
            if len(t):
                r[m]=t.f1.iloc[0]
                if m=='RF-OOB':r['domain_auc']=t.domain_auc.iloc[0];r['support_split']=t.split.iloc[0]
        if typ=='rankable':
            top=g.f1.max(); names=g.loc[np.isclose(g.f1,top,atol=1.e-9,rtol=0),'method']
            r['top_F1']=top;r['top_methods']=' | '.join(names);r['top_excess']=top-r['chance']
            r['top_adjusted']=(top-r['chance'])/(1-r['chance'])
        out.append(r)
    save(pd.DataFrame(out).sort_values(['suite','target','top_adjusted']),'case_comparison')
    # The 52 panels with both intervention densities, on the main 5 seeds.
    b=d.query('suite=="pools" and p>2 and kind!="clean"')
    pairs=b.pivot(index=['panel','kind','method','rep'],columns='level',values=['f1','adjusted','auc'])
    rows=[]
    for (kind,m),z in pairs.groupby(['kind','method']):
        e=dict(kind=kind,method=m,panels=len(z)//5)
        for col in ['f1','adjusted','auc']:
            y=z[col].groupby('rep').mean()
            e[col+'_dense']=y['dense'].mean();e[col+'_sparse']=y['sparse'].mean()
            e[col+'_diff'],e[col+'_lo'],e[col+'_hi']=stats(y['dense']-y['sparse'])
        rows.append(e)
    save(pd.DataFrame(rows),'dense_minus_sparse')
if __name__=='__main__':context()
