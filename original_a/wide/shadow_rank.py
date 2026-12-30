from rankings import *
A=read('replicates')
a=A.query('suite=="pools" and kind!="clean" and trees in [0,150]')
B=read('shadow_check')
K=['panel','kind','level','rep','method','seed','f1','frac','auc','adjusted']
D=pd.concat([a[K],B[K]])
assert len(D)==420*5*18
assert D.groupby(['panel','kind','level','rep']).size().eq(18).all()
cluster=pd.read_csv(BASE/'sources'/'pools.csv').set_index('dataset').cluster
D['cluster']=D.panel.map(cluster)
def ranks(D):
    out=[]
    for mode in ['all','mean','scale','nonlinear','shuffle']:
        s=D if mode=='all' else D[D.kind.eq(mode)]
        for level in ['all','sparse','dense']:
            x=s if level=='all' else s[s.level.eq(level)]
            z=x.groupby(['rep','method']).f1.mean().unstack('method')
            for m,g in x.groupby('method'):
                r=dict(kind=mode,level=level,method=m,cells=len(g)//5,**g[['f1','frac','auc','adjusted']].mean().to_dict())
                r['cluster_equal']=g.groupby('cluster').f1.mean().mean()
                r['rf_minus'],r['lo'],r['hi']=stats(z['RF-OOB']-z[m])
                out.append(r)
    return pd.DataFrame(out).sort_values(['kind','level','f1'],ascending=[True,True,False])
T=ranks(D)
save(T,'verified18')
print(T.query('kind=="all" and level=="all"').round(4).to_string(index=False))
