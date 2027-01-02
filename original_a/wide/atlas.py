from pathlib import Path
import csv,collections,statistics
from math import isfinite
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B=Path(__file__).resolve().parent;O=B/'paper';R=B/'results'
def read(key):
    with (R/(key+'.csv')).open() as f:return list(csv.DictReader(f))
def fmt(x):return f'{float(x):.3f}'
def row(s):return ' & '.join(s)+r' \\'
def table(headers,body):
    return r'\begin{center}\small\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l'+'r'*(len(headers)-1)+r'@{}}\toprule '+row(headers)+r'\midrule'+'\n'+'\n'.join(map(row,body))+r'\bottomrule\end{tabular*}\end{center}'+'\n'
def chart():
    d=read('all_settings')
    fig,ax=plt.subplots(1,3,figsize=(7.34,2.52),sharey=True)
    for a,(name,kind) in zip(ax,[('Mean shift','mean'),('Scale change','scale'),('Pair reversal','corr')]):
        b=[r for r in d if r['suite']=='uhd' and r['panel']=='Gaussian' and r['method']=='RF-OOB' and r['kind']==kind and r['k']=='10']
        b.sort(key=lambda r:int(r['trees']))
        for field,col,mark,label in [('split','#4778a3','o','Shifted columns used in splits'),('all_split','#9da7a6','^','All columns used in splits'),('f1','#007869','s','RF-OOB F1')]:
            v=np.array([float(r[field]) for r in b])
            a.plot(range(4),v,marker=mark,color=col,lw=1.9,ms=4,label=label)
        a.grid(axis='y',lw=.5,color='#dde5e6');a.set_axisbelow(True)
        a.set_ylim(-.04,1.045);a.set_xticks(range(4),['50','150','300','600']);a.set_yticks([0,.25,.5,.75,1],['0','.25','.50','.75','1'])
        a.tick_params(length=0,labelsize=8,pad=5);a.set_title(name,fontsize=10,fontweight=600,color='#163449')
        for sp in a.spines.values():sp.set_visible(False)
    fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=3,fontsize=8,frameon=False)
    fig.subplots_adjust(left=.052,right=.99,wspace=.22,top=.83,bottom=.235)
    fig.savefig(O/'coverage.pdf',bbox_inches='tight',pad_inches=.045);plt.close(fig)
    a=read('verified18')
    cols=['RF-OOB','RF-MDI','RF-Shadow','RF-Boruta','RF-PIMP','HSIC1','HSICmed','MMD-LOCO','W1','KS','FSL-Net-NP']
    labs=['OOB','MDI','Shadow','Boruta','PIMP','HSIC-1','HSIC-m','MMD','W1','KS','FSL']
    rows=[(k,j) for k in ('mean','scale','nonlinear','shuffle') for j in ['sparse','dense']]
    data=np.array([[float(next(r['f1'] for r in a if r['method']==m and r['kind']==k and r['level']==l)) for m in cols] for k,l in rows])
    fig,ax=plt.subplots(figsize=(7.45,2.85))
    import matplotlib.colors as mc
    cmap=mc.LinearSegmentedColormap.from_list('cmap',['#f1f4f3','#c8e4df','#63afa6','#005b56'])
    ax.imshow(data,vmin=0,vmax=1,cmap=cmap,aspect='auto')
    for i,v in enumerate(data):
        for j,z in enumerate(v):ax.text(j,i,f'{z:.2f}',ha='center',va='center',fontsize=7.7,color='white' if z>.715 else '#123442',weight=700 if z==v.max() else 400)
    ax.set_xticks(range(len(cols)),labs);ax.xaxis.tick_top();ax.set_yticks(range(8),[k.title()+' / '+l for k,l in rows])
    for y in [1.5,3.5,5.5]:ax.axhline(y,color='white',lw=2.4)
    ax.tick_params(length=0,pad=4,labelsize=8)
    for sp in ax.spines.values():sp.set_visible(False)
    fig.savefig(O/'panels.pdf',bbox_inches='tight',pad_inches=.035);plt.close(fig)
def main():
    chart()
    pre=(B/'baseline/note.template').read_text().split(r'\begin{document}')[0].replace(r'\quad 4}',r'\quad 6}').replace('Simulation study','Attribution atlas')
    pre+=r'''\setlength{\topsep}{2pt}
\newcommand{\smallblock}[1]{\par\begingroup\small #1\par\endgroup}
\begin{document}
'''
    v={}
    a=read('leaderboards')
    V=read('verified18')
    c=read('census_leaders')
    full=[r for r in c if r['group']=='empirical' and r['density']=='both' and r['arm']=='X']
    macro=[x for x in V if x['kind']=='all' and x['level']=='all']
    main=[]
    for group,label in [('bridge8','Small Gaussian'),('panels420','Frozen panels'),('weekly92','Recovered designs'),('gaussian19','Gaussian, 10,000 columns'),('archive64','Earlier high-dimensional grid')]:
        U=[x for x in a if x['group']==group];w=U[0]
        if group=='panels420':U=macro;w=macro[0]
        main.append([label,str(len(U)),w['method'],fmt(w['f1'])]+[fmt(next(x['f1'] for x in U if x['method']==m)) for m in ['RF-OOB','RF-MDI','MMD-LOCO']])
    v['main']=table(['Repeated comparison','Methods','Leader','Best','OOB','MDI','MMD'],main)
    v['ctop']=full[0]['method'];v['cf']=fmt(full[0]['f1']);v['runner']=full[1]['method'];v['runnerf']=fmt(full[1]['f1'])
    v['ptop']=macro[0]['method'];v['pf']=fmt(macro[0]['f1'])
    v['toplist']=', '.join(x['method']+' '+fmt(x['f1']) for x in macro[:5])
    v['pdelta']=fmt(next(x['rf_minus'] for x in macro if x['method']=='RF-Shadow'))
    vv=next(x for x in macro if x['method']=='RF-Shadow');v['pinterval']='['+fmt(vv['lo'])+', '+fmt(vv['hi'])+']'
    v['cluster']=max(macro,key=lambda x:float(x['cluster_equal']))['method']
    v['clusterf']=fmt(max(float(x['cluster_equal']) for x in macro))
    G=read('all_settings')
    def base(h):
        return [x for x in G if x['trees'] in ('0','150') and h(x)]
    def select(d,m):return next(z for z in d if z['method']==m)
    def f(d,m,key='f1'):return fmt(select(d,m)[key])
    def tops(d):
        best=max(float(x['f1']) for x in d)
        tie=[x['method'] for x in d if abs(float(x['f1'])-best)<1e-9]
        return (' / '.join(tie) if len(tie)<=2 else str(len(tie))+' tied',fmt(best))
    rows=[]
    for kind,name in [('mean','Mean'),('scale','Scale'),('corr','Pair reversal'),('nonlinear','Nonlinear'),('local','Local'),('shape','Bimodal'),('tails','Heavy tails'),('energy','Fixed energy')]:
        for k in ([1000,4000] if kind=='energy' else [10,4000]):
            d=base(lambda x:x['suite'] in ('uhd','stress') and x['panel']=='Gaussian' and x['kind']==kind and int(x['k'])==k)
            rows.append([name,f'{k:,}',*tops(d),f(d,'RF-OOB'),f(d,'RF-MDI'),f(d,'MMD-LOCO'),f(d,'W1')])
    v['uhd']=table(['Input change','$k$','Leader','Best','OOB','MDI','MMD','W1'],rows)
    rows=[]
    for kind,name in [('mean','Mean'),('scale','Scale'),('corr','Pair reversal')]:
        for k in (10,4000):
            q=[r for r in G if r['suite']=='uhd' and r['panel']=='Gaussian' and r['kind']==kind and int(r['k'])==k and r['method']=='RF-OOB']
            def at(t,s):return fmt(next(z[s] for z in q if int(z['trees'])==t))
            rows.append([name,f'{k:,}',at(150,'split'),at(600,'split'),at(150,'f1'),at(600,'f1'),at(150,'domain_auc')])
    v['tree']=table(['Change','$k$','Split 150','Split 600','F1 150','F1 600','Domain 150'],rows)
    z=read('matched_means');rr=[]
    for m in ['HSIC1','RF-OOB','RF-MDI','MMD-LOCO','FSL-Net-NP','Welch']:
        vals=[next(x for x in z if x['suite']=='pools' and x['kind']=='shuffle' and x['level']==lvl and x['method']==m) for lvl in ('sparse','dense')]
        rr.append([m]+[fmt(x[k]) for x in vals for k in ('f1_null','f1','f1_gain')])
    v['shuffle']=table(['Method','Clean S','Shuffle S','Gain S','Clean D','Shuffle D','Gain D'],rr)
    rr=[]
    for lab,key,m,l in [('Active mean','B1','native','0.25'),('Nuisance mean','B2','native','0.25'),('Diffuse + 20 controls','B3','plus20','0.25'),('Scale + 20 controls','B6','plus20','1.25'),('Weak warp','Registry','cs_warp','0.35'),('Strong warp','Registry','cs_warp','1'),('Combined','Registry','cs_combined','1'),('Balanced pairs','PairCorr','balanced','0.6'),('Mixed orders','MixedOrder','step-sine-tail','0.8'),('One site','Sites','pooled_corr','first'),('Pooled sites','Sites','pooled_corr','six'),('Variance switch','Switch','variance1.6','500')]:
        d=base(lambda x:x['suite']=='week' and x['panel']==key and x['kind']==m and x['level']==l)
        rr.append([lab,d[0]['k']+'/'+d[0]['p'],*tops(d),f(d,'RF-OOB'),f(d,'RF-MDI'),f(d,'MMD-LOCO')])
    v['week']=table(['Design','$k/p$','Leader','Best','OOB','MDI','MMD'],rr)
    rr=[]
    for x in full:
        m=x['method']
        sub=[next(r for r in c if r['group']=='empirical' and r['density']==lev and r['arm']=='X' and r['method']==m) for lev in ('sparse','dense')]
        rr.append([m,fmt(x['f1']),*[fmt(r['f1']) for r in sub],fmt(x['auc']),fmt(x['frac']),fmt(x['adjusted'])])
    v['all']=table(['Input-only method','F1','Sparse','Dense','AUROC','Ties','Adjusted'],rr)
    v['random']=fmt(full[0]['chance'])
    rr=[]
    for t in [x for x in c if x['group']=='empirical' and x['density']=='both' and x['arm']=='fixed']:
        b=next(x for x in c if x['group']=='empirical' and x['density']=='both' and x['arm']=='index' and x['method']==t['method'])
        rr.append([t['method'],fmt(t['f1']),fmt(t['auc']),fmt(b['f1']),fmt(b['auc']),fmt(float(b['f1'])-float(t['f1']))])
    v['ytable']=table(['Method','Shared F1','Shared AUC','Index F1','Index AUC','F1 change'],rr)
    z=pre+(B/'atlas.template').read_text()
    for k,val in v.items():z=z.replace('@'+k+'@',val)
    assert '@main@' not in z
    (O/'FSDS_Covariate_Atlas.tex').write_text(z)
if __name__=='__main__':main()
