"""Verify saved runs and produce compact tables and a single figure. No simulation."""
import argparse, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import binomtest

def read(d,name):
    src=d/(name+'.csv')
    return pd.read_csv(src if src.exists() else str(src)+'.gz')

def report(d):
    t,p,c=[read(d,name) for name in ['trial','path','cells']]
    assert len(t)==5500 and t.groupby('setting').rep.nunique().eq(500).all()
    assert len(p)==32000 and p.groupby(['setting','mode','order','step']).rep.nunique().eq(200).all()
    assert len(c)==1600 and c.groupby(['setting','a','b']).rep.nunique().eq(200).all()
    assert np.allclose(p.loss0-p.loss,p.zero) and p['clip'].eq(0).all()
    assert np.allclose(p.query('mode=="fixed" and step==19').pivot(index=['setting','rep'],columns='order',values='gain').diff(axis=1).iloc[:,1],0)
    assert (p.query('mode=="moving" and exact==1').response.isin([3,17])).all()
    assert c.groupby(['setting','rep'])[['n0','n1']].sum().eq(2400).all().all()
    rows=[]
    for setting,g in t.groupby('setting',sort=False):
        assert g.rep.tolist()==list(range(500))
        signal=setting in ['d03','d05','d08','d20','d40','mixed','proxy']
        for method in ['raw','three']:
            assert np.array_equal(g[method+'_held_z'].abs()>=1.95996398454,g[method+'_reject'])
            assert np.array_equal(g[method+'_id']=='3-11-17',g[method+'_exact'])
        def get(method,metric):
            h=g[method+'_reject']
            if metric=='alert':return h
            if metric=='top1':return g[method+'_exact']
            return h*g[method+'_'+metric]
        for metric in ['alert']+(['top1','exact'] if signal else [])+(['proxy'] if setting=='proxy' else []):
            raw,three=[get(method,metric) for method in ('raw','three')]
            gap=three-raw
            r=[setting,metric,len(g)]
            for v in [raw,three]:
                r.extend([v.sum(),*binomtest(v.sum(),len(v)).proportion_ci(method='wilson')])
            rows.append(r+[(gap>0).sum(),(gap<0).sum(),gap.mean(),1.96*gap.sem(),(g.min_confirmation==0).sum(),(g.three_held_min==0).sum()])
    z=pd.DataFrame(rows,columns='setting metric n raw raw_lo raw_hi three three_lo three_hi added lost delta delta_hw any_empty winner_empty'.split())
    z.to_csv(d/'summary.csv',index=False,float_format='%.7f')
    by=p.groupby(['setting','mode','order','step','response'])
    out=by[['gain','zero','loss','loss0','energy','exact']].mean().join((1.96*by.gain.sem()).rename('gain_hw')).reset_index()
    out.to_csv(d/'paths_mean.csv',index=False,float_format='%.9f')
    cells=c.groupby(['setting','a','b'])[['n0','pos0','n1','pos1']].sum()
    cells['old']=cells.pos0/cells.n0
    cells['new']=cells.pos1/cells.n1
    cells['change']=cells.new-cells.old
    cells.to_csv(d/'rates.csv',float_format='%.7f')
    print(z[['setting','metric','raw','three','three_lo','three_hi','added','lost','any_empty','winner_empty']].round(4).to_string(index=False))
    print(cells.round(5))
    return z,out,cells

def draw(d,z,out,cells):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from matplotlib.colors import ListedColormap
    blue,green,red,gray='#142f49','#006e68','#b84720','#516575'
    mpl.rcParams.update({'pdf.fonttype':42,'font.size':10,'text.color':blue,'axes.labelcolor':gray,
        'xtick.color':gray,'ytick.color':gray,'axes.spines.top':False,'axes.spines.right':False,
        'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True})
    fig=plt.figure(figsize=(11.6,7.6))
    gs=fig.add_gridspec(2,2,left=.077,right=.976,top=.82,bottom=.113,wspace=.24,hspace=.62,height_ratios=[1,1.04])
    fig.text(.024,.95,'A three-way change hidden from every pair',fontsize=19,fontweight='bold')
    fig.text(.025,.905,'20 binary features    /    1,140 candidate triples    /    4,800 discovery rows + 4,800 independent confirmation rows per run',fontsize=10.5,color=gray)
    ax=fig.add_subplot(gs[0,0])
    def title(ax,t):ax.set_title(t,loc='left',fontweight='bold',fontsize=11.5,pad=10)
    title(ax,'A    Change in P(X17 = +1) by context')
    q=cells.loc['d40'].reset_index()
    ax.imshow(q.change.to_numpy().reshape(2,2),cmap=ListedColormap([red,green]),aspect='auto')
    for i,r in q.iterrows():
        x,y=i%2,i//2
        ax.text(x,y-.08,f'{r.change*100:+.1f} pp',ha='center',va='center',color='white',fontsize=15,fontweight='bold')
        ax.text(x,y+.19,f'{r.old:.1%}  →  {r.new:.1%}',ha='center',va='center',color='white',fontsize=10)
    ax.set_xticks([0,1],['X11 = −1','X11 = +1'])
    ax.set_yticks([0,1],['X3 = −1','X3 = +1'])
    ax.axvline(.5,color='white',lw=2);ax.axhline(.5,color='white',lw=2)
    ax=fig.add_subplot(gs[0,1])
    title(ax,'B    Exact triple selected and confirmed')
    v=z[(z.metric=='exact')&z.setting.str.startswith('d')].reset_index()
    y=v.three/500
    xx=np.arange(5)
    ax.grid(axis='y',color='#e2e8eb')
    ax.bar(xx,y,width=.59,color=[gray,gray,green,green,green])
    ax.errorbar(xx,y,yerr=[np.maximum(y-v.three_lo,0),np.maximum(v.three_hi-y,0)],fmt='none',ecolor=blue,capsize=4,lw=1.4)
    for i,n in enumerate(y):ax.text(i,n+.075,f'{n:.1%}',ha='center',fontweight='bold',fontsize=10)
    ax.set_xticks(xx,['3','5','8','20','40']);ax.set_xlabel('Absolute cell change (percentage points)')
    ax.set_yticks([0,.25,.5,.75,1]);ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.set_ylim(0,1.2)
    for col,(mode,head) in enumerate([('moving','C    Response rotates through the order'),('fixed','D    X17 stays fixed as the response')]):
        ax=fig.add_subplot(gs[1,col])
        title(ax,head)
        ax.grid(axis='y',color='#e2e8eb')
        for order,label,color,marker,ls in [('forward','X1 to X20',green,'o','-'),('reverse','X20 to X1',red,'s','--')]:
            r=out[(out.setting=='d40')&(out['mode']==mode)&(out.order==order)]
            ax.plot(r.step,r.gain,lw=1.95,color=color,marker=marker,ls=ls,label=label,ms=4)
        ax.set_yticks([0,.04,.08,.12,.16]);ax.set_ylim(-.015,.197)
        ax.set_ylabel('Held-out PO loss reduction')
        if col==0:
            ax.set_xticks([1,3,5,7,9,11,13,15,17,18,20]);ax.set_xlabel('Step in the sequence')
            ax.text(16.55,.17,'X17',ha='right',color=green,fontweight='bold')
            ax.text(18.45,.17,'X3',ha='left',color=red,fontweight='bold')
        else:
            ax.set_xticks([0,2,4,6,8,10,11,13,15,17,19]);ax.set_xlabel('Number of available predictors')
        ax.legend(loc='upper left',frameon=False,fontsize=9)
    fig.text(.026,.02,'A, C and D use the 40 pp experiment (200 runs). B uses 500 runs per setting with 95% Wilson intervals. PO loss is compared with an additive fit.',fontsize=9.25,color=gray)
    fig.savefig(d/'three_way_20.png',dpi=160)
    fig.savefig(d/'three_way_20.pdf',metadata={'CreationDate':None,'ModDate':None})
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--plot',action='store_true')
    args=parser.parse_args()
    x=report(args.directory)
    if args.plot:draw(args.directory,*x)

