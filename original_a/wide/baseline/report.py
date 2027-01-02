"""Create the English research note from the recorded simulation rows."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from summarize import *
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import json
preview='--preview' in sys.argv
R=BASE.parent/'quick' if preview else BASE/'results'
P=BASE.parent/'draft' if preview else BASE/'paper'
P.mkdir(exist_ok=True)
g=pd.read_csv(R/'FSDS_Covariate_Grid.csv').set_index(['case','method'])
z=pd.read_csv(R/'paired_null.csv').set_index(['case','method','start','stop'])
rep=pd.read_csv(R/'replicates.csv')
def rec(i,m='RF-OOB'):return g.loc[i,m]
def f(i,field='hits',m='RF-OOB',d=2):
    if (i,m) not in g.index:return '---'
    return f'{rec(i,m)[field]:.{d}f}'
def get(i,m='RF-OOB',a=0,b=100):return z.loc[i,m,a,b]
def beforeafter(m):
    x=rep[rep.method==m].pivot(index='rep',columns='idx',values='hits')
    return (x[55]-x[48]).dropna()
teal='#006B69';ochre='#B64E25';ink='#162C42';grey='#667989';slate='#607FB3'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'pdf.fonttype':42})
def style(ax):
    for sp in ax.spines.values():sp.set_visible(False)
    ax.set_axisbelow(True);ax.grid(axis='y',color='#DBE3E6',lw=.7);ax.tick_params(length=0,pad=5)
    ax.set_ylim(-.25,10.6);ax.set_yticks(range(0,11,2))
fig,axs=plt.subplots(1,2,figsize=(7.4,2.62))
for ax,ids,title,xlab,ticks,series in [
    (axs[0],[3,32,68],'A    More observations per domain','Rows per domain',['100','250','500'],[('RF-OOB',teal,'RF-OOB'),('Welch',ochre,'Welch'),('KS',slate,'KS')]),
    (axs[1],[59,3,61],'B    More candidate features','Features',['1,000','10,000','50,000'],[('RF-OOB',teal,'RF-OOB'),('Welch',ochre,'Welch'),('KS',slate,'KS')])]:
    style(ax);ax.set_title(title,loc='left',fontsize=10,fontweight='bold',pad=9)
    a=np.arange(3)
    for name,color,lab in series:
        rr=[rec(i,name) for i in ids]
        y=np.array([r.hits for r in rr]);lo=[r.hits_lo for r in rr];hi=[r.hits_hi for r in rr]
        ax.plot(a,y,'o-' if name=='RF-OOB' else ('s--' if name=='Welch' else '^:'),color=color,
            markersize=5.2 if name=='RF-OOB' else 4.6,linewidth=2 if name=='RF-OOB' else 1.5,label=lab,zorder=3 if name=='RF-OOB' else 2)
        if name=='RF-OOB':ax.vlines(a,lo,hi,color=color,lw=1.2,alpha=.9)
    ax.set_xlim(-.18,2.18);ax.set_xticks(a,ticks)
axs[0].set_ylabel('True hits in the top 10',fontsize=9)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,-.01))
fig.subplots_adjust(left=.08,right=.965,wspace=.30,top=.845,bottom=.245)
fig.savefig(P/'sample_dimension.pdf');plt.close(fig)
d=beforeafter('RF-OOB');di=beforeafter('RF-MDI');x=get(55)
dif=(d-di).dropna();comp=ci(dif);fresh=ci(dif.loc[dif.index>=20])
bare=rep[(rep.idx==55)&(rep.method=='RF-OOB')]
fig,ax=plt.subplots(figsize=(7.4,1.65))
counts=d.value_counts();xx=np.arange(min(-2,int(d.min())),max(8,int(d.max()))+1)
yy=counts.reindex(xx,fill_value=0).values;style(ax)
ax.grid(False);ax.set_ylim(-.05,max(yy)*1.28)
ax.bar(xx,yy,color=[teal if a>0 else (grey if a==0 else ochre) for a in xx],width=.72)
for a,b in zip(xx,yy):
    if b:ax.text(a,b+max(yy)*.04,str(b),ha='center',va='bottom',fontsize=8.5,fontweight='bold')
ax.axhline(0,color=grey,lw=.7)
ax.set_xticks(xx);ax.set_yticks([]);ax.set_xlabel('Change in hits per matched pair (shuffled minus clean)',labelpad=6)
fig.subplots_adjust(bottom=.28,top=.98,left=.005,right=.995)
fig.savefig(P/'paired.pdf');plt.close(fig)
def ci_str(i):
    r=rec(i)
    return f'{r.hits:.2f} [{r.hits_lo:.2f}, {r.hits_hi:.2f}]'
def summary(i,lab):
    return ' & '.join([lab,f(i,'auc',d=3),r'\textbf{'+f(i)+'}',f(i,m='MMD'),f(i,m='Welch'),f(i,m='KS'),f(i,m='BF')])+r' \\'
def dense(i,lab):
    r=rec(i)
    return ' & '.join([lab,f'{int(r.n_per_domain)}',f'{int(r.p):,}',f'{r.split*100:.1f}',f'{r.auc:.3f}',ci_str(i),f(i,m='Welch')])+r' \\'
def semi(i,lab):
    return ' & '.join([lab,f(i,'auc',d=3),ci_str(i),*[f(i,m=m) for m in ['RF-MDI','MMD','Welch','KS','BF']]])+r' \\'
def rnd_tab(a):
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(str(round(float(a),8))).quantize(Decimal('.01'),rounding=ROUND_HALF_UP))
def paired(m,lab,a=0,b=100):
    r=get(55,m,a,b)
    return ' & '.join([lab,f'{int(r.reps)}',rnd_tab(r.null),rnd_tab(r['shift']),f'{r.net_hits:+.2f} [{r.lo:.2f}, {r.hi:.2f}]',f'{r.null_auc:.3f}',f'{r.shift_auc:.3f}'])+r' \\'
def table(fn,items):return '\n'.join(fn(*item) for item in items)
def output():
    tree=pd.read_csv(R/'trees.csv')
    tr=ci(tree.hits_600-tree.hits_150)
    rnd=rnd_tab
    values={
      'TUSE':f'{100*tree.split_600.mean():.1f}','THIT':rnd(tree.hits_600.mean()),'DELTA':rnd(tr[0]),'TLOW':rnd(tr[1]),'THIGH':rnd(tr[2]),'H150':rnd(tree.hits_150.mean()),
      'CORE':table(summary,[(31,r'Gaussian, mean $+/-0.30$'),(32,r'Gaussian, mean $+/-0.60$'),(34,r'Gaussian, scale $\times 1.75$'),(37,r'Gaussian, correlation reversal'),(44,r'Pick-a-Pic, mean $+/-0.60$'),(50,r'RAGTruth, 90\% dropout'),(54,r'RAGTruth, scale $\times 1.75$'),(55,'RAGTruth, shuffle')]).replace('+/-',r'\pm '),
      'DENSE':table(dense,[(59,r'Mean $\pm0.60$'),(3,r'Mean $\pm0.60$'),(61,r'Mean $\pm0.60$'),(64,r'Mean $\pm0.60$'),(65,r'Mean $\pm1.00$'),(66,r'Mean $\pm0.15$'),(67,r'Mean $\pm0.30$'),(68,r'Mean $\pm0.60$'),(35,r'Local, 10\%'),(36,r'Local, 25\%'),(37,'Five pairs')]),
      'PAIRS':table(paired,[('RF-OOB','RF-OOB, initial',0,20),('RF-OOB','RF-OOB, added',20,100),('RF-OOB',r'\textbf{RF-OOB, all}'),('RF-MDI','RF-MDI'),('Welch','Welch'),('KS','KS'),('MMD','LOCO-MMD',0,20)]),
      'PICK':table(semi,[(42,r'Mean $\pm0.15$'),(43,r'Mean $\pm0.30$'),(44,r'Mean $\pm0.60$'),(45,r'Scale $\times 1.25$'),(46,r'Scale $\times 1.75$'),(47,r'Shuffle')]),
      'TEXT':table(semi,[(49,r'Drop 50\%'),(50,r'Drop 90\%'),(51,r'Insert 5\%'),(52,r'Insert 15\%'),(53,r'Insert 30\%'),(54,r'Scale $\times 1.75$'),(55,r'Shuffle'),(57,r'Rare, drop 90\%')]),
      'GAIN':f'{x.net_hits:.2f}','GLO':f'{x.lo:.2f}','GHI':f'{x.hi:.2f}','SH':f'{x["shift"]:.2f}','NULL':f'{x.null:.2f}',
      'W':int(x.wins),'T':int(x.ties),'L':int(x.losses),'TOTAL':int(x.reps),
      'MDID':f'{comp[0]:.2f} [{comp[1]:.2f}, {comp[2]:.2f}]','FRESH':f'{fresh[0]:.2f} [{fresh[1]:.2f}, {fresh[2]:.2f}]',
      'PICKD':f'{get(47,"RF-OOB",0,20).net_hits:+.2f}','RANK':f'{get(55,"KS").null_auc:.3f}',
      'SPARSE':f'{rec(57).altered_k:.2f}', 'SPZERO':f'{rec(57).true_zero*100:.1f}', 'MMDN':int(sum(1 for i,m in g.index if m=='MMD')),
      'BLOCK':f(39),'DIRECT':f(40),'PROXY':f(40,'proxy_at_k'),'BOTH':f'{rec(40).hits+rec(40).proxy_at_k:.2f}',
      'BAUC':f(40,'auc',d=3),'NC':f(37),'MAVG':f(32,'auc',d=3),'FIFTY':f(67,'top50'),
      'SPLIT':f'{rec(65).split*100:.1f}','ONE':f(62,'f1',d=3),'MANY':f(63,'f1',d=3),'TEN':f(3,'f1',d=3),
      'R1':f(21),'R2':f(50),'R3':f(70),'S1':f(3),'S2':f(32),'S3':f(68),'SPH':f(57),
      'C10':f(67),'C250':f(31),'EFFECT':f(34),'D20':f'{bare.top20.mean():.2f}','D50':f'{bare.top50.mean():.2f}',
      'ALLZERO':int((rep[(rep.method=='MMD')&(rep.idx==34)].zeros==1).sum())}
    tex=(BASE/'note.template').read_text()
    for key,v in values.items():tex=tex.replace('@'+key+'@',str(v))
    import re
    assert not re.findall(r'@[A-Z0-9]+@',tex)
    (P/'FSDS_Covariate_Attribution.tex').write_text(tex)
if __name__=='__main__':output()
