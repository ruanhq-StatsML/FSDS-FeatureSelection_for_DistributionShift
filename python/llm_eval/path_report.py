"""Offline path analysis, comparison curves and global fixed-panel variance."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def analyze(root):
    root=Path(root);p=pd.read_csv(root/'trajectory.csv');s=pd.read_csv(root/'summary.csv');d=pd.read_csv(root/'risk_diagnostics.csv');g=pd.read_csv(root/'global_by_dataset.csv')
    # Use equal pool weights; compare methods on the same target pools and budget grid.
    curves=p.groupby(['method','step'])[['mse','design_var','coverage','ci_width','tolerance_hit','local_gap','residual_capture']].mean().reset_index()
    curves['cumulative_mse']=curves.groupby('method').mse.transform(lambda x:x.expanding().mean())
    curves['cumulative_design_variance']=curves.groupby('method').design_var.transform(lambda x:x.expanding().mean())
    parts=[]
    for prefix in ('','Cal-'):
        z=curves[curves.method.str.startswith('Cal-') == bool(prefix)]
        if z.empty:continue
        u=z[z.method.eq(prefix+'Uniform-PAI')].set_index('step');o=z[z.method.eq(prefix+'Myopic-oracle')].set_index('step')
        parts.append(z.merge(u[['design_var','cumulative_design_variance']].add_prefix('uniform_'),left_on='step',right_index=True).merge(o[['cumulative_design_variance']].add_prefix('oracle_'),left_on='step',right_index=True))
    v=pd.concat(parts,ignore_index=True)
    v['variance_ratio_to_uniform']=v.uniform_design_var/v.design_var.replace(0,np.nan)
    den=v.uniform_cumulative_design_variance-v.oracle_cumulative_design_variance
    v['oracle_gain_capture']=(v.uniform_cumulative_design_variance-v.cumulative_design_variance)/den.where(den>1e-12)
    v['path_regret']=v.cumulative_design_variance-v.oracle_cumulative_design_variance
    v.to_csv(root/'budget_curves.csv',index=False)
    # Rolling global evaluation: earlier waves are finalized at B; during the
    # current wave, its estimate enters after k>=1. The target grows by wave.
    glob=[]
    for (data,method),z in p.groupby(['dataset','method']):
        old_n=old_v=0.;spent=0
        for wave,b in z.sort_values('step').groupby('wave',sort=True):
            n=float(b.N.iloc[0]);N=old_n+n;B=int(b.step.max())
            for row in b.itertuples():glob.append(dict(dataset=data,method=method,wave=wave,total_audits=spent+row.step,stage_audits=row.step,population_size=N,global_design_variance=(old_v+n*n*row.design_var)/N**2))
            old_v+=n*n*float(b.loc[b.step==B,'design_var'].iloc[0]);old_n=N;spent+=B
    pd.DataFrame(glob).to_csv(root/'rolling_global_curve.csv',index=False)
    g.groupby(['budget_per_wave','method'])[['global_mse','global_design_variance','global_covered']].mean().reset_index().to_csv(root/'global_summary.csv',index=False)
    for a,b in [('QCut',m) for m in curves.method.unique() if m.startswith('QCut+')]+[('Cal-QCut',m) for m in curves.method.unique() if m.startswith('Cal-QCut+')]+[('Risk','Risk+OOD')]:
        ca,cb=a+'_risk_MSE',b+'_risk_MSE'
        if ca in d and cb in d:d[b+'_conditional_gain']=d[ca]-d[cb]
    d.to_csv(root/'conditional_gain.csv',index=False)
    anchor=['Uniform-PPI','QCut','QCut+OOD','Myopic-oracle','Cal-Uniform-PPI','Cal-QCut','Cal-QCut+OOD','Cal-Myopic-oracle']
    if 'QCut+RF' in curves.method.unique():
        anchor=['Uniform-PPI','QCut','QCut+RF','QCut+MMD','QCut+MMD-LOCO','QCut+PO','QCut+FSDS','Myopic-oracle']
    styles={'Uniform-PPI':'#757575','QCut':'#1f77b4','QCut+OOD':'#e76f51','Myopic-oracle':'#333333','Cal-Uniform-PPI':'#999999','Cal-QCut':'#2a9d8f','Cal-QCut+OOD':'#8f4799','Cal-Myopic-oracle':'#49739d'}
    fig,axes=plt.subplots(1,2,figsize=(12,4.2),layout='constrained')
    for m in anchor:
        z=curves[curves.method==m]
        if len(z)==0:continue
        axes[0].plot(z.step,z.design_var,label=m,color=styles.get(m),linestyle='--' if 'oracle' in m.lower() else '-')
        axes[1].plot(z.step,z.cumulative_design_variance,label=m,color=styles.get(m),linestyle='--' if 'oracle' in m.lower() else '-')
    for ax,title in zip(axes,['Variance at budget k','Integrated variance through k']):
        ax.set_yscale('log');ax.set_xlabel('Human audits in current pool');ax.set_ylabel('Design variance');ax.set_title(title);ax.grid(alpha=.2)
    axes[1].legend(fontsize=8,frameon=False);fig.savefig(root/'evaluation_path.png',dpi=170);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+');a=p.parse_args()
    for root in a.paths:analyze(root)
