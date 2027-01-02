from pathlib import Path
import pandas as pd
from scipy.stats import binomtest
df=pd.read_csv(Path(__file__).parent/'results'/'center_check.csv.gz')
assert len(df)==9000 and not df.duplicated(['setting','rep','method']).any()
rows=[]
for case,g in df.groupby('setting',sort=False):
    assert g.rep.nunique()==500
    metrics=['alert'] if case in ('collision','d00') else ['exact']
    if case=='proxy':metrics.append('group')
    for metric in metrics:
        a=g.assign(ok=g.reject*(1 if metric=='alert' else g[metric])).pivot(index='rep',columns='method',values='ok')
        assert not a.isna().any().any()
        diff=a.log-a.center
        ci=binomtest(int(a.log.sum()),len(a)).proportion_ci(method='wilson')
        rows.append([case,metric,len(a),int(a.raw.sum()),int(a.center.sum()),int(a.log.sum()),ci.low,ci.high,(diff>0).sum(),(diff<0).sum(),diff.mean(),1.96*diff.sem()])
summary=pd.DataFrame(rows,columns='setting metric n raw center log log_lo log_hi added lost paired_delta delta_hw'.split())
print(summary.round(5).to_string(index=False))
summary.to_csv(Path(__file__).parent/'results'/'center_summary.csv',index=False,float_format='%.8f')
