import csv,collections
from pathlib import Path
root=Path(__file__).resolve().parent/'night'/'summaries'
def read(name):
    with open(root/name,newline='') as fin:return list(csv.DictReader(fin))
metrics=read('large_means.csv')
base=[r for r in metrics if r['method'] in ['Welch','KS','BF','VarGap','W1']]
assert len(base)==25200 and len({(r['method'],r['cell']) for r in base})==25200 and all(r['reps']=='30' for r in base)
print('complete',len(base)*30)
ranges=collections.defaultdict(dict)
for r in read('complete30_by_snr.csv'):
    if r['settings']=='240':ranges[(r['kind'],r['SNR'])][r['method']]=float(r['f1'])
for k,v in ranges.items():
    top=max(v,key=v.get)
    print(*k,top,round(v[top],4), ' '.join(str(round(v[m],3)) for m in ['Welch','KS','BF','VarGap','W1']))
panel=collections.defaultdict(dict)
for r in read('paired_grid.csv'):
    panel[(r['mechanism'],r['SNR'])][r['method']]=float(r['f1'])
print('paired core p500 n100 k10')
for k,v in panel.items():
    print(*k,' '.join(f'{m}={v[m]:.3f}' for m in ('RF-OOB','RF-MDI','MMD-LOCO',max(v,key=v.get))))
