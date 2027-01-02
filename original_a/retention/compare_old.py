"""Optional cross-check against the separate end-to-end screening replay."""
import os,csv,json,sqlite3,zlib
from pathlib import Path
for nm in ('NUMEXPR_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[nm]='1'
import numpy as np
root=Path(__file__).resolve().parent
path=root.parent/'wide/night/hard/hard.sqlite'
s=indexed=0;cache={}
with (root.parent/'wide/large_grid.csv').open() as f:
    alias={(int(x['cell'])//126,int(x['n_shifted_features']),x['mechanism'],round(np.log10(float(x['SNR'])))+5):int(x['cell'])%126 for x in csv.DictReader(f)}
con=sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True,timeout=90)
for b,k,name,h,r,packed in con.execute('SELECT b,k,name,h,r,packed FROM runs WHERE mode="old"'):
    s+=1
    if b not in cache:
        file=root/f'blocks/b{b:02d}.npz'
        if not file.exists():continue
        with np.load(file) as d:cache[b]=d['hits'][:,:,list(d['methods']).index('W1'),:]
    rec=json.loads(zlib.decompress(packed))
    assert rec['seed']==2451+7919*r
    expected=cache[b][r,alias[b,k,name,h]]
    x=np.array([rec['full']['W1']['f1'],rec['W1_20']['RF-OOB']['kept'],rec['W1_50']['RF-OOB']['kept']])
    assert np.array_equal(x,expected/k),(b,k,name,h,r,x,expected)
    indexed+=1
con.close()
print('W1 top-k, 20% and 50% matching trials:',indexed,'of',s,'available end-to-end trials.')
