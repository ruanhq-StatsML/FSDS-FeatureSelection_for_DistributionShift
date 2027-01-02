"""Usage: python additional_text_prepare.py CSV_DIR [DIRECTORY_CONTAINING_V13_ZIP]

Outputs describe covariate resampling only. FMoW categories overlap v13
pair sources. Each CSV is a standalone source in FSDS_Additional_Benchmarks,
which has no fixed holdout. No mapping to v13 pair rows was archived.
"""
from pathlib import Path
from io import BytesIO
import csv,hashlib,json,sys,zipfile
import numpy as np
import pandas as pd

root=Path(sys.argv[1])
base=Path(sys.argv[2]) if len(sys.argv)>2 else root
out=Path(__file__).resolve().parent
meta=[];arrays={}
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def add(name,cluster,x,src,subset,excluded,fn=None):
    names=fn if fn else '|'.join(map(str,x.columns))
    a=np.asarray(x,dtype='d',order='C')
    assert np.isfinite(a).all() and a.std(0).min()>1e-9
    y=np.ascontiguousarray((a-a.mean(0))/a.std(0),dtype='<f4')
    assert abs(y.mean(0,dtype='d')).max()<1e-5
    assert np.max(abs(y.std(0,dtype='d')-1))<1e-5
    arrays[name]=y
    meta.append(dict(dataset=name,cluster=cluster,pool_n=len(y),p=y.shape[1],
        unique_rows=len(np.unique(y,axis=0)),source=src.name,sha256_source=digest(src),
        subset=subset,features=names,excluded=excluded,
        sha256_float32=hashlib.sha256(y.tobytes()).hexdigest()))
    print(name,y.shape,flush=True)
# Same descriptor definitions and retained columns as FSDS_outcome_18.zip
# prepare.py / columns.py (SHA256 f4e70d191e2b9f16d474bf7fbc99ebbb87b5324c7e1f7aec83235c2789929d57).
# Preserve the empirical distribution, with no 160-row subsample or Y-dependent deduplication.
def descriptors(series):
    t=series.fillna('').astype(str)
    w=t.str.lower().str.findall(r"\w+")
    return pd.DataFrame(dict(chars=t.str.len(),words=w.str.len(),
       unique_ratio=w.map(lambda a:len(set(a))/max(len(a),1)),
       word_length=w.map(lambda a:sum(map(len,a))/max(len(a),1)),
       uppercase=t.str.count('[A-Z]'),punctuation=t.str.count(r'[^\w\s]'),
       digits=t.str.count('[0-9]'),negation=t.str.lower().str.count(r"\b(no|never|not)\b|n't")))
for key in ['GEN','HYP','RQ','BiasFinder_train','BiasFinder_test','Twitter_sarcasm']:
    if key in ['GEN','HYP','RQ']:
        src=root/(key+'-sarc-notsarc.csv')
        s=pd.read_csv(src,encoding='latin1',usecols=['text']).text
        cluster='Sarcasm'
    elif key.startswith('BiasFinder'):
        src=root/(key.split('_')[-1]+'_bias2.csv')
        s=pd.read_csv(src,sep='\t',header=None,quoting=3,usecols=[1])[1]
        cluster='BiasFinder'
    else:
        src=root/'train.En copy.csv'
        s=pd.read_csv(src,usecols=['tweet']).tweet
        cluster='Twitter'
    x=descriptors(s)
    if key=='HYP':x=x.drop(columns='uppercase')
    add(key,cluster,x,src,'standalone JoE batch, all rows','everything except text, no labels or identifiers')
src=root/'FSDS_Additional_Benchmarks.zip'
assert digest(src)=='3eca7fb9de6fc0697b53cae6038f6868c31bd21d14be3920425968dbc42e1130'
with zipfile.ZipFile(src) as z:
    for key,file in [('Airport','airport'),('Debris','debris_or_rubble_processed'),
                     ('Port','port'),('Shipyard','shipyard_processed'),('Space','output_space_facility')]:
        member='coexist_delivery/upstream/FSDS-original/real_data/FMoW/df_'+file+'.csv'
        with z.open(member) as f:
            x=pd.read_csv(f).drop(columns=['Unnamed: 0'],errors='ignore')
        assert list(x.columns)==list(map(str,range(768)))
        add('FMoWFull_'+key,'FMoW',x,src,member+' standalone source without assigned holdout, possible overlap with compressed v13','index, category; no native Y','embedding coordinates 0-767')
src_v13=base/'FSDS_Argparse_v13.zip'
assert digest(src_v13)=='6a196c214fe1b0d4d16c7f6a53a52b9bc9403117a1750532d50fe328b00b62e8'
def keys(a):
    return np.ascontiguousarray(a,dtype='<f8').view(('V',8*a.shape[1])).reshape(-1)
with zipfile.ZipFile(src_v13) as z:
    for key in ['adult','bank32nh','cpu','elevators','house16H','kin','pol']:
        src=root/('df_'+key+'.csv')
        x=pd.read_csv(src).drop(columns='Y')
        member='FSDS_Argparse_v13/data/'+key
        m=json.loads(z.read(member+'.json'))
        names=m['names']
        assert set(x.columns)-set(names)=={m['context']}
        with np.load(BytesIO(z.read(member+'.npz')),allow_pickle=False) as d:
            dev=keys(np.vstack([d['xd'],d['xs']]))
        k=keys(x[names].values)
        unique,index,count=np.unique(k,return_index=True,return_counts=True)
        keep=index[(count==1)&np.isin(unique,dev)]
        assert len(keep)>=2000 and len(keep)<=len(dev)
        add('TabFull_'+key, m['cluster'],x.iloc[np.sort(keep)],src,
            '1-to-1 float64 X match to v13 xd or xs, restored '+m['context'],
            'Y, nonunique matches, unmatched and holdout rows')
np.savez_compressed(out/'additional_text.npz',**arrays)
with (out/'additional_text_manifest.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=meta[0].keys());w.writeheader();w.writerows(meta)
