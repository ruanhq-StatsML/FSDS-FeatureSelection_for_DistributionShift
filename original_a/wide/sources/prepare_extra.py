"""Build additional JoE development matrices from the user's archived CSVs."""
import hashlib,csv
import pandas as pd, numpy as np
from pathlib import Path
import sys
raw=Path(sys.argv[1]);here=Path(__file__).resolve().parent
sources=[
 ('DiabetesReadmission_source','source_DiabetesReadmission.csv','36b714166f44861f91f3e2d3e926c6d287e9203450798ff7382a6e0cb97e55a6',['readmitted']),
 ('DiabetesReadmission_target','target_DiabetesReadmission.csv','4d3ff21226bb7821eda9d61e317fa39816c5f60e7a56c84f3b2eac0d5b75771b',['readmitted']),
 ('BiasFinder_BERT','test_biasfinder_bert_embedding.csv','6014d68c0d72d425a1dd4a3183fa893c2b5bb6ce2033ff8519495f220f7aa692',['Unnamed: 0','sentiment'])]
panels={};rows=[]
for name,f,digest,drop in sources:
    fp=raw/f
    assert hashlib.sha256(fp.read_bytes()).hexdigest()==digest
    d=pd.read_csv(fp).drop(columns=drop)
    X=d.to_numpy(dtype='d')
    assert np.isfinite(X).all() and X.std(0).min()>1e-8
    Z=np.ascontiguousarray((X-X.mean(0))/X.std(0),dtype='f')
    panels[name]=Z
    rows.append(dict(dataset=name,pool_n=len(Z),p=Z.shape[1],source=f,sha256_source=digest,excluded='|'.join(drop),sha256_float32=hashlib.sha256(Z.tobytes()).hexdigest()))
    print(name,Z.shape)
np.savez_compressed(here/'extra.npz',**panels)
with (here/'extra.csv').open('w',newline='') as fd:
    w=csv.DictWriter(fd,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
