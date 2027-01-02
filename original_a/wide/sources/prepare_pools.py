"""Build the v13 development pools. Run python prepare_pools.py FSDS_Argparse_v13.zip."""
from pathlib import Path
import io, hashlib, csv, json, zipfile, sys
import numpy as np
HASH='6a196c214fe1b0d4d16c7f6a53a52b9bc9403117a1750532d50fe328b00b62e8'
def make(source,root):
    assert hashlib.sha256(source.read_bytes()).hexdigest()==HASH
    pools={};rows=[];metadata={}
    with zipfile.ZipFile(source) as z:
        for n in sorted(z.namelist()):
            if not (('/data/' in n or '/single_cell/inputs/' in n) and n.endswith('.npz') and not n.endswith('_vimp.npz')):continue
            name=Path(n).stem
            m=json.loads(z.read(n[:-4]+'.json'))
            with np.load(io.BytesIO(z.read(n)),allow_pickle=False) as d:
                xd,xs=d['xd'],d['xs']
                X=np.vstack((xd,xs)).astype('d')
                assert X.shape[1]==len(m['names']) and np.isfinite(X).all() and X.std(0).min()>1e-8
                c,s=X.mean(0),X.std(0)
                A=np.ascontiguousarray((X-c)/s,dtype='f')
                assert name not in pools
                pools[name]=A
                rows.append(dict(dataset=name,block=m['block'],cluster=m['cluster'],selector=len(xd),validation=len(xs),pool_n=len(A),p=A.shape[1],unique_rows=len(np.unique(A,axis=0)),archive_holdout_excluded=len(d['xh']),context=m['context'],member=n,sha256_float32=hashlib.sha256(A.tobytes()).hexdigest()))
                metadata[name]=dict(names=m['names'],mean=c.tolist(),sd=s.tolist())
    assert len(pools)==53
    root.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(root/'pools.npz',**pools)
    with (root/'pools.csv').open('w',newline='') as fd:
        w=csv.DictWriter(fd,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    (root/'features.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=1))
    print(len(pools),'panels',sum(len(v) for v in pools.values()),'rows across panels')
if __name__=='__main__':make(Path(sys.argv[1]),Path(__file__).resolve().parent)
