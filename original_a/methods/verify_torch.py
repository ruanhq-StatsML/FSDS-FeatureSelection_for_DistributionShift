"""Direct score comparison with the distributed FSL-Net CPU forward pass."""
from pathlib import Path
import os,sys,csv,hashlib,subprocess,tempfile,collections
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[key]='1'
ROOT=Path(__file__).resolve().parent

def prepare(path):
    from fsl_extend import data,generate_more,np
    from fsl_port import predict
    out={}
    def add(group,label,X,v,k):
        tag=str(len(out)//5)
        for key,obj in zip(('group','label','X','score','k'),(group,label,X,v,k)):out[tag+'_'+key]=obj
    a,b,s=[np.load(ROOT/'demo'/f'covid_0.1_E1_{suffix}.npy',allow_pickle=False) for suffix in ['ref','que','C_positions']]
    assert len(a)==len(b)
    add('demo','covid',np.vstack([a,b]).astype('f'),predict(a,b),len(s))
    for fp in sorted((ROOT/'raw').glob('FSL-Net-NP_*.json')):
        import json
        rec=json.loads(fp.read_text())
        t=('bridge',rec['case'],*rec['case'].split('_'))
        X,S,seed=data(t,rec['rep'])
        assert seed==rec['seed'] and np.array_equal(S,rec['S'])
        add('bridge',fp.stem,X,rec['score'],len(S))
    for filename in ('pool_scores.csv','extend_scores.csv'):
        obs=collections.defaultdict(list)
        with (ROOT/filename).open() as f:
            for row in csv.DictReader(f):
                if int(row['rep'])!=0:continue
                t=tuple(row[k] for k in ('suite','panel','kind','level'))
                suite,panel,kind,level=t
                if suite=='pools' and (kind!='shuffle' or level!='sparse'):continue
                if suite=='week' and t not in [('week','B1','native','0.25'),('week','B3','plus20','2'),('week','AR03','cs_linear','0.35'),('week','digits40','cs_nonlinear','1.5')]:continue
                if suite=='modal' and (kind!='shuffle100' or level!='1'):continue
                if suite=='extra' and (kind!='nonlinear' or level!='dense'):continue
                obs[t].append(row)
        for t,rows in obs.items():
            draw=generate_more if t[0] in ('modal','sensitivity') else data
            X,S,seed,*_=draw(t,0)
            X=np.ascontiguousarray(X,dtype='f')
            assert hashlib.sha256(X.tobytes()).hexdigest()==rows[0]['x_sha']
            add(t[0],'_'.join(t),X,[float(r['score']) for r in rows],len(S))
    np.savez(path,**out)

def verify(path):
    import numpy as np,torch
    import fsl_port
    import fsl
    sys.modules['fslnet']=fsl
    from fslnet.fslnet import FSLNet
    from unittest.mock import patch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.manual_seed(2451)
    print('PyTorch',torch.__version__,flush=True)
    # Give the original class verified state arrays. No Python pickle is executed.
    state={key:torch.from_numpy(v.copy()) for key,v in fsl_port.read_weights().items()}
    with patch.object(torch,'load',return_value=state):
        model=FSLNet.from_pretrained(str(fsl_port.CHECKPOINT),device='cpu')
    groups=collections.defaultdict(list)
    with (ROOT/'torch_parity.csv').open('w',newline='') as out,np.load(path,allow_pickle=False) as captured,torch.inference_mode():
        w=csv.writer(out)
        w.writerow(['suite','case','n','p','k','max_abs','mean_abs','same_top_k','same_threshold_mask','same_ranking'])
        for i in range(len(captured.files)//5):
            group,label,X,score,k=[captured[str(i)+'_'+suffix] for suffix in ('group','label','X','score','k')]
            group=str(group); k=int(k)
            n=len(X)//2
            a,b=torch.from_numpy(X[:n]),torch.from_numpy(X[n:])
            target=model(a,b)[0].cpu().numpy().ravel()
            assert target.shape==score.shape and np.isfinite(target).all()
            d=np.abs(target-score)
            order,order2=np.argsort(-target),np.argsort(-score)
            match=set(order[:k])==set(order2[:k])
            mask=np.array_equal(target>.5,score>.5);full=np.array_equal(order,order2)
            res=(len(d),d.max(),d.sum(),int(match),int(mask),int(full))
            for g in ('all',group):groups[g].append(res)
            w.writerow([group,str(label),n,len(d),k,d.max(),d.mean(),int(match),int(mask),int(full)])
            if i%20==0:print('Case',i,'max deviation',d.max(),flush=True)
    for g,v in groups.items():
        n,a,m,k,b,r=map(np.array,zip(*v))
        print(g,'cases',len(n),'features',n.sum(),'max_abs',a.max(),'mean_abs',m.sum()/n.sum(),
              'equal_top_k',k.sum(),'equal_threshold',b.sum(),'equal_order',r.sum(),flush=True)

if __name__=='__main__':
    if len(sys.argv)>1:prepare(sys.argv[1])
    else:
        with tempfile.TemporaryDirectory(dir=ROOT) as work:
            path=str(Path(work)/'paired.npz')
            subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),path],check=True)
            verify(path)
