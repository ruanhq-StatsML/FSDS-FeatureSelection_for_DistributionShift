"""Check preset interaction scores against additional DGPs, with each setting separate."""
from interaction import *
import hard_run as hr
import csv
def off_family(dest):
    con=sqlite3.connect((W/'night/hard/hard.sqlite').as_uri()+'?mode=ro',uri=True,timeout=90)
    rows=[]
    for name in L.TYPES+hr.CASES:
        mode='old' if name in L.TYPES else 'core'
        existing=dict(con.execute('select r,packed from runs where b=0 and k=10 and name=? and h=4 and mode=?',(name,mode)))
        assert set(existing)==set(range(30))
        for r in range(30):
            o=hr.unpack(existing[r])
            X,S,seed,energy=hr.materialize((0,10,name,4),r)
            assert digest(X,S)==o['hash'] and seed==o['seed']
            tie=np.random.default_rng(seed+107).random(500)
            vals=moments(X)
            v={m:np.isin(np.lexsort((tie,-a))[:10],S).sum()/10 for m,a in vals.items()}
            for m in ['RF-OOB','W1','HSIC1','HSICmed']:v[m]=o['full'][m]['f1']
            for pct in [20,50]:v['W1_'+str(pct)+'_150']=o['W1_'+str(pct)]['RF-OOB']['f1']
            rows.append(dict(name=name,p=500,n_per_domain=100,k=10,SNR=.1,rep=r,seed=seed,sha=o['hash'],realized_energy=energy,**v))
        print(name,'matched all 30',time.strftime('%FT%TZ',time.gmtime()),flush=True)
        with open(dest+'.tmp','w') as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
        os.replace(dest+'.tmp',dest)
if __name__=='__main__':off_family(sys.argv[1])
