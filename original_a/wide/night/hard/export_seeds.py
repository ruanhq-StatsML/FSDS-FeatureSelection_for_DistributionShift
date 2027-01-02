"""Compact audit file for every completed seed (including partial designs)."""
from report import H,O
import sqlite3,json,zlib,gzip,csv,os,time
def export():
    t=O/f'ratio_seeds.{os.getpid()}.tmp'
    count=0
    db=sqlite3.connect('file:'+str(H/'ratio.sqlite')+'?mode=ro',uri=True,timeout=90)
    with gzip.open(t,'wt',newline='') as f:
        w=csv.writer(f)
        w.writerow(['p','n_per_domain','p_over_n','mechanism','reference_SNR','scheme','rep','seed','sha256_X_S','start_utc','cpu_seconds','wall_seconds','observed_energy','method','screen','width','retention','hits','f1','frac','auc','split','fit_cpu','W1_selection_cpu'])
        for p,n,m,h,a,r,v in db.execute('SELECT * FROM data'):
            obj=json.loads(zlib.decompress(v))
            info=[p,n,p/n,m,10.**(h-5),a,r,obj['seed'],obj['hash'],time.strftime('%FT%TZ',time.gmtime(obj['begin'])),obj['cpu'],obj['wall'],obj['energy']]
            for b in ('full','W1_20','W1_50','random_20','random_50'):
                for method,u in obj.get(b,{}).items():
                    w.writerow(info+[method,b,u.get('d',p),u.get('kept',1),u['hits'],u['f1'],u['frac'],u['auc'],u.get('split',''),u.get('fit_cpu',''),obj['screen_cpu'] if b.startswith('W1_') else 0])
            count+=1
    db.close();t.replace(O/'ratio_seeds.csv.gz')
    print('ratio seeds exported',count)
if __name__=='__main__':export()
