"""Check raw generated inputs and compare first seed against original forest implementation."""
from interaction import *
def load(db,t,c):
    row=db.execute('select data from '+t+' where name=? and p=? and n=? and k=? and r=?',c).fetchone()
    return json.loads(zlib.decompress(row[0]))
def validate():
    db=sqlite3.connect((HERE/'dependency.sqlite').as_uri()+'?mode=ro',uri=True)
    assert db.execute('pragma integrity_check').fetchall()==[('ok',)]
    for c in CELLS:
        for r in range(30):
            t=(*c,r)
            x,s,perm,seed=draw(t)
            record=load(db,'runs',t);test=load(db,'diagnostic',t)
            assert digest(x,s)==record['sha']==test['sha'] and record['seed']==test['seed']==seed
            if c[0]=='MixedOrder':
                z=draw(('MixedOrder',12,200,7,r))[0]
                assert np.array_equal(z,x[:,np.argsort(perm)[:12]])
            if r:continue
            tie=np.random.default_rng(seed+107).random(x.shape[1])[perm]
            for nt,inf,sc in L.forest(x,s,seed,tg.BUDGET):
                pred=np.lexsort((tie,-sc['RF-OOB']))[:len(s)].tolist()
                assert pred==record['rows']['full_'+str(nt)]['top']
            for m,fn in [('runs',evaluate),('diagnostic',supplemental)]:
                saved=load(db,m,t)
                cur=json.loads(zlib.decompress(fn(t)[1]))
                assert cur['rows'].keys()==saved['rows'].keys()
                for method,v in cur['rows'].items():
                    assert saved['rows'][method]['top']==v['top'],(t,method)
            print(c,'all 30 inputs, both panels and original forest seed 0 passed',flush=True)
if __name__=='__main__':validate()
