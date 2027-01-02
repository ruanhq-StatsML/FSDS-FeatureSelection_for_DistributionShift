from summarize import *
from design import make
import csv
def compute(root,preview=False):
    # Tree budget, p=100k, n=50 per group, 1 SD.
    rows=[]
    for b in range(20):
        path=BASE/'tree600'/f'trees_065_{b:03}_600.json'
        raw=BASE/'raw'/f'main_065_{b:03}_150.json'
        if preview and (not path.exists() or not raw.exists()):continue
        d,d2=[json.loads(f.read_text()) for f in [raw,path]]
        assert d['support']==d2['support'] and d['seed']==d2['seed'] and d2['trees']==600
        row={'rep':b,'seed':d['seed']}
        for a in [d,d2]:
            k=a['trees'];row['split_'+str(k)]=a['split']
            for v in ['hits','auc','top50','true_zero']:
                row[v+'_'+str(k)]=a['scores']['RF-OOB'][v]
        rows.append(row)
    t=pd.DataFrame(rows)
    t.to_csv(root/'trees.csv',index=False)
    print('600 minus 150',ci(t.hits_600-t.hits_150),'in',len(t),'seeds')
    print(t.mean())
    # Inspect the first 4 true hits in the first RAGTruth shuffle run.
    X,S,_,_=make(*grid()[48][:6],0)
    Y,_,_,_=make(*grid()[55][:6],0)
    words=[x['word'] for x in csv.DictReader(open(BASE/'data/ragtruth_vocab.csv'))]
    first=json.loads((BASE/'raw/main_055_000_150.json').read_text())['scores']['RF-OOB']['top_ids'][:4]
    assert all(j in S for j in first)
    rows=[]
    a=(X[250:]>0).astype(float);b=(Y[250:]>0).astype(float)
    for j in first:
        def phi(z):
            u=z-z.mean(0);u=u/np.sqrt((u*u).sum(0)).clip(min=1e-10)
            return u[:,j]@u
        old,new=phi(a),phi(b)
        old[S]=0
        h=np.argmax(abs(old))
        assert a[:,j].sum()==b[:,j].sum() and np.array_equal(a[:,h],b[:,h])
        rows.append(dict(term=words[j],anchor=words[h],term_count=int(a[:,j].sum()),anchor_count=int(a[:,h].sum()),
                clean_joint=int(a[:,j]@a[:,h]),shuffled_joint=int(b[:,j]@b[:,h]),clean_phi=old[h],shuffled_phi=new[h]))
    pd.DataFrame(rows).to_csv(root/'word_pairs.csv',index=False)
    # Arrival of a second set of replicates was decided after observing the first.
    data=pd.read_csv(root/'replicates.csv')
    wide=data[data.idx.isin([48,55])].pivot(index='rep',columns=['idx','method'],values='hits')
    v=pd.DataFrame(index=wide.index)
    for m in ['RF-OOB','RF-MDI','Welch','KS']:
        v[m+'_gain']=wide[55,m]-wide[48,m]
    v['RF-OOB_minus_RF-MDI']=v['RF-OOB_gain']-v['RF-MDI_gain']
    v.dropna().to_csv(root/'rag_paired_gains.csv')
    print('OOB vs MDI gains (all)',ci(v['RF-OOB_minus_RF-MDI'].dropna()))
if __name__=='__main__':
    preview='--preview' in sys.argv
    compute(BASE.parent/'quick' if preview else BASE/'results',preview)
