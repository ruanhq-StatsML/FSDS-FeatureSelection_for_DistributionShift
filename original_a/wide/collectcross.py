from cross import *
import pandas as pd
MODES=['base','shadow','boruta','datafix','fsl','holdout','loco','fixed','index']
EXPECTED=dict(zip(MODES,[14,3,1,1,1,4,1,6,6]))
OUT=BASE/'results'
def collect(final=False):
    K=['source','panel','density','n','p','k','edited','rep','seed','sha']
    rows=[];l=[];coll=[]
    for src,key in inventory():
        a=array(src,key)
        for lev in ['sparse','dense']:
            if a.shape[1]==2 and lev=='dense':continue
            subset=[];miss=[]
            X,S,seed,Y,ed=make((src,key),lev)
            sha=hashlib.sha256(X.tobytes()).hexdigest()
            for mode in MODES:
                path=outfile((src,key),lev,0,mode)
                if not path.exists():
                    miss.append(mode);continue
                obj=json.loads(path.read_text())
                assert obj['sha']==sha and obj['support']==S.tolist() and obj['seed']==seed and obj['edited']==ed and obj['mode']==mode
                r={k:obj[k] for k in K}
                arm=mode if mode in ['fixed','index'] else 'X'
                assert len(obj['results'])==EXPECTED[mode]
                for m in obj['results']:
                    rec=dict(r,arm=arm,**m)
                    if rec['method']=='MMD':rec['method']='MMD-LOCO'
                    subset.append(rec)
            status=dict(source=src,panel=key,density=lev,pool_size=a.shape[0],n=len(X)//2,p=X.shape[1],k=len(S),edited=ed,sha=sha,missing='|'.join(miss),outputs=len(subset))
            l.append(status);rows+=subset
            if not miss:
                assert len(subset)==37 and len(set(z['method'] for z in subset))==31
                z={('index_' if d['arm']=='index' else '')+d['method']:d['f1'] for d in subset}
                U={d['method']:d['f1'] for d in subset if d['arm']=='X'};peak=max(U.values())
                leaders=' | '.join(sorted(m for m,x in U.items() if x==peak))
                coll.append(dict(**status,top_X=leaders,best_X=peak,chance=len(S)/X.shape[1],**z))
    I=pd.DataFrame(l);I.to_csv(OUT/'coverage.csv',index=False)
    print(len(I),'cases from',len(inventory()),'matrices. Complete',len(coll),'outputs',len(rows),flush=True)
    print(I.groupby('source').outputs.agg(['sum','count','min','max']).to_string(),flush=True)
    if final:
        assert len(coll)==len(I)
    if not rows:return
    D=pd.DataFrame(rows)
    D['chance']=D.k/D.p
    D['task']=np.where(D.panel.eq('RAGTruth'),'insert15','nonlinear_location')
    D=D.drop(columns='trees')
    D.to_csv(OUT/'all_methods_long.csv',index=False,float_format='%.10g')
    pd.DataFrame(coll).to_csv(OUT/'all_methods_matrix.csv',index=False,float_format='%.10g')
    if not final:return
    assert not D.duplicated(['source','panel','density','arm','method']).any()
    assert D.groupby(['arm','method']).size().eq(len(I)).all()
    assert D[['auc','frac','f1','adjusted']].notna().all().all()
    idx=['source','panel','density']
    D['rank']=D.groupby(idx+['arm']).f1.rank(method='average',ascending=False)
    D['win']=D.f1.eq(D.groupby(idx+['arm']).f1.transform('max'))
    D['credit']=D.win/D.groupby(idx+['arm']).win.transform('sum')
    M=[]
    for name,sub in [('empirical',D[D.source.ne('synthetic')]),('synthetic',D[D.source.eq('synthetic')]),('all',D),('pools',D[D.source.eq('pools')]),('wide',D[D.p.ge(500)])]:
        for den,g in [('both',sub),('sparse',sub[sub.density.eq('sparse')]),('dense',sub[sub.density.eq('dense')])]:
            for (arm,method),r in g.groupby(['arm','method']):
                M.append(dict(group=name,density=den,arm=arm,method=method,panels=r.panel.nunique(),cases=len(r),**r[['chance','f1','frac','adjusted','auc','precision10','rank','credit','zeros']].mean().to_dict()))
    T=pd.DataFrame(M).sort_values(['group','density','arm','f1'],ascending=[True,True,True,False]);T.to_csv(OUT/'census_leaders.csv',index=False,float_format='%.10g')
    print(T.query('group=="empirical" and density=="both"')[['arm','method','cases','f1','frac','auc','adjusted']].round(4).to_string(index=False))
    print('Verified all 25 unsupervised, six fixed-mechanism, six index-response results, seeds, support, matrix hashes per cell.')
if __name__=='__main__':collect('--final' in sys.argv)
