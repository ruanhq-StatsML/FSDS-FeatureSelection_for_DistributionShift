"""Export X only from reconstructed FSDS application frames.

Run python extension.py /path/to/frames. Expected folders are main/pXX/frame.csv
and ext/pXX/a/frame.csv (similarly b,c), plus ext/summary/manifest.csv.
Use replay/inputs/pXX/prepare.py from FSDS_10_RealData_Replay.zip (anchors 01-10),
FSDS48/anchors_11_16/inputs/pXX/prepare.py from FSDS_48_Replay_v009.zip,
and FSDS48/extension preparation scripts for the external series. Some source
archives require separate access. For 07a/c and 10c execute the corresponding
blocks of build.py individually. Verify each complete external frame hash
against the original manifest before taking the unlabelled pool.
"""
import sys,hashlib,csv
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ARCHIVE='FSDS_48_Replay_v009.zip'
EARLY='FSDS_10_RealData_Replay.zip'
ANCHORS='CDNOW CompleteJourney Cell2Cell EUDirectLapse CreditCard AdConversion RAGTruthQA BeijingAir Dominicks WeeklyRetail BikeSharing WineQuality BankMarketing OnlineShoppers Appliances GasTurbine'.split()
SHORT={'01a':'Grocery','04a':'Renewal','04c':'Caravan','07a':'XSum','07c':'HaluEval','08a':'ChicagoAir','09a':'Catsup','09b':'Yogurt','09c':'Tuna','10c':'AusRetail','11b':'LondonBike','11c':'SeattleBridge','12a':'Arabica','12b':'Cacao','13b':'Hillstrom','13c':'DutchCharity'}
# Avoid demographics, financial status, personal characteristics and all row identifiers.
OMIT=set('age_band_floor female_audience children household_size housing personal loan_unknown age_days income late3 late6 late12 underwriting MAANTHUI MGEMOMV MGEMLEEF MINKGEM MKOOPKLA area_income college_share large_hh_share age60_share'.split())
def dump(f,rows):
    with open(HERE/f,'w',newline='',encoding='utf-8') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(b):
    return hashlib.sha256(b).hexdigest()
def method(tag):
    j=tag[:2]
    if len(tag)==2:
        return ('replay/inputs/' if int(j)<11 else 'FSDS48/anchors_11_16/inputs/')+'p'+j+'/prepare.py'
    return 'FSDS48/extension/'+('build.py' if j in {'01','02','07','09','10','14'} else 'p'+j+('/' if j in {'08','11','15','16'} else '/'+tag[2]+'/')+'prepare.py')
def select(d,k):
    if len(k)==3 or int(k)>=11:
        return d.loc[d.W.isin([0,1])].copy(),'W=0 and W=1 only'
    if k in ('08','09','10','05'):
        c,cut={'08':('$day',20160301),'09':('$week',85),'10':('$week',40),'05':('$sec',129600)}[k]
        return d.loc[d[c]<cut].copy(),f'{c} < {cut}'
    g=d.loc[d.W==1,'group'].unique()
    seed=73100+int(k)
    test=np.random.default_rng(seed).permutation(g)[:int(np.ceil(.3*len(g)))]
    return d.loc[~d.group.isin(test)].copy(),f'exclude replay/run.py groupsplit held-out groups, seed {seed}, retain all eligible rows'
def build(root,prefix="extension",only=None):
    xout={};details=[];status=[]
    ref={r['tag']:r for r in csv.DictReader(open(root/'ext/summary/manifest.csv'))}
    names={f'{i:02}':name for i,name in enumerate(ANCHORS,1)}|{k:v['name'] for k,v in ref.items()}
    for k,name in names.items():
        ext=len(k)==3
        f=(root/'ext'/('p'+k[:2])/k[2] if ext else root/'main'/('p'+k))/'frame.csv'
        archive=ARCHIVE if ext or int(k)>=11 else EARLY
        if k=='07':archive+=' + RAGTruth_Replay.zip'
        row=dict(tag=k,name=name,archive=archive,prepare=method(k),source_reference=ref[k]['source'] if ext else 'see archived preparation script',dataset='',status='no verified input frame in available sources')
        status.append(row)
        if not f.exists() or (only is not None and k not in only):continue
        digest=sha(f.read_bytes())
        if ext:assert digest==ref[k]['sha256'],k
        d=pd.read_csv(f)
        if ext:assert d.groupby('W').size().tolist()==[int(ref[k][j]) for j in ('ref','dev','test')]
        n_total=len(d)
        d,rule=select(d,k)
        if ext:
            key='Ext'+k+'_'+SHORT.get(k,'X')
        else:key='Anchor'+k+'_'+name
        omit=[s for s in d if s in ('W','Y','group') or s.startswith('$') or s in OMIT]
        z=d.drop(columns=omit)
        assert not any(c.lower() in ('id','label','target','outcome','group','y') or c.endswith('_id') for c in z)
        z=z.astype(float)
        sd=z.std(ddof=0)
        const=list(sd[sd<=1e-10].index)
        x=z.drop(columns=const)
        x=(x-x.mean())/x.std(ddof=0).clip(lower=1e-10)
        vals=x.to_numpy(dtype='float32')
        assert vals.shape[0]>=12 and vals.shape[1]>=2 and np.isfinite(vals).all()
        assert np.allclose(vals.std(axis=0,dtype=float),1,atol=1e-5)
        xout[key]=vals
        row.update(dataset=key,status='verified, X only')
        details.append(dict(dataset=key,cluster='FSDS48' if ext else 'Anchor',pool_n=len(vals),p=vals.shape[1],unique_rows=len(np.unique(vals,axis=0)),source=archive,tag=k,name=name,prepare=method(k),
              original_n=n_total,subset=rule,n_reference=int((d.W==0).sum()),n_dev=int((d.W==1).sum()),features='|'.join(x.columns),excluded='|'.join(omit+const),
              sha256_frame=digest,manifest_hash_match='yes' if ext else 'not applicable',sha256_float32=sha(vals.tobytes())))
    assert len(ref)==48
    dump(prefix+'.csv',details)
    dump(prefix+'_availability.csv',status)
    np.savez_compressed(HERE/(prefix+'.npz'),**xout)
    print(len(xout),'datasets,',sum(k.startswith('Ext') for k in xout),'external.')
if __name__=='__main__':build(Path(sys.argv[1]),only={'01','02','04','06','07','08','09','10','11','12','13','14','15','16',*SHORT})
