"""Live accounting. Every counter comes from persisted records and counts a seed at most once."""
from large import *
from datetime import datetime, timezone, timedelta
import sqlite3,zlib,collections,gzip
from slower import LANES
from contextlib import closing
Z=BASE/'night'
def readrows(f):
    with open(f) as h:return list(csv.DictReader(h))
def emitcsv(path,rows):
    path=Path(path);tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    tmp.replace(path)
def names(l):return [(m+('-index' if l=='index' else '')) for m in METHODS[l]]
def aggregates(root=ROOT,write=True):
    out=Z/'summaries';out.mkdir(exist_ok=True)
    cells=readrows(BASE/'large_grid.csv')
    lane=list(METHODS);allm=sum([names(l) for l in lane],[])
    n=len(cells);assert n==5040 and len(set(allm))==37
    sums=np.zeros((n,len(allm),len(FIELDS)));cnt=np.zeros_like(sums,dtype=np.int32)
    mask=np.zeros((n,30),dtype=np.uint16)
    times=collections.defaultdict(list)
    def add(l,b,r,ix,arr,seconds):
        ids=L*b+np.array(ix,dtype=np.int64);bit=1<<lane.index(l)
        assert (mask[ids,r]&bit==0).all() and len(ids)==len(set(ids))
        assert np.isfinite(arr[:,:,:7]).all() and arr.shape==(len(ids),len(METHODS[l]),len(FIELDS))
        mask[ids,r]|=bit
        s=allm.index(names(l)[0]);col=slice(s,s+len(names(l)))
        ok=np.isfinite(arr);sums[ids,col]+=np.where(ok,arr,0.);cnt[ids,col]+=ok
        times[l].append((len(ids),float(seconds)))
    for l in ['marginal','forest','other']:
        for path0 in sorted((root/l).glob('*.npz')):
            b,r,i=map(int,path0.stem.split('_'))
            with np.load(path0,allow_pickle=False) as a:
                add(l,b,r,a['indices'],a['values'],float(a['seconds']))
    if (root/'slow.sqlite').exists():
        with closing(sqlite3.connect('file:'+str(root/'slow.sqlite')+'?mode=ro',uri=True,timeout=40)) as con:
            for b,r,j,l,t,y in con.execute('select b,r,j,mode,seconds,metrics from runs'):
                add(l,b,r,[j],np.frombuffer(zlib.decompress(y),'<f8').reshape(1,len(METHODS[l]),-1),t)
    completed=mask==(1<<len(lane))-1
    live=mask!=0
    assert (cnt[:,:,0]<=30).all()
    recap={'settings':n,'target_trials':30*n,'trials_with_any_result':int(live.sum()),'complete_trials':int(completed.sum()),'settings_all_30':int((completed.sum(1)==30).sum()),'method_rows':int(cnt[:,:,0].sum()),'target_method_rows':30*n*len(allm),'by_group':{}}
    for j,l in enumerate(lane):
        q=(mask&(1<<j)!=0).sum(1)
        recap['by_group'][l]=dict(complete_trials=int(q.sum()),touched_settings=int((q>0).sum()),settings_all_30=int((q==30).sum()),mean_seconds_per_trial=round(sum(t for _,t in times[l])/max(1,sum(z for z,_ in times[l])),5))
        for i,d in enumerate(cells):d[l]=int(q[i])
    for i,d in enumerate(cells):d['fully_paired_reps']=int(completed[i].sum())
    if write:
        emitcsv(out/'large_status.csv',cells)
        mean=sums/np.maximum(1,cnt);rows=[];keycols=list(cells[0])[:7]
        for i,j in zip(*np.nonzero(cnt[:,:,0])):
            d={key:cells[i][key] for key in keycols}
            rows.append(dict(d,method=allm[j],reps=int(cnt[i,j,0]),**{f:round(mean[i,j,h],9) if cnt[i,j,h] else '' for h,f in enumerate(FIELDS)}))
        if rows:emitcsv(out/'large_means.csv',rows)
        bysn=[]
        for typ in TYPES:
            for snr in SN:
                for m in allm:
                    j=allm.index(m)
                    ids=[i for i,d in enumerate(cells) if d['mechanism']==typ and d['SNR']==f'{snr:.0e}' and cnt[i,j,0]==30]
                    if not ids:continue
                    bysn.append(dict(kind=typ,SNR=f'{snr:.0e}',method=m,settings=len(ids),max_settings=240,
                        **{f:round(np.mean(mean[ids,j,h]),8) for h,f in enumerate(FIELDS[:7])}))
        if bysn:emitcsv(out/'complete30_by_snr.csv',bysn)
    return recap
def progress():
    summary={'large':aggregates()}
    for name in ['arch','census']:
        file=Z/name/'status.json'
        if file.exists():summary[name]=json.loads(file.read_text())
    db=Z/'census'/'runs.sqlite3'
    if db.is_file():
        with closing(sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True,timeout=30)) as con:
            got=con.execute('select count(*) from completed').fetchone()[0]
            done=con.execute('select count(*) from (select source,panel,density from trials join completed using(id) group by source,panel,density having count(*)=29)').fetchone()[0]
            summary['census_live']=dict(target=7710,committed_including_base=257+got,settings_all_30=done,rows=9509+con.execute('select coalesce(sum(nresults),0) from parts').fetchone()[0])
    summary['as_of_beijing']=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
    p=Z/'summaries'/'status.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(summary,indent=2));q.replace(p)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':progress()
