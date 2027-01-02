"""Merge immutable main-stage NPZ checkpoints from directories or transfer ZIPs."""
import argparse
import csv
import fcntl
import hashlib
import json
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))
from CFPerm_AB import grid, seeds, DGPs, baseline
from status import inspect
from results import draw
from summarize import design, wilson

PLAN = json.loads((HERE / "plan.json").read_text()) if (HERE / "plan.json").exists() else {
    "server":[1,50], "local":[100,51], "kaggle":[101,120], "colab":[121,140]}
ROUNDS = {who:list(range(a,b+1) if a<=b else range(a,b-1,-1)) for who,(a,b) in PLAN.items()}
OWNER = {r:who for who,rs in ROUNDS.items() for r in rs}
if sorted(sum(ROUNDS.values(), [])) != list(range(1,141)):
    raise ValueError("plan.json needs exactly one owner per round, 1 through 140")
IDS = range(len(grid))
KEYS = [(i,r) for i in IDS for r in sorted(OWNER)]
TIMES = {"start","end","cpu_seconds"}
FIXED = ["grid_id","rep"]
TESTS = ("SUM","MAX","SUMMAX","Q")


def key(name):
    match = re.fullmatch(r"s(\d{2})_r(\d{3})\.(npz|json)", name)
    if not match: raise ValueError(f"Invalid checkpoint name {name}")
    i,r = map(int,match.groups()[:2])
    if i not in IDS or r not in OWNER: raise ValueError(f"Outside the 140-round plan: {name}")
    return i,r


def filename(k):
    return "s%02d_r%03d.npz" % k


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def equivalent(a,b):
    with np.load(a,allow_pickle=False) as x, np.load(b,allow_pickle=False) as y:
        if set(x.files)!=set(y.files): raise ValueError("different fields")
        for k in sorted(set(x.files)-TIMES):
            if not np.array_equal(x[k],y[k]): raise ValueError(f"different {k}")


def validate(path,i,r):
    s=seeds(i,r,"main")
    inspect(path,"main",999,i,r,s,{})
    name,d=grid[i]
    kw=DGPs[name](d)
    star=np.random.default_rng(s["star"]).normal(size=(1000,20))
    truth=kw.get("mean_shift",0)+star@(kw.get("beta1",baseline(20))-baseline(20))
    with np.load(path,allow_pickle=False) as z:
        np.testing.assert_allclose(z["truth"],truth,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(z["scores"][0,21:23],[z["tau0"].mean(),z["tau0"].var()],rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(z["q1_upper"],np.quantile(z["scores"][1:,:20],.95,axis=0),rtol=1e-12,atol=1e-12)


def inputs(src,work):
    """Yield checkpoint files only. Never unpack arbitrary ZIP member paths."""
    if src.is_dir():
        if (src/"main/raw").is_dir(): src=src/"main"
        if src.name=="raw": src=src.parent
        if not (src/"raw").is_dir() and not (src/"failed").is_dir():
            raise ValueError(f"{src} needs raw/ or failed/")
        for sub,pat in (("failed","*.json"),("raw","*.npz")):
            for f in sorted((src/sub).glob(pat)):
                yield f.name,f
    elif src.is_file() and zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as z:
            found=False
            for member in z.infolist():
                p=Path(member.filename)
                if "pilot" in p.parts or "__MACOSX" in p.parts or p.name.startswith("._"): continue
                if (p.parent.name,p.suffix) not in (("raw",".npz"),("failed",".json")): continue
                found=True
                key(p.name)
                if member.file_size>8_000_000: raise ValueError(f"Oversized checkpoint {p.name}")
                tmp=work/"incoming"
                with z.open(member) as f, tmp.open("wb") as dest: shutil.copyfileobj(f,dest)
                yield p.name,tmp
            if not found: raise ValueError(f"No checkpoints in {src}")
    else: raise ValueError(f"Expected directory or ZIP: {src}")


def ingest(sources,root,work,cache=None,allowed=None):
    """Stage each new record once. Conflicts leave the previous merge untouched."""
    cache=cache or {}
    raw=root/"raw"
    staged=work/"raw"
    staged.mkdir(exist_ok=True)
    errors=[]
    new={}
    duplicate=0
    for src in sources:
        for name,f in inputs(src,work):
            k=key(name)
            if allowed is not None and k[1] not in allowed: continue
            try:
                if name.endswith(".json"):
                    mark=json.loads(f.read_text())
                    raise ValueError(f"Failed labeling b={mark.get('b')}. {mark.get('reason','Unspecified failure')}. Record {json.dumps(mark,ensure_ascii=False)}")
                dest=staged/name if k in new else raw/name
                digest=sha(f)
                if dest.exists():
                    if digest!=sha(dest):
                        validate(f,*k)
                        equivalent(dest,f)
                    if cache.get(k) not in (None,sha(dest)):
                        raise ValueError("Stored file changed since validation")
                    duplicate+=1
                else:
                    shutil.copyfile(f,staged/name)
                    validate(staged/name,*k)
                    new[k]=str(src)
            except Exception as exc:
                errors.append(dict(grid_id=k[0],rep=k[1],source=str(src),file=name,
                                   reason=str(exc) or repr(exc),seeds=json.dumps(seeds(*k,"main"))))
    return new,duplicate,errors


def balanced(frame,reps):
    rows=[]
    for i in IDS:
        row=dict(**design(i),R=len(reps),n_perm=999,alpha=.05)
        if reps:
            g=frame[(frame.grid_id==i)&frame.rep.isin(reps)]
            if sorted(g.rep)!=sorted(reps): raise RuntimeError("Unbalanced summary")
            for t in ("MSE","Q","H","level_sq","rej_alter","rej_whole"): row[t]=g[t].mean()
            row["MSE_se"]=g.MSE.sem()
            for t in TESTS:
                w=wilson(int(g["reject_"+t].sum()),len(reps))
                row["Q_rate" if t=="Q" else t]=w["rate"]
                row.update({t+"_"+k:w[k] for k in ("k","lo","hi","mcse")})
        else:
            for t in ("MSE","Q","H","level_sq","rej_alter","rej_whole","MSE_se","SUM","MAX","SUMMAX","Q_rate"):
                row[t]=np.nan
            for t in TESTS:
                for k in ("k","lo","hi","mcse"): row[t+"_"+k]=np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def tables(work,frame,duplicates,added):
    present=set(map(tuple,frame[FIXED].values.tolist()))
    complete=[r for r in sorted(OWNER) if all((i,r) in present for i in IDS)]
    counts=[dict(grid_id=i,setting=grid[i][0],strength=grid[i][1],
                 valid=sum((i,r) in present for r in OWNER),expected=140,
                 complete_R=len(complete)) for i in IDS]
    pd.DataFrame(counts).to_csv(work/"coverage.csv",index=False)
    with (work/"missing.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["grid_id","rep","owner","setting","strength","seed_data"])
        for i,r in KEYS:
            if (i,r) not in present: w.writerow([i,r,OWNER[r],*grid[i],seeds(i,r,"main")["data"]])
    groups={"":complete,"_001_100":[r for r in complete if r<=100],
            "_101_140":[r for r in complete if r>100]}
    groups.update({"_"+who:[r for r in complete if OWNER[r]==who] for who in ROUNDS})
    compare=None
    for suffix,reps in groups.items():
        table=balanced(frame,reps)
        table.to_csv(work/f"summary{suffix}.csv",index=False)
        if compare is None: compare=table[["grid_id","setting","strength","metric"]].copy()
        for col in ["R","MSE","SUM","MAX","SUMMAX","SUMMAX_lo","SUMMAX_hi","Q_rate"]:
            compare[col+(suffix or "_all")]=table[col]
    compare.to_csv(work/"comparison.csv",index=False)
    info=dict(valid=len(present),expected=len(KEYS),failed=0,complete_reps=complete,complete_R=len(complete),
              primary_R=len(groups["_001_100"]),extension_R=len(groups["_101_140"]),
              pending=len(KEYS)-len(present),new=added,duplicate_inputs=duplicates,
              labelings=1000*len(present),owner_R={w:len(groups["_"+w]) for w in ROUNDS})
    (work/"progress.json").write_text(json.dumps(info,indent=2)+"\n")
    return info


class NoLabelExport:
    def writerows(self,items): pass


def merge(sources,root,work):
    raw=root/"raw"
    out=root/"merged"
    raw.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    history=out/"replicates.csv.gz"
    old=pd.read_csv(history,float_precision="round_trip") if history.exists() else pd.DataFrame(columns=FIXED)
    cache={(int(t.grid_id),int(t.rep)):t.sha256 for t in old.itertuples()}
    if len(cache)!=len(old): raise ValueError("Duplicate stored keys")
    for k,h in cache.items():
        f=raw/filename(k)
        if not f.exists() or sha(f)!=h: raise ValueError(f"Changed or missing committed file {f}")
    new,dups,errors=ingest(sources,root,work,cache)
    if errors:
        pd.DataFrame(errors).to_csv(work/"conflicts.csv",index=False)
        (work/"conflicts.csv").replace(out/"conflicts.csv")
        with (out/"incidents.jsonl").open("a") as f:
            for e in errors: print(json.dumps(e),file=f)
        raise SystemExit(f"Merge stopped. See {out/'conflicts.csv'}. Previous snapshot preserved.")
    rows=[]
    tmp=work/"merged"
    tmp.mkdir()
    (tmp/"matrices").mkdir()
    orphan={key(f.name) for f in raw.glob("*.npz")}-set(cache)
    for i,r in sorted(set(new)|orphan):
        k=(i,r)
        src=work if k in new else root
        f=src/"raw"/filename(k)
        if k in orphan: validate(f,*k)
        row=draw(src,tmp,"main",i,r,NoLabelExport())
        row.update(owner=OWNER[r],source=new.get(k,"restored"),sha256=sha(f))
        rows.append(row)
    frames=[x for x in (old,pd.DataFrame(rows)) if not x.empty]
    frame=pd.concat(frames,ignore_index=True).sort_values(FIXED) if frames else old
    if frame.duplicated(FIXED).any(): raise RuntimeError("Nonunique keys")
    frame.to_csv(tmp/"replicates.csv.gz",index=False)
    # Compact per-label partitions append without rewriting prior permutation tables.
    (tmp/"statistics").mkdir()
    for i,r in sorted(set(new)|orphan):
        name=filename((i,r))
        f=(work if (i,r) in new else root)/"raw"/name
        with np.load(f,allow_pickle=False) as z: a=z["scores"]
        v=np.abs(a[:,:20])
        s,m=v.sum(axis=1),v.max(axis=1)
        def upper(x):
            return (len(x)-np.searchsorted(np.sort(x),x,side="left"))/len(x)
        pS,pM=upper(s),upper(m)
        b=np.arange(len(a))
        pd.DataFrame(dict(grid_id=i,rep=r,b=b,observed=(b==0).astype(int),S=s,M=m,
                          pS=pS,pM=pM,min_p=np.minimum(pS,pM),Q=a[:,20],theta=a[:,21],
                          H=a[:,22],train_n1=a[:,23].astype(int))).to_csv(
            tmp/"statistics"/name.replace(".npz",".csv.gz"),index=False,compression={"method":"gzip","compresslevel":2})
    info=tables(tmp,frame,dups,len(new))
    (out/"matrices").mkdir(exist_ok=True)
    (out/"statistics").mkdir(exist_ok=True)
    for k in new:
        name=filename(k)
        (work/"raw"/name).replace(raw/name)
    for f in (tmp/"matrices").iterdir(): f.replace(out/"matrices"/f.name)
    for f in (tmp/"statistics").iterdir(): f.replace(out/"statistics"/f.name)
    for f in tmp.glob("*.csv*"): f.replace(out/f.name)
    (out/"conflicts.csv").unlink(missing_ok=True)
    (tmp/"progress.json").replace(out/"progress.json")
    return info


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources",nargs="+",type=Path)
    p.add_argument("--out",type=Path,default=Path("combined"))
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    with (a.out/"merge.lock").open("a") as lock, tempfile.TemporaryDirectory(dir=a.out) as tmp:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(json.dumps(merge(a.sources,a.out,Path(tmp)),indent=2))
