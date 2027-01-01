"""Time-clustered uncertainty for fixed-universe, equal-stock paired contrasts."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

root = Path(sys.argv[1]) if len(sys.argv)>1 else Path("matched")
out = Path("results")
out.mkdir(exist_ok=True, parents=True)
mf = pd.read_csv(Path(__file__).resolve().parents[1]/"manifest.csv")
cov = pd.concat([pd.read_csv(p) for p in sorted(root.glob("cover-*.csv"))],ignore_index=True)
cov = cov.sort_values("stock").fillna(0).astype(int)
assert cov.stock.tolist()==mf.stock_id.tolist() and len(cov)==112
cov.to_csv(out/"coverage.csv",index=False)
print("COVER", cov.sum().to_dict(), flush=True)
table = []
details = []
valid_times = np.unique(np.concatenate([pd.read_parquet(p,columns=["time_id"]).time_id
                                        for p in root.glob("bucket-*.parquet")]))
print("TIME_COUNT",len(valid_times))
n_sim = 4999

for spec in ["bucket","joint","strict","apart","strict_apart","joint:50","strict:50",
             "strict_apart:50","strict:pooled","strict_apart:pooled"]:
    mode = spec.split(":")[0]
    groups = sorted(root.glob(mode+"-*.parquet"))
    if spec.endswith(":50"):
        accepted = set(cov.loc[cov[mode+"_weight"] >= 50,"stock"])
        groups = [f for f in groups if int(f.stem.split("-")[-1]) in accepted]
    if not groups:
        continue
    high,low,weights,ids = [],[],[],[]
    for j,p in enumerate(groups):
        sid = int(p.stem.split("-")[-1])
        g = pd.read_parquet(p)
        if not j:
            names = [x[2:] for x in g.columns if x.startswith("h_")]
            hcols = ["h_"+s for s in names]
            lcols = ["l_"+s for s in names]
            influence = np.zeros((len(valid_times),len(names)))
            seen = np.zeros(len(valid_times),bool)
        th = g[hcols].to_numpy()
        tl = g[lcols].to_numpy()
        n = g.n.sum()
        assert abs(n-int(cov.loc[cov.stock.eq(sid),mode+"_weight"].iloc[0]))<1e-5
        high.append(th.sum(axis=0)/n)
        low.append(tl.sum(axis=0)/n)
        weights.append(n)
        ids.append(sid)
        k = valid_times.searchsorted(g.time_id.to_numpy())
        assert len(np.unique(k))==len(k) and np.all(valid_times[k]==g.time_id)
        seen[k]=True
        influence[k] += (th-tl-g.n.to_numpy()[:,None]*(high[-1]-low[-1])) / n
    high, low = np.array(high),np.array(low)
    diff = high-low
    avg,avgH,avgL = diff.mean(0),high.mean(0),low.mean(0)
    if spec.endswith(":pooled"):
        avgH = np.average(high, axis=0, weights=weights)
        avgL = np.average(low, axis=0, weights=weights)
        avg = avgH-avgL
        influence.fill(0.)
        for p in groups:
            g = pd.read_parquet(p)
            k = valid_times.searchsorted(g.time_id.to_numpy())
            residual = g[hcols].to_numpy()-g[lcols].to_numpy()-g.n.to_numpy()[:,None]*avg
            influence[k] += residual * len(ids)/sum(weights)
    assert np.abs(influence.sum(0)).max()<1e-5
    G = int(seen.sum())
    influence = influence[seen] / len(ids) * np.sqrt(G / (G-1))
    se = np.sqrt(np.sum(influence**2, axis=0))
    rng = np.random.default_rng(20270101)
    draws = np.concatenate([rng.standard_normal((min(256,n_sim-k),G)) @ influence
                            for k in range(0,n_sim,256)])
    zdraw = draws / np.maximum(se,1e-12)
    for j,key in enumerate(names):
        group = key.rstrip("0123456789")
        family = [k for k,y in enumerate(names) if y.rstrip("0123456789")==group]
        critical = np.quantile(np.abs(zdraw[:,family]).max(axis=1),.95)
        d = avg[j]
        table.append(dict(mode=spec,metric=key,stocks=len(ids),times=G,weight=round(sum(weights)),
                          high=avgH[j],low=avgL[j],diff=d,se=se[j],lo=d-critical*se[j],
                          hi=d+critical*se[j],positive=int((diff[:,j]>0).sum()),
                          median=np.median(diff[:,j]),critical=critical))
    if ":" in spec:
        continue
    for si,sid in enumerate(ids):
        item = dict(mode=spec,stock_id=sid,weight=round(weights[si]))
        for j,key in enumerate(names):
            if "sec" not in key:
                item.update({key+"_high":high[si,j],key+"_low":low[si,j],key+"_diff":diff[si,j]})
        details.append(item)

df=pd.DataFrame(table)
stock=pd.DataFrame(details)
df.to_csv(out/"contrasts.csv", index=False,float_format="%.10g")
stock.to_csv(out/"by_stock.csv", index=False,float_format="%.10g")
for key,frame in (("RESULT",df[(~df.metric.str.contains("sec|five")) |
                  df["mode"].isin(["joint","strict","strict:pooled"])]),("COVERAGE",cov),
                  ("STOCK",stock.loc[stock["mode"]=="strict",["stock_id","weight"]+
                        [f"wap_rate{k}_diff" for k in (1,5,10,30,60)]+["wap_cum30_diff","wap_cum60_diff"]])):
    for line in frame.to_csv(index=False,float_format="%.9g").splitlines():
        print(key+"|"+line)
