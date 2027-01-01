"""Out-of-sample localization. All comparisons share matched stock-time keys."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from optiver_attribution import drift
from optiver_attribution.model import KEY


def strata(dev, test, stocks, test_stocks, cols):
    # Symmetric rules avoid choosing the low or high side on a single noisy view.
    ref = pd.DataFrame(dev,columns=cols)
    val = pd.DataFrame(test,columns=cols)
    cut = ref.groupby(stocks).median()
    high = val.to_numpy() >= cut.loc[test_stocks].to_numpy()
    masks = {f:high[:,cols.index(f)] for f in ("pressure","depth","spread","trade_rv_100s")}
    masks["pressure_high_depth_low"] = masks["pressure"] & ~masks["depth"]
    return cut,masks


def pfi_dev_donors(z,v,y,w,ids,ids_test):
    """Exact expected loss increase from an independent empirical within-stock donor."""
    fit = Ridge(alpha=1.).fit(z,y)
    err = (w-fit.predict(v))[:,None]
    grp = pd.DataFrame(z).groupby(ids)
    m = grp.mean().loc[ids_test].values
    var = grp.var(ddof=0).loc[ids_test].values
    b = fit.coef_[None,:]
    return (err+b*(v-m))**2 + b**2*var - err**2


def compare(loss, times, names, mask=None):
    # Influence function of the contrast. Keep all paired stocks in the same time cluster.
    n = len(loss)
    if mask is None:
        value = loss.mean(axis=0)
        infl = (loss-value)/n
        aux = dict(n=n)
    else:
        n1,n0 = int(mask.sum()),int((~mask).sum())
        assert n1>80 and n0>80
        a,b = loss[mask].mean(axis=0),loss[~mask].mean(axis=0)
        value = a-b
        infl = np.where(mask[:,None],(loss-a)/n1,-(loss-b)/n0)
        aux = dict(in_mean=a,out_mean=b,n_in=n1,n_out=n0)
    u = pd.DataFrame(infl).groupby(times).sum().to_numpy()
    se = np.sqrt((u**2).sum(0)*len(u)/(len(u)-1))
    z = np.divide(value,se,out=np.zeros_like(value),where=se>0)
    p = 2*norm.sf(abs(z))
    return pd.DataFrame(dict(feature=names,estimate=value,se=se,lo=value-1.96*se,
                             hi=value+1.96*se,p=p,**aux))


def run(case,pair):
    folder = Path("pair")
    folder.mkdir(exist_ok=True)
    dst = Path("out")/case/pair
    dst.mkdir(exist_ok=True, parents=True)
    for letter,alias in zip(pair,("early","late")):
        (folder/(alias+".parquet")).symlink_to(Path(f"data/{case}_{letter}.parquet").resolve())
    d,x0,x1 = drift.load_pair(folder)
    dev = d.split.ne("test").to_numpy()
    assert set(d.time_id[dev]).isdisjoint(d.time_id[~dev])
    c = d[~dev].reset_index(drop=True)
    t = c.time_id.to_numpy()
    sid,sid_test = d.stock_id.to_numpy()[dev], c.stock_id.to_numpy()
    y,w = d.target.to_numpy()[dev]*1e4,c.target.to_numpy()*1e4
    cols = list(x0.columns)
    a,b = x0.to_numpy(float),x1.to_numpy(float)
    assert len(cols)==19
    pooled = .5*(a+b)
    cuts,masks = strata(pooled[dev],pooled[~dev],sid,sid_test,cols)
    cuts.to_csv(dst/"stock_thresholds.csv")
    sc = StandardScaler().fit(np.vstack((a[dev],b[dev])))
    z0,z1 = sc.transform(a),sc.transform(b)
    gaps = [pfi_dev_donors(z[dev],z[~dev],y,w,sid,sid_test) for z in (z0,z1)]
    features = pd.DataFrame(dict(feature=cols,mean_early=a[~dev].mean(0),
                                 mean_late=b[~dev].mean(0),ridge_early=gaps[0].mean(0),
                                 ridge_late=gaps[1].mean(0)))
    features.to_csv(dst/"means.csv",index=False)
    fs = drift.fsds(folder,dst)
    loss = pd.read_parquet(dst/"paired_losses.parquet")
    halves = [loss.loc[loss.half==k].reset_index(drop=True) for k in (0,1)]
    for f in halves:
        np.testing.assert_array_equal(f[KEY],c[KEY])
    risk = (halves[0][cols].values+halves[1][cols].values)/2
    np.testing.assert_allclose(risk.mean(0),fs.po_loco_bp2)
    results = []
    for method,mat in [("FSDS",risk),("delta_VIMP",gaps[1]-gaps[0]),("delta_X",b[~dev]-a[~dev])]:
        assert np.isfinite(mat).all()
        full = compare(mat,t,cols)
        if method=="FSDS":
            np.testing.assert_allclose(full.se,fs.se_time_conditional,rtol=1e-6)
        full["p_adj"] = (full.p*len(cols)*3).clip(upper=1)
        sub = pd.concat([compare(mat,t,cols,m).assign(subset=k) for k,m in masks.items()])
        sub["p_adj"] = (sub.p*len(cols)*len(masks)*3).clip(upper=1)
        full["subset"] = "all"
        results.extend([full.assign(method=method),sub.assign(method=method)])
        print("GLOBAL|"+method+"|"+full.to_json(orient="records",double_precision=10),flush=True)
        print("STRATA|"+method+"|"+sub.sort_values("p").head(12).to_json(orient="records",double_precision=10),flush=True)
        print("COUNTS|",method,(full.p_adj<.05).sum(),(sub.p_adj<.05).sum(),flush=True)
    pd.concat(results).assign(pair=pair,case=case).to_csv(dst/"localization.csv",index=False)
    print("MEANS|"+features.to_json(orient="records",double_precision=10),flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])
