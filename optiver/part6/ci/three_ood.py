"""Call the upstream OOD wrapper and subset routine. Never train on the test IDs."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from OOD_vimp_wrapper import ood_vimp_wrapper
from experiments.deep_active_sampling import ood_vimp as ov
from vimp_posthoc_localization import subset_on_driver

SEED=20270101
KEY=["stock_id","time_id","split","target"]


def rbf_parts(x,y,gamma):
    """Algebraically identical kernel means without a [n,n,p] temporary."""
    def k(a,b):
        d = cdist(a,b,metric="sqeuclidean")
        d *= -gamma
        return float(np.exp(d,out=d).mean())
    return k(x,x),k(y,y),k(x,y)


def block(x0,x1,y,t,ids,seed):
    is_train = np.isin(t,ids[:len(ids)//2])
    assert not set(t[is_train]).intersection(t[~is_train])
    sc = StandardScaler().fit(np.vstack((x0[is_train],x1[is_train])))
    x0,x1 = sc.transform(x0),sc.transform(x1)
    train = np.tile(is_train,2)
    def split(X,W,Y,**kwargs):
        assert np.all(W[:len(y)]==0) and np.all(W[len(y):]==1)
        return X[train],X[~train],W[train],W[~train],Y[train],Y[~train]
    with patch.object(ov,"train_test_split",split), patch.object(ov,"_rbf_parts",rbf_parts):
        return ood_vimp_wrapper(np.c_[x0,y],np.c_[x1,y],n_perm=20,seed=seed)


def study(case,pair):
    dst=Path("out")/case/pair
    dst.mkdir(exist_ok=True,parents=True)
    df_batch1,df_batch2 = [pd.read_parquet(f"data/{case}_{letter}.parquet") for letter in pair]
    pd.testing.assert_frame_equal(df_batch1[KEY],df_batch2[KEY])
    q = df_batch1.split.ne("test").values
    t = df_batch1.time_id.to_numpy()[q]
    ids = np.unique(t)
    assert len(ids)==3064 and not set(ids).intersection(df_batch1.time_id[~q])
    np.random.default_rng(SEED+823).shuffle(ids)
    x0,x1 = [d.drop(columns=KEY).to_numpy(float) for d in (df_batch1,df_batch2)]
    cols = df_batch1.drop(columns=KEY).columns.tolist()
    y = df_batch1.target.to_numpy()[q]*1e4
    a,b = x0[q],x1[q]
    np.testing.assert_allclose(ov._rbf_parts(a[:50],b[:50],.01),
                               rbf_parts(a[:50],b[:50],.01),rtol=1e-12)
    chunks = []
    for rep,part in enumerate(np.array_split(ids,64)):
        m = np.isin(t,part)
        r = block(a[m],b[m],y[m],t[m],part,SEED+rep)
        assert all(np.isfinite(v).all() for v in r.values())
        chunks.append(pd.DataFrame(r).assign(feature=cols,rep=rep,n=m.sum()))
        if rep%8==0:
            print("block",rep,int(m.sum()),flush=True)
    raw = pd.concat(chunks)
    assert raw.groupby("rep").n.first().sum()==len(t)
    raw.to_csv(dst/"ood_blocks.csv",index=False)
    res = pd.DataFrame({"feature":cols})
    for name in ("pooled","po_vimp","MMD_vimp","rf_vimp"):
        z = np.stack([group[name].to_numpy() for group in chunks])
        res[name] = np.average(z,axis=0,weights=[int(g.n.iat[0]) for g in chunks])
        res[name+"_top3"] = (np.argsort(np.argsort(-z,axis=1),axis=1)<3).mean(axis=0)
    assert abs(res.pooled.sum()-1.)<1e-6
    res = res.sort_values("pooled",ascending=False)
    res.to_csv(dst/"ood.csv",index=False)
    print("OOD|"+res.to_json(orient="records",double_precision=9),flush=True)
    j = int(res.index[0])
    sc = StandardScaler().fit(np.vstack((a,b)))
    sdf,contrast,flag = subset_on_driver(sc.transform(a),y,sc.transform(b),y,
                                         B=3,j_star=j,driver_idx=[j],seed=SEED)
    sdf["driver"] = cols[j]
    sdf["raw_cut"] = sdf.thr*sc.scale_[j]+sc.mean_[j]
    sdf["flag"] = flag
    sdf["abs_gap_contrast"] = contrast
    sdf.to_csv(dst/"native_subset.csv",index=False)
    print("POSTHOC|"+sdf.to_json(orient="records"),flush=True)
    # Held-out marginal domain separability, separate from feature ranking.
    def auc(idx):
        def xy(m):
            z = np.vstack((x0[m],x1[m]))[:,idx]
            return z,np.repeat([0,1],m.sum())
        z,t = xy(q)
        model = RandomForestClassifier(n_estimators=100,min_samples_leaf=25,
                    max_depth=10,n_jobs=4,random_state=SEED).fit(z,t)
        u,v = xy(~q)
        return roc_auc_score(v,model.predict_proba(u)[:,1])
    diag = pd.DataFrame([dict(top=cols[j],auc_all=auc(list(range(len(cols)))),
                              auc_first=auc([j]),auc_drop=auc([i for i in range(len(cols)) if i!=j]))])
    diag.to_csv(dst/"domain_auc.csv",index=False)
    print("DOMAIN|"+diag.to_json(orient="records"),flush=True)


if __name__=="__main__":
    study(*sys.argv[1:])
