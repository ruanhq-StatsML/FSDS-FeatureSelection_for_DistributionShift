"""Public interface and boundary tests; no credentials or external data required."""
import numpy as np
import pandas as pd
import pytest
from optiver_attribution.dataset import aggregate
from optiver_attribution.model import design, rmspe, train
from optiver_attribution.audit import permutation_indices, comparison
from optiver_attribution.drift import paired_labels,cf_table

def test_boundary_and_reset():
    times=[0,1,299,300,301,599]
    d=pd.DataFrame({"stock_id":96,"time_id":5,"seconds_in_bucket":times})
    for col in ["size","order_count","r_mid","spread_prev","depth_prev","obi_prev",
                "wap_bias_bp","pressure","signed_pressure","depth_change","alignment"]:
        d[col]=1.
    d["r_wap"]=[1234.,3.,4.,9999.,5.,12.]
    d["future_wap_60"]=100.
    d["past30"]=1e6
    x=aggregate(d,0,300)
    y=aggregate(d,300,600)
    assert x.trade_rv.iloc[0]==5 and y.trade_rv.iloc[0]==13
    assert y.end60_rv.iloc[0]==12 and x.end60_rv.iloc[0]==4
    assert not set(["future_wap_60","past30","target"])&set(x.columns)
    assert y.volume.iloc[0]==2

def test_rmspe_and_zero():
    assert rmspe(np.array([2.,4.]),np.array([1.,6.]))==.5
    with pytest.raises(ValueError):
        rmspe([0],[1])

def test_no_split_leakage():
    d=pd.DataFrame({"stock_id":[96,97],"time_id":[5,5],"target":1,"split":["fit","test"]})
    with pytest.raises(ValueError,match="fold"):
        design(d,"early")
    d["split"]="fit"
    d["rv_ratio"]=5.
    with pytest.raises(ValueError,match="unsafe"):
        design(d,"early")

@pytest.mark.parametrize("mode",["within_stock","within_time","global"])
def test_donors(mode):
    d=pd.DataFrame({"stock_id":np.repeat([2,7],30),"time_id":np.tile(np.arange(30),2)})
    for idx in permutation_indices(d,mode,3):
        assert sorted(idx)==list(range(len(d)))
        if mode!="global":
            k="stock_id" if mode=="within_stock" else "time_id"
            np.testing.assert_array_equal(d[k].to_numpy()[idx],d[k].to_numpy())

def test_paired_swaps():
    groups=np.array([7,7,9,12,9])
    w=paired_labels(groups,5)
    assert w[0]==w[1] and w[2]==w[4]
    np.testing.assert_array_equal(w[:5]+w[5:],np.ones(5))

def test_nonzero_reference_tail():
    z=cf_table(pd.DataFrame({"rep":[1,0,2],"a":[0.,1.,.5],"b":[1.,0.,.5]}))
    assert z.iloc[0].feature=="a" and z.iloc[0]["tail"]==pytest.approx(1/3)

def test_identical_models_have_zero_difference():
    y=np.array([1.,2.,4.])
    x=comparison(y,y+1,y+1,[1,1,2],30)
    assert x["delta"]==x["lo"]==x["hi"]==0

def test_fit_and_shap(tmp_path):
    i=np.arange(240)
    d=pd.DataFrame(dict(stock_id=i%2,time_id=i//2,split=np.repeat(["fit","validation","test"],[160,40,40]),
                        target=.002+(.0002*(i%7)),signal=i%7,distractor=i%11))
    d.to_parquet(tmp_path/"early.parquet",index=False)
    train(tmp_path,tmp_path,"early",2)
    out=tmp_path/"early"
    pred=pd.read_parquet(out/"predictions.parquet")
    phi=pd.read_parquet(out/"treeshap_bp.parquet")
    np.testing.assert_allclose(pred.prediction.to_numpy()*1e4,phi.sum(axis=1),rtol=1e-4)
    assert len(pred)==40
