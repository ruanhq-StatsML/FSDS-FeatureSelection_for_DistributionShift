"""Verify the installed wheel against holdout artifacts before exporting."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import xgboost as xgb
from optiver_attribution.dataset import prepare
from optiver_attribution.model import design, rmspe, KEY
from optiver_attribution.drift import cf_table
from optiver_attribution.report import report

root=Path("results")
data=Path("data")
for view in ["posted","clean200","early","late"]:
    x=pd.read_parquet(data/(view+".parquet"))
    te=x.loc[x.split.eq("test")].reset_index(drop=True)
    model=xgb.Booster()
    model.load_model(root/view/"model.ubj")
    pred=model.predict(xgb.DMatrix(design(te,view)),iteration_range=(0,model.best_iteration+1))
    ref=pd.read_parquet(root/view/"predictions.parquet").reset_index(drop=True)
    pd.testing.assert_frame_equal(te[KEY+["target"]],ref[KEY+["target"]])
    np.testing.assert_allclose(pred,ref.prediction.to_numpy()*1e4,rtol=1e-5)
    phi=pd.read_parquet(root/view/"treeshap_bp.parquet")
    np.testing.assert_allclose(phi.sum(1).to_numpy(),pred,atol=.0003,rtol=.0003)
    print("REPLAY7",view,len(te),rmspe(te.target.to_numpy()*1e4,pred))
z=pd.concat([pd.read_csv(f) for f in sorted(root.glob("cf_*.csv"))])
assert z.rep.nunique()==len(z)==100
cf_table(z).to_csv(root/"cfperm.csv",index=False)
z.sort_values("rep").to_csv(root/"cf_draws.csv",index=False)
assert (root/"fsds.csv").is_file()
assert pd.read_csv(root/"fsds.csv").shape[0]==22
report(root)
print("PASS7 replayed predictions, SHAP, paired CFPerm and FSDS")
