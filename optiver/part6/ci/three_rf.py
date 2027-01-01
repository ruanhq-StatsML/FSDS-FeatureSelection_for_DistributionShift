"""Aggregate native RFPerm outputs and hold-out paired error differences."""
from pathlib import Path
import json
import sys
import pandas as pd
import numpy as np


def cluster(d,g):
    mean = d.mean()
    s = (d-mean).groupby(g).sum()
    se = s.std(ddof=1)*np.sqrt(len(s))/len(d)
    return [mean,mean-1.96*se,mean+1.96*se]


def main(case,pair):
    folder = Path("out")/case/pair
    r = pd.read_csv(folder/"rfperm.csv")
    z = pd.read_csv(folder/"predictions.csv")
    assert len(r)==14 and len(z)==r.n_test.sum() and z.time_id.nunique()==766
    assert not z.duplicated(["stock_id","time_id"]).any()
    loss = {k:(z[k]-z.y)**2 for k in ["same","move","fresh"]}
    ans = dict(case=case,pair=pair,n=len(z),flagged=int((r.holm14<.05).sum()),
               native05=int((r.native_p<.05).sum()),
               rmse={k:float(np.sqrt(e.mean())) for k,e in loss.items()},
               transport=cluster(loss["move"]-loss["same"],z.time_id),
               refresh=cluster(loss["move"]-loss["fresh"],z.time_id))
    (folder/"rf_summary.json").write_text(json.dumps(ans))
    print("RFMEAS|"+json.dumps(ans))
    print("NATIVEP|"+r.to_json(orient="records",double_precision=9))
    z["err"] = z.fresh-z.y
    z["ae"] = z.err.abs()
    groups = []
    for dims in [["high_prediction","high_pressure"],["high_prediction","high_pressure","high_activity"]]:
        table = z.groupby(dims).agg(n=("y","size"),pred=("fresh","mean"),real=("y","mean"),
                        mae=("ae","mean"),spread=("spread","mean"),depth=("depth","median"),
                        pressure=("pressure","median"),vol_per_s=("activity","median")).reset_index()
        assert table.n.sum()==len(z)
        groups.append(table)
        print("POLICY"+str(len(dims))+"|"+table.to_json(orient="records",double_precision=6))
    pd.concat(groups,ignore_index=True).to_csv(folder/"policy_groups.csv",index=False)
    (folder/"predictions.csv").unlink()


if __name__=="__main__":
    main(*sys.argv[1:])
