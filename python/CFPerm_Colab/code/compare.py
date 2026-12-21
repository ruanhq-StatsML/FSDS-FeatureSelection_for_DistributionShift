"""Compare unpaired pilot runs at the same simulation budget."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from summarize import wilson

here=Path(__file__).resolve().parent
methods=["SUM","MAX","SUMMAX","Q"]


def compare(out):
    old=pd.read_csv(here/"prior_replicates.csv")
    new=pd.read_csv(out/"replicates.csv.gz")
    runtime=json.loads((out/"runtime.json").read_text())
    archive=json.loads((here/"prior_run.json").read_text())
    assert set(old.seed_data).isdisjoint(new.seed_data)
    rates=[]
    timing=[]
    cells=[]
    for label,df,elapsed,jobs,mse,cpu in [
        ("Logistic",old,archive["seconds"],archive["jobs"],"mse","cpu"),
        ("RF",new,runtime["elapsed_seconds"],runtime["workers"],"MSE","cpu_seconds")]:
        assert len(df)==120 and df.n_perm.eq(99).all()
        assert df.status.isin(["ok","valid"]).all()
        assert not df.duplicated(["grid_id","rep"]).any()
        timing.append(dict(version=label,workers=jobs,datasets=len(df),assignments=12000,
             wall_sec=elapsed,wall_min=elapsed/60 if elapsed else None,cpu_hours=df[cpu].sum()/3600,
             mean_cpu_sec_dataset=df[cpu].mean(),failures=0,
             projected_main_days=elapsed*22500000/12000/86400 if elapsed else None))
        for i,g in df.groupby("grid_id"):
            assert sorted(g.rep)==list(range(1,21))
            row=dict(grid_id=i,setting=g.setting.iloc[0],strength=g.strength.iloc[0],
                     version=label,R=20,n_perm=99,MSE=g[mse].mean(),mean_cpu_sec=g[cpu].mean())
            for test in methods:
                p=g["p_"+test]
                rej=g["reject_"+test]
                assert p.between(.01,1).all() and (p.le(.05)==rej).all()
                res=wilson(int(rej.sum()),20)
                rates.append(dict(test=test,**res,version=label,grid_id=i,setting=row["setting"],
                                  strength=row["strength"],R=20,n_perm=99))
                row[test+"_rate"]=res["rate"]
                row[test+"_k"]=res["k"]
            cells.append(row)
    t=pd.DataFrame(timing)
    c=pd.DataFrame(cells).sort_values(["grid_id","version"])
    c.to_csv(out/"pilot_comparison.csv",index=False)
    t.to_csv(out/"runtime_comparison.csv",index=False)
    pd.DataFrame(rates).to_csv(out/"pilot_intervals.csv",index=False)
    return c,t


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("pilot/results"))
    compare(p.parse_args().out)
