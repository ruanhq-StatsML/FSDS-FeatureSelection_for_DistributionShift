"""Validate and combine three author-method outputs. Requires only pandas, NumPy and pyarrow."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

INDEX = ["case","pair","feature"]
CASES = ["main","equal"]
PAIRS = ["AB","BC","AC"]
METHODS = ["FSDS","delta_VIMP","delta_X"]


def main():
    src = Path("audit_runs")
    out = Path("results")
    out.mkdir(exist_ok=True)
    audit = json.loads((src/"audit.json").read_text())
    (out/"audit.json").write_text(json.dumps(audit,indent=2))
    c = pd.read_csv(src/"cfperm.csv")
    assert len(c)==114 and not c.duplicated(INDEX).any()
    fs,sub,auc,post,threshold = [],[],[],[],[]
    for case in CASES:
        ntest = audit[case]["split"]["test"]
        for pair in PAIRS:
            folder = src/case/pair
            def get(name):
                return pd.read_csv(folder/(name+".csv"))
            cf = c[(c.case==case)&(c.pair==pair)].copy()
            assert np.isclose(cf.observed.sum(),1.) and np.isclose(cf.reference_mean.sum(),1.)
            reps = pd.read_csv(src/f"{case}_{pair}_draws.csv")
            assert reps.rep.tolist()==list(range(100 if case=="main" else 20))
            np.testing.assert_allclose(reps.iloc[1:][cf.feature].mean(),cf.reference_mean,atol=1.e-10)
            assert np.allclose(reps.iloc[0][cf.feature],cf.observed)
            ood = get("ood")
            assert len(ood)==19 and np.isclose(ood.pooled.sum(),1.)
            assert get("ood_blocks").groupby("rep").n.first().sum()==audit[case]["n"]-ntest
            loc = get("localization")
            assert len(loc)==19*3*6 and not loc.duplicated(INDEX+["method","subset"]).any()
            rows = loc.query("subset=='all'")
            assert rows.n.eq(ntest).all()
            gr = loc.query("subset!='all'").copy()
            assert (gr.n_in+gr.n_out).eq(ntest).all()
            np.testing.assert_allclose(gr.in_mean-gr.out_mean,gr.estimate,atol=1e-8)
            for method in METHODS:
                block = rows.loc[rows.method==method,["feature","estimate","se","lo","hi","p_adj"]]
                cf = cf.merge(block.set_index("feature").add_prefix(method+"_").reset_index(),
                              on="feature",validate="1:1")
            cf = cf.merge(ood,on="feature",validate="1:1").merge(get("means"),on="feature",validate="1:1")
            assert len(cf)==19 and cf.notna().all().all()
            np.testing.assert_allclose(cf.mean_late-cf.mean_early,cf.delta_X_estimate,atol=1.e-8)
            np.testing.assert_allclose(cf.ridge_late-cf.ridge_early,cf.delta_VIMP_estimate,atol=1.e-8)
            for col in ["pooled","excess","FSDS_estimate"]:
                cf["rank_"+col] = cf[col].rank(method="min",ascending=False).astype(int)
            fs.append(cf.sort_values("rank_pooled"))
            sub.append(gr.drop(columns="n"))
            auc.append(get("domain_auc").assign(case=case,pair=pair))
            post.append(get("native_subset").assign(case=case,pair=pair))
            threshold.append(get("stock_thresholds").assign(case=case,pair=pair))
    features = pd.concat(fs,ignore_index=True)
    groups = pd.concat(sub,ignore_index=True)
    assert len(features)==114 and len(groups)==1710
    features.to_csv(out/"feature_attribution.csv",index=False)
    groups.to_csv(out/"subset_attribution.csv",index=False)
    pd.concat(auc).to_csv(out/"domain_auc.csv",index=False)
    pd.concat(post).to_csv(out/"exploratory_subsets.csv",index=False)
    pd.concat(threshold).to_csv(out/"stock_medians.csv",index=False)
    keys = ["pair","feature","method","subset"]
    m = groups.query("case=='main'").merge(groups.query("case=='equal'"),on=keys,
                                            suffixes=("_main","_equal"),validate="1:1")
    both = m[(m.p_adj_main<.05)&(m.p_adj_equal<.05)&(m.estimate_main*m.estimate_equal>0)]
    both.to_csv(out/"same_direction_both.csv",index=False)
    print("VERIFIED",len(features),len(groups))
    print("BOTH",both.groupby(["pair","method"]).size().to_dict())
    for _,r in both.sort_values("p_adj_main").iterrows():
        print("ROW|"+r.to_json(double_precision=12))
    for _,r in features.iterrows():
        print("FEATURE|"+r.to_json(double_precision=12))
    # Numeric subset table in compact chunks so a single job is easy to audit.
    for (case,pair),g in groups.groupby(["case","pair"]):
        header = list(g.columns)
        print("HEADER|"+json.dumps(header))
        for i in range(0,len(g),10):
            print("GROUPS|"+g.iloc[i:i+10].to_json(orient="values",double_precision=12))


if __name__=="__main__":
    main()
