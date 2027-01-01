"""Refit paired CFPerm on development time IDs. One swap per time_id."""
import json
import sys
from pathlib import Path

import pandas as pd
from optiver_attribution.drift import cfperm, cf_table

CASES = {"main": 99, "equal": 19}
PAIRS = ["AB", "BC", "AC"]


def fit(pair, shard):
    assert pair in PAIRS and 0 <= shard < 4
    for case, permutations in CASES.items():
        folder = Path("data") / (case+pair)
        folder.mkdir(parents=True, exist_ok=True)
        for letter, name in zip(pair, ["early", "late"]):
            z = pd.read_parquet(f"data/{case}_{letter}.parquet")
            z = z[z.split.ne("test")].reset_index(drop=True)
            z.to_parquet(folder/f"{name}.parquet", index=False)
        print("START",case,pair,shard,len(z),flush=True)
        cfperm(folder,Path("out")/case/pair,permutations=permutations,
               shard=shard,shards=4,trees=48)


def report():
    dest = Path("result")
    dest.mkdir(exist_ok=True)
    rows = []
    for case, permutations in CASES.items():
        for pair in PAIRS:
            raw = pd.concat([pd.read_csv(Path("draws")/case/pair/f"cf_{k:02d}.csv")
                             for k in range(4)],ignore_index=True).sort_values("rep")
            assert len(raw)==permutations+1 and raw.notna().all().all()
            raw.to_csv(dest/f"{case}_{pair}_draws.csv",index=False)
            scores = cf_table(raw).assign(case=case,pair=pair)
            rows.append(scores)
            print("CFRESULT|"+scores.to_json(orient="records",double_precision=8))
    pd.concat(rows).to_csv(dest/"cfperm.csv",index=False)


if __name__=="__main__":
    if sys.argv[1]=="report":
        report()
    else:
        fit(sys.argv[1],int(sys.argv[2]))
