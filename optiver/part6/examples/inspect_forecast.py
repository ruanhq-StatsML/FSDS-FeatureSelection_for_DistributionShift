"""Read RF SHAP outputs with no fitting, estimator loading or market-data download."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def inspect_key(root, view, index):
    path = Path(root) / ("rf_" + view)
    rows = pd.read_parquet(path / "predictions.parquet")
    local = np.load(path / "local.npz")
    row = rows.iloc[index]
    phi = local["phi"][index]
    np.testing.assert_allclose(row.base_bp + phi.sum(), row.prediction_bp, atol=1e-7)
    table = pd.DataFrame(phi, columns=local["features"], index=local["starts"])
    print(row.to_string())
    print("TreeSHAP by start second, bp")
    print(table.sum(axis=1))
    print("TreeSHAP by factor, bp")
    print(table.sum(axis=0).sort_values(key=np.abs, ascending=False))
    print("Joint pressure contribution, bp")
    print(table[["pressure","peak_pressure","signed_pressure","high_pressure_rate"]].to_numpy().sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path,help="results folder from a local fit, or run folder in the release")
    parser.add_argument("--view",choices=["early","late"],default="late")
    parser.add_argument("--index",type=int, default=0)
    args = parser.parse_args()
    inspect_key(args.output,args.view,args.index)
