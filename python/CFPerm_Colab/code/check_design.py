"""Audit Gaussian moments and the full planned seed schedule without fitting any models."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from CFPerm_AB import DGP, DGPs, STAGES, grid, seeds

FORMULA = {
    "N0": "No change", "A1": "f1 = f0 + delta", "A2": "f1 = (1 + delta) * f0",
    "A3": "f1 = f0 + delta * X_1", "A4": "f1 = f0 + delta * sum(X) / sqrt(20)",
    "A5": "f1 = f0 + delta * X_6", "B1": "E[X_1] = delta", "B2": "E[X_6] = delta",
    "B3": "E[X_j] = delta / sqrt(20) for all j", "B4": "Var[X_1] = v",
    "B5": "Var[X_6] = v", "B6": "Var[X_j] = v for all j",
}


def targets(i):
    # Derive the targets from the protocol independently of the simulation lambdas.
    name, d = grid[i]
    e1, e6 = np.eye(20)[[0, 5]]
    dense = np.ones(20) / np.sqrt(20)
    mu, var = np.zeros((2, 21)), np.ones((2, 21))  # X_1,...,X_20, noise
    mu[1, :20] += (d or 0) * {"B1": e1, "B2": e6, "B3": dense}.get(name, 0)
    var[1, :20] += ((d or 1) - 1) * {"B4": e1, "B5": e6, "B6": 1}.get(name, 0)
    beta = np.zeros((2, 20))
    beta[:, :5] = 1 / np.sqrt(5)
    beta[1] += (d or 0) * {"A2": beta[0], "A3": e1, "A4": dense, "A5": e6}.get(name, 0)
    a = np.array([0., d if name == "A1" else 0.])
    return mu, var, beta, a


def design(i):
    name, d = grid[i]
    mu, var, beta, a = targets(i)
    row = dict(grid_id=i, setting=name, strength=d, parameter="none" if i == 0 else
               "v" if name in ("B4", "B5", "B6") else "delta", formula=FORMULA[name],
               shift={"N": "Null", "A": "ConceptDrift", "B": "CovariateShift"}[name[0]],
               metric="power" if i else "type_I",
               in_pilot=int(i in STAGES["pilot"][2]), n0=500, n1=500, p=20, noise_var=1,
               covariance="diagonal", E_tau=a[1], E_tau2=round(a[1]**2 + sum((beta[1]-beta[0])**2), 12))
    for t in (0, 1):
        row[f"intercept{t}"] = a[t]
        row[f"SNR{t}"] = round((beta[t]**2 @ var[t, :20]) / var[t, 20], 12)
        row[f"E_Y{t}"] = a[t] + mu[t, :20] @ beta[t]
        for key, x in (("beta", beta), ("mu", mu), ("var", var)):
            row.update({f"{key}{t}_X_{j+1}": v for j, v in enumerate(x[t, :20])})
    return row


def check(i, stage, R):
    name, d = grid[i]
    mu, var, beta, a = targets(i)
    total, squares = np.zeros_like(mu), np.zeros_like(mu)
    for r in range(1, R + 1):
        df = DGP(**DGPs[name](d), seed=seeds(i, r, stage)["data"], epsilon=1)
        if not np.array_equal(df["T"], np.repeat([0, 1], 500)):
            raise ValueError(f"Invalid batch labels at {stage=} {i=} {r=}")
        sample = df.iloc[:, :21].to_numpy(copy=True).reshape(2, 500, 21)
        for t in (0, 1):
            sample[t, :, 20] -= a[t] + sample[t, :, :20] @ beta[t]
        total += sample.sum(1)
        squares += (sample**2).sum(1)
    n = 500 * R
    m, v = total / n, (squares - total**2 / n) / (n - 1)
    return pd.DataFrame(dict(
        stage=stage, grid_id=i, setting=name, strength=d if d is not None else np.nan,
        R=R, T=np.repeat([0, 1], 21), n=n, variable=([f"X_{j}" for j in range(1, 21)] + ["noise"]) * 2,
        target_mean=mu.ravel(), sample_mean=m.ravel(), z_mean=((m - mu) / np.sqrt(var / n)).ravel(),
        target_var=var.ravel(), sample_var=v.ravel(), z_var=((v / var - 1) * np.sqrt((n - 1) / 2)).ravel()))


def seed_audit(stage, R, out):
    plan = pd.DataFrame(dict(stage=s, grid_id=i, rep=r, **seeds(i, r, s))
                        for s, (limit, _, ids) in STAGES.items() for i in ids for r in range(1, limit + 1))
    roles = list(plan.columns[3:])
    counts = []
    for scope, frame in [("planned_pilot", plan[plan.stage == "pilot"]), ("planned_main", plan[plan.stage == "main"]),
                         ("planned_all", plan), (f"checked_{stage}_R{R}", plan[(plan.stage == stage) & (plan.rep <= R)])]:
        x = frame[roles]
        fit = x["fit"].to_numpy()[:, None] + np.r_[0, 2, 3, 100:120]
        counts.append(dict(scope=scope, datasets=len(x), unique_tuples=len(x.drop_duplicates()),
                           duplicate_tuples=x.duplicated().sum(), scalar_count=x.size,
                           unique_scalars=np.unique(x).size, **{f"unique_{k}": x[k].nunique() for k in roles},
                           max_fit_plus_119=fit.max(), fit_overflows=(fit > np.iinfo(np.uint32).max).sum(),
                           fit_with_offsets=fit.size, unique_fit_with_offsets=np.unique(fit).size))
    pd.DataFrame(counts).to_csv(out / "seed_ledger.csv", index=False)
    if counts[2]["fit_overflows"]:
        raise OverflowError("The planned fit seeds exceed uint32 after applying offsets.")
    long = plan.melt(id_vars=["stage", "grid_id", "rep"], var_name="role", value_name="seed")
    shared = long[long.seed.duplicated(keep=False)].sort_values(["seed", "role"])
    shared.to_csv(out / "seed_collisions.csv", index=False)
    print(f"Full plan: {len(plan)} tuples, {counts[2]['duplicate_tuples']} duplicate tuples, "
          f"{shared.seed.nunique()} shared scalar values.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=STAGES, default="pilot")
    p.add_argument("--R", type=int)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    limit, _, ids = STAGES[args.stage]
    R = args.R if args.R is not None else limit
    if not 1 <= R <= limit:
        p.error(f"--R must be in [1, {limit}] for {args.stage}")
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(map(design, range(len(grid)))).to_csv(args.out / "design.csv", index=False)
    seed_audit(args.stage, R, args.out)
    with threadpool_limits(1):
        table = pd.concat([check(i, args.stage, R) for i in ids], ignore_index=True)
    table.to_csv(args.out / "design_check.csv", index=False)
    print(f"{args.stage}, R={R}, {len(table)} marginal checks. Largest absolute discrepancies (descriptive)")
    for key in ("z_mean", "z_var"):
        row = table.loc[table[key].abs().idxmax()]
        print(key, abs(row[key]), row.setting, row.strength, "T", row["T"], row.variable)
