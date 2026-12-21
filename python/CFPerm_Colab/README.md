# CFPerm A/B Monte Carlo

This directory is the uploaded Colab package for the 45-setting CFPerm A/B experiment, plus the aggregation and report scripts used for the main-stage delivery.

Protocol, unchanged from the uploaded scripts:

- Stage `main`, master seed `20261221`, `n_perm=999`, `alpha=0.05`
- 45 settings: N0, A1-A5 and B1-B6 at the published strength grids
- `R=500` independent datasets per setting
- One checkpoint per `(grid_id, rep)`: `raw/sXX_rYYY.npz`
- Native RF path for the 20-dimensional main stage

`SIGNED_SUM` is recomputed from the saved VIMP matrix:

```text
signed = scores[:, :20].sum(axis=1)
p = (1 + sum(signed[1:] >= signed[0])) / len(signed)
reject if p <= 0.05
```

The protocol tests remain absolute `SUM = sum |V_j|`, `MAX`, calibrated `SUM-MAX`, and `Q`.

## Run one round range

```bash
python3 -m venv .venv
.venv/bin/pip install -r code/requirements.txt matplotlib
.venv/bin/python run_rounds.py --first 1 --last 5 --out runs/r001_005 --jobs 0
```

Do not pass `--sklearn` for the main stage. `run_rounds.py` refuses a directory whose `assignment.json` records a different range.

## Aggregate the finished grid

Point `--raw` at every directory that contains `raw/sXX_rYYY.npz`. The aggregator refuses duplicates, failed fits, and seed mismatches. `--require-complete` exits unless all 22,500 main-stage checkpoints are present.

```bash
.venv/bin/python aggregate_ab.py --raw runs/r001_005 --raw runs/r006_010 --out delivery/tables --require-complete
.venv/bin/python report_ab.py --tables delivery/tables --out delivery/report
```

Outputs:

- `replicates.csv.gz`: one row per dataset, four protocol p-values, `SIGNED_SUM`, rejection indicators, and holdout diagnostics
- `statistics.csv.gz`: `B+1` values of `S`, `M`, `Q`, signed sum, and ranks
- `summary.csv` and `wilson.csv`: rejection counts, rates, Monte Carlo SE, and 95% Wilson intervals
- `diagnostics.csv` and `feature_summary.csv`: median and IQR by setting
- `design.csv` and, for a complete grid, `design_check.csv`
- `CFPerm_Experiments_A_and_B_results.pdf` and the power plots

Raw VIMP matrices stay in the checkpoint `scores` array. Package versions are in `code/requirements.txt`; the report also needs `matplotlib`.
