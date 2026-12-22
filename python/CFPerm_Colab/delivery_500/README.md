# CFPerm Experiments A and B — 500-replicate results

This package is the completed main-stage grid: 45 settings, 500 replicates each, 22,500 datasets. Pilot results are not included.

Protocol: `n0 = n1 = 500`, `p = 20`, `R = 500`, `B = 999`, `alpha = 0.05`, master seed `20261221`, stage `main`.

## What is in the archive

- `results/CFPerm_Experiments_A_and_B_results.pdf` — rejection-rate tables, power plots, diagnostics, interpretation, runtime, and implementation notes.
- `results/power_A.pdf`, `results/power_B_mean.pdf`, `results/power_B_variance.pdf` — rejection rate versus strength, with a horizontal line at 0.05.
- `tables/summary.csv` — one row per setting. For each test: rejection count, rate, Monte Carlo SE, and 95% Wilson interval. `Q` is the median observed Q; `Q_rate` is the Q rejection rate.
- `tables/runtime.json` — total and mean CPU seconds. Per-dataset `cpu_seconds` are in `replicates.csv.gz` and in each checkpoint. `statistics.csv.gz` does not store runtime.
- `tables/wilson.csv` — the same rates in long form.
- `tables/replicates.csv.gz` — one row per dataset: seeds, four protocol p-values and rejections, diagnostics, and the observed importance vector.
- `tables/statistics.csv.gz` — observed and shuffled labeling statistics used by the rank calculation.
- `tables/diagnostics.csv` — median and interquartile range of the observed-labeling diagnostics.
- `tables/feature_summary.csv` — signed and absolute importance summaries by feature.
- `tables/design.csv` and `tables/design_check.csv` — theoretical design moments and the regenerated moment audit.
- `raw/sXX_rYYY.npz` — one checkpoint per setting and replicate. Each file stores the `(B+1) x 24` score matrix, the observed `tau`, the known `tau`, holdout propensity, and holdout pseudo-outcomes.
- `code/` — the DGP, CFPerm pipeline, native regression path, aggregation, and report scripts.

The four protocol tests are absolute SUM, MAX, calibrated SUM–MAX, and Q. `SIGNED_SUM` is recomputed from the saved importance matrix and is reported only as a supplementary column. It is not a protocol test.

## Reproduce the tables and the PDF

From this directory, with the package versions in `code/requirements.txt` plus matplotlib, reportlab, and Pillow:

```bash
python3 -m venv .venv
.venv/bin/pip install -r code/requirements.txt matplotlib reportlab pillow
.venv/bin/python code/aggregate_ab.py --raw . --out tables --require-complete
.venv/bin/python code/report_ab.py --tables tables --out results
```

`aggregate_ab.py` recomputes the four protocol p-values from the saved score matrix and checks them against the stored values. It also regenerates each dataset from the recorded seed and checks the stored truth on the reference features. It does not refit the forests.

To rerun one dataset with the native regression path:

```bash
.venv/bin/python code/native/build.py
PYTHONPATH=code .venv/bin/python -c "from run import run_one; from pathlib import Path; run_one(Path('rerun'), 'main', 0, 1, True)"
```

The main-stage fits used that native regression path. The propensity model is the sklearn random forest classifier.

## Seeds and failures

Seeds are `SeedSequence([20261221, 2, grid_id, rep])`, split into data, star, split, labels, fit, and inner streams. Row 0 of every score matrix is the observed labeling. All 22,500 checkpoints were present. No failed-fit records were found, and no dataset was dropped or replaced.
