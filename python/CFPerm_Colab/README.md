# CFPerm A/B Monte Carlo, rounds 141-250

This directory is the uploaded Colab package for the 45-setting CFPerm A/B experiment, plus a round-range runner so several machines can split Monte Carlo replicates.

Protocol, unchanged from the uploaded scripts:

- Stage `main`, master seed `20261221`, `n_perm=999`, `alpha=0.05`
- 45 settings: N0, A1-A5 and B1-B6 at the published strength grids
- One checkpoint per `(grid_id, rep)`: `raw/sXX_rYYY.npz`

```bash
python3 -m venv .venv
.venv/bin/pip install -r code/requirements.txt
.venv/bin/python run_rounds.py --first 141 --last 152 --out runs/r141_152 --jobs 4
.venv/bin/python summarize_rounds.py --raw runs/r141_152 --first 141 --last 152 --out runs/summary_141_152
```

Original split in `plan.json` remains server 1-50, local 51-100, Kaggle 101-120, Colab 121-140. Rounds 141-250 are the extension requested for this cloud run.
