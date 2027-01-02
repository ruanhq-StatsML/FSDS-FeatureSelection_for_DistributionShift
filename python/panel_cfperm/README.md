# CFPerm with panel dependence on generator-made temporally dependent data

Pipeline: source series -> time-series generator (synthcity / sdv / tsgm, plus a VAR(1) reference) -> panel `X`
(`N=12` units x `T=100` steps x `p<=8`) -> semi-synthetic `W, Y` with a known CATE support `S` ->
`cfperm_feature_pvals` (`CFPerm_vimp_alternative_withPanelDependence.py`, `cf_feature_importance`) -> power and localization
(`posthoc_fsds_subset_localization.py`).

| file | role |
|---|---|
| `make_source.py` | source windows `[M, T, p]`: `yfinance` (last 5 trading days of 1-min bars, 8 tickers, 5-bar rolling mean of log returns) or `tabular:<name>` (k-NN random walk through the rows of `real_data/tabular_datasets/df_<name>.csv`) |
| `gen_panels.py` | `--gen timevae/timegan/fflows` (synthcity), `sdv_par` (SDV `PARSynthesizer`), `tsgm_vae/tsgm_timegan` (tsgm), `var1`, `resample`; prints a fidelity check (lag-1 autocorrelation, mean abs cross-correlation vs the source) |
| `cfperm_panel_benchmark.py` | DGP + `--mode grid` (`product(GRID_STEP, isolation_size)`) + `--mode localize` |
| `summarize_cfperm_panel.py` | markdown tables and heatmaps |
| `utils_temporal.py`, `CFPerm_vimp_alternative_withPanelDependence.py`, `posthoc_fsds_subset_localization.py` | the user's modules (small fixes listed below) |
| `results/` | all CSVs, summaries, heatmaps used below |

synthcity, sdv and tsgm pull conflicting torch / tensorflow / pandas pins, so each ran in its own venv (`uv venv`) and
exchanged `.npz` files; the CFPerm side only needs numpy, pandas, scikit-learn and econml.

```bash
python make_source.py --source yfinance --out src.npz
python gen_panels.py --gen var1 --source src.npz --out panels.npz          # or timevae / sdv_par / tsgm_vae / tsgm_timegan
python cfperm_panel_benchmark.py --panels panels.npz --tag yf --out grid.csv --reps 2 --n_perm 20            # 11 x 11 grid
python cfperm_panel_benchmark.py --panels panels.npz --tag yf --out loc.csv --mode localize --delta 1.5
python summarize_cfperm_panel.py --grid grid.csv --out summary.md --png grid.png
```

## Data generating process

* Rows are flattened unit-major, so each unit is a contiguous chronological stretch and `TimeSeriesSplit` + `isolation_size` act on real time order.
* `W ~ Bern(0.5)`, `Y = 0.5 x_a + 0.5 sin(x_b) + W * tau_scale * tau(X) + e`, `tau = 0.8 x_s1 + 0.8 1[x_s2 > 0] + 0.6 tanh(x_s3)`;
  `S = {s1, s2, s3}` is drawn at random per replicate (for `p < 7` it shrinks to `p - 3`, at least 1).
* `e` is AR(1) within each unit with coefficient `phi = min(GRID_STEP / 100, 0.99)`.
* The grid is `product(GRID_STEP, isolation_size)`, both from `np.linspace(0, 100, 11)`. `isolation_size` is in rows (one unit = 100 rows).
  **Assumption:** the request did not say what `GRID_STEP` is; I took it as the outcome-noise persistence in percent. Any other
  axis can be swapped in `run_cell`.
* Localization experiment: the `S` features are shifted by `delta` in the second half of the rows, only where a separate feature `z_true` is above its 60th percentile.
  `df0` = first half, `df1` = second half, `z_cols = [z_true, z_null]`. `loc_ratio` is mean |SMD| inside the true region / outside
  (z-cut groups >= 3), for `z_true` and for the unrelated `z_null` (should be about 1).

## Fixes to the supplied code

* `CFPerm_vimp_alternative_withPanelDependence.py`: `importance_loco_r_risk` took `embargo_size` but `cfperm_feature_pvals` and `_crossfit_nuisances` pass / expect `isolation_size` (TypeError); `verbose` was undefined; the LOCO path used the never-predicted first TimeSeriesSplit block (nuisances 0 / clipped) as data, now dropped; added `nuisance_trees`.
* `posthoc_fsds_subset_localization.py`: removed the hard-coded local path, added `selected=` to feed in CFPerm's rejected features.
* Not used: `ood_vimp_wrapper` (the `fsds` selector). The supplied `OOD_vimp_wrapper_with_temporal_dependence.py` has a syntax error (`n1, p + 1 = df.shape`) and expects three return values from `permuCATE_vimp`, which the panel version returns one of (and it indexes `Y_tr[te_idx]` with full-length indices). `method="marginal"` is used instead.

## Results

Settings: `n_perm=20`, 100 causal-forest trees, 50 nuisance trees, `n=1200`, so these are small-Monte-Carlo numbers (2 reps per grid cell
at `tau_scale=1`, 1 rep at `tau_scale=0.3`). "power" is the CFPerm cross-threshold rule (`|rejected & S| / |S|`); `power_p05` uses `p < 0.05`;
`auc` is how well the raw importance ranks `S` above non-`S` features; `top_s_recall` is recall of `S` among the top-`|S|` features.

### 1. Generators: how temporally dependent is the output? (yfinance source, `results/generator_fidelity.csv`)

| generator | lag-1 autocorr (source 0.78) | mean abs cross-corr (source 0.31) | CFPerm at phi=0.5, iso=20 (4 panels): power / AUC |
|---|---|---|---|
| VAR(1) reference | 0.78 | 0.28 | 0.42 / 0.93 |
| synthcity `timevae` (80 iters, 150 windows) | 0.36 | 0.07 | 0.33 / 0.88 |
| sdv `PARSynthesizer` (100 epochs, 150 windows) | 0.15 | 0.05 | 0.33 / 1.00 |
| tsgm `timeGAN` (15 epochs) | 0.45 | 0.98 (features collapse onto one series) | 0.08 / 0.57 |
| tsgm `BetaVAE` conv (300 epochs, beta 0.05) | 0.00 (white noise, near-constant) | 0.75 | 0.00 / 0.00 |

With CPU-only budgets of a few minutes, the deep generators under-reproduce the source's serial dependence, and the two tsgm models
produce degenerate panels. Only the VAR(1) reference reproduces both the dependence and the cross-correlation, so the full grid was run on it.

### 2. Full 11 x 11 grid (VAR(1) panels fitted to the yfinance slice; `results/grid_yf_var1_tau*.png`, `*_summary.md`)

* Strong signal (`tau_scale=1`): the cross-threshold rule rejects exactly one feature (the linear one) in every one of the 121 cells, so power is flat at 1/3 with FDR 0 and no false positive anywhere.
  The ranking is informative: AUC 1.00 for `phi <= 0.3`, falling to 0.96 at `phi = 0.6` and 0.91 at `phi = 1.0` (top-`|S|` recall 0.73 at `phi = 1`).
  `isolation_size` has no visible effect (AUC 0.97-0.99 across all isolation values, within Monte-Carlo noise).
* Weak signal (`tau_scale=0.3`): power at the cross-threshold rule is 0.18 / 0.06 at `phi = 0 / 0.1` and 0 for `phi >= 0.2`; the ranking degrades to chance
  (AUC about 0.4-0.55, top-`|S|` recall about 0.33) for `phi >= 0.6`. The isolation grid shows no monotone trend (AUC 0.61 at 0, 0.64-0.72 elsewhere), and no cell has a false positive.
* Reading: serial dependence in the noise lowers power and ranking quality, but in this design `isolation_size` does not recover it. The probable reasons are that the
  nuisance fold boundaries sit inside only a few units, and that `W` is randomized, so leakage across a boundary has little to exploit. This needs more reps (the grid has 1-2 per cell) before concluding that isolation never helps.
* The rejection rule is the bottleneck, not the importance: normalized forest importances sum to 1, so under permuted `W` they spread over all features and
  the cross-threshold (95th percentile over features of each feature's 99th null quantile) sits near the second-ranked true feature.

### 3. Localization (`results/generators_yf_localization.csv`, `results/tabular_localization.csv`, `delta = 1.5`, `phi = 0.5`, `isolation = 20`)

* The `subset_localize` tables put the shift in the right place whenever the panel is non-degenerate: `loc_ratio_true` is 4-20 versus 0.8-1.8 for the unrelated cut, and the group with the largest |SMD| is inside the true region for 100% of selected features (VAR(1), timeVAE, PAR).
  `loc_ratio` values of ~1500 (tsgm timeGAN) are an artifact of nearly constant features outside the region, and NaN (tsgm VAE) means no usable groups.
* Feature selection feeding the localization: `marginal_top3` finds all 3 shifted `S` features on VAR(1) and PAR panels (recall 1.0) and 0.75 on timeVAE; CFPerm's rejected set is precise (precision 1.0 in every yfinance setting with a rejection) but small (recall 0.33-0.42), which is the same single-rejection effect as above.

### 4. The tabular datasets (`results/tabular_*.csv`; 3 reps each, one cell: `phi = 0.5`, `isolation = 20`)

Panels are either `resample` (k-NN-walk windows used as the panel, real marginals and structure) or `var1` (VAR(1) fitted to those windows).

| dataset (p used) | CFPerm power resample / var1 | AUC resample / var1 | marginal_top3 recall of S resample / var1 | CFPerm-selected recall resample / var1 |
|---|---|---|---|---|
| adult (8) | 0.33 / 0.33 | 0.53 / 0.96 | 0.33 / 0.67 | 0.33 / 0.33 |
| bank32nh (8) | 0.33 / 0.33 | 0.84 / 0.93 | 0.33 / 0.78 | 0.33 / 0.33 |
| cpu (8) | 0.33 / 0.33 | 0.78 / 0.89 | 0.33 / 0.67 | 0.56 / 0.33 |
| house16H (8) | 0.33 / 0.33 | 0.96 / 0.76 | 0.89 / 0.78 | 0.33 / 0.33 |
| kin (8) | 0.33 / 0.33 | 1.00 / 1.00 | 1.00 / 0.89 | 0.33 / 0.33 |
| pol (8) | 0.22 / 0.33 | 0.51 / 0.80 | 0.11 / 0.78 | 0.33 / 0.33 |
| elevators (4, \|S\|=1) | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| Ail (2, \|S\|=1) | 1.00 / 0.67 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |

* For `p = 8` datasets CFPerm again rejects one feature (power 0.33) with precision 1.0 and one false positive in total (house16H / var1). The ranking quality varies with the dataset: `kin` is recovered perfectly,
  while `adult` and `pol` under `resample` are near chance (AUC 0.51-0.53): their k-NN walks sit in small neighbourhoods (lag-1 autocorrelation 0.96-0.97), so a 12-unit panel has very few effectively independent points, and many features are discrete or constant within a window.
* `elevators` (p = 4) and `Ail` (p = 2, hence `z_true == z_null`) are degenerate for localization (selection of 3 from 4 features, identical cuts), so only their power numbers are meaningful.
* The tabular files have no time or treatment, so temporal dependence, `W` and `Y` are all synthetic here; they test how CFPerm behaves on real feature structure, not on real panels.

## Caveats

* All numbers are from small Monte-Carlo runs (see settings above); differences of a few hundredths between cells are noise.
* synthcity `timevae` and sdv `PAR` were trained far shorter than a production run (minutes on 4 CPU cores); better-trained generators may behave differently.
* CFPerm's permutation null permutes `W` i.i.d. (as in the supplied code comment), which matches this randomized design; with serially correlated treatment assignment that null would be mis-specified.
