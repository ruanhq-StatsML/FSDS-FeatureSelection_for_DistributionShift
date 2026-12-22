# SHAP monitor for the PO-risk pseudo-outcome regression

Code: `python/porisk_shap.py`, validation: `python/run_porisk_shap_monitor.py`
(`results/porisk_shap/`). All nuisances and tau are random forests.

## What it does

The DR pseudo-outcome regression `tau_hat(X) ~ E[phi | X]` is the per-sample OOD
(shift) score. `explain_po_regression(X, Y, W, ...)` explains and audits it:

- TreeSHAP of `tau_hat`: per-sample attribution of the OOD score (`explain_sample`) and
  global mean |SHAP| per feature. Also TreeSHAP of the domain classifier `pi_hat`
  (the covariate-shift score behind the density ratio).
- Label-permutation null: refit tau on permuted pseudo-outcomes (19 times), and call a
  feature significant only if it beats the largest null importance over all features
  and permutations (family-wise error 1/20 under exchangeability).
- Health fields: PO R^2, exact SHAP additivity error, rank stability across two forests,
  agreement with PermuCATE, agreement with the `pi_hat` explanation, drift vs a
  previous checkpoint.
- `status`: `ok` (PO R^2 > 0), `weak` (R^2 <= 0 but some feature clears the null),
  `noise` (R^2 <= 0 and nothing clears the null, so the SHAP values explain noise and
  must not drive selection).

RLVR hook: `run_rlvr.py --arm porisk --shap_monitor` logs `shap` and `shap_seconds` at every
refresh (excluded from the reported training wall time).

## Validation (same seeds/data as the RF PO-risk benchmark, 3 reps)

Selection F1 of the SHAP ranking vs PermuCATE and the RF domain classifier on identical runs:

| scenario | runs | SHAP | PermuCATE | RF domain |
|---|---|---|---|---|
| synthetic (4 DGPs) | 12 | 0.972 | 0.951 | 0.639 |
| tabular (7 datasets x 3 shifts) | 63 | 0.753 | 0.757 | 0.409 |

- SHAP matches PermuCATE's selection quality at about 9 s per run (monitor with 19 null refits).
- The null-calibrated significant set has precision 1.0 on the synthetic DGPs and 0.79-0.86
  on tabular, with recall 0.46-1.0.
- SHAP additivity error is below 1e-14 everywhere. Rank stability across forests is 0.82-0.96.
- Null controls (no shift, 10 reps each): `ok` never fires (0/20). `null_concept` is `noise` 10/10,
  `null_covariate` is `noise` 7/10 and `weak` 3/10, so the permutation null is somewhat
  anti-conservative there (pseudo-outcome residuals are heteroscedastic in X, so permuting phi is
  not an exact null). Treat `weak` as a caution flag, not a detection.
- 3/63 tabular shift runs are `noise` (all linear shift).

In the RLVR smoke test on ARC-E -> ARC-C, PO R^2 is about -0.07 and the monitor reports
`noise`/`weak`, matching the earlier finding that the pseudo-outcome correction never activates there.
