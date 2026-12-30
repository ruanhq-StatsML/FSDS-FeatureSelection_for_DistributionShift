# Conditional-shift reference arm

This directory keeps the original regression estimand separate from the changed-X grid. A run contains 91 changes and one no-change marker, with 30 seeds each, 500 reference and 500 target observations and 20 independent standard Gaussian predictors. Seeds 8126000–8126029 are paired across alternatives within this arm only. Nominal SNR is the variance of the shift in the conditional mean divided by the unit error variance. Reproduction uses Python 3.12, NumPy 2.3.5, SciPy 1.17, pandas 2.2, scikit-learn 1.8, joblib and g++.

## Run

From this directory execute the following in a fresh unpacking.

    python -Bu run.py

Each row of concept_seeds.csv.gz has one seed, case, SNR and method. The means and per-setting Monte Carlo standard errors of F1 are in concept_summary.csv. The seed files in cache can be recreated and the script skips finished seeds. Compiled libraries for X-only controls are built locally.

To reproduce the optional validation against both original archives, specify their absolute paths.

    python -Bu verify.py /path/to/Direct_Regression_Replay.zip /path/to/Nonlinear_Shifts_Replay.zip

## Construction

The base response is the sum of the first five predictors divided by √5, plus independent unit Gaussian noise. Only target responses receive √SNR times a function of X1, X2, X3. The predictor draws, Gaussian noise and batch membership are fixed within each seed. A common grid of 10 raised to the powers −5 through +1 extends all mechanisms. Each feature ranking uses the same 20 coordinates. Support is used to evaluate the rankings.

- Linear, quadratic, pairwise interaction, mixed and gated changes come from Direct_Regression_Replay.zip. The last two use empirical centering and scaling on the target as in the archived simulation.
- Triple product, additive H3 and three frequencies each of sine and cosine come from Nonlinear_Shifts_Replay.zip. With the preceding three analytic mechanisms they have population unit shift variance before scaling. Empirical energy is the observed average squared perturbation among target rows.
- The data generator checks all overlapping ratios against the two archives. The zero_marker tracks chance selection of the designated first three coordinates when no change has occurred.

## Estimators

FSDS-PO fits the original continuous Ridge branch from SGShift_Ridge_Replay.zip, with two stratified outer folds, regularized logistic propensity, RidgeCV nuisance fits and 25 conditional residual permutations per variable per fold. The final estimator is Ridge with α equal to 0.2 or 5000 or the original RidgeCV grid. The nuisance regressions use the outer training split for training pseudo-outcomes as in the archived code. Importance is the signed increase in held-out squared error. Truth is excluded from training and diagnostics are disabled by passing a zero array.

Gap and correction each have two Ridge penalties, 0.2 and 5000, across seven fixed bases for every mechanism. Gap subtracts the source coefficient vector from the target vector. Correction trains a raw Ridge 0.2 on source observations and regresses target residuals on the specified basis. The seven bases are raw, squares, degree2, H3_add, Fourier, degree3 and union. The last four are taken from the nonlinear replay, with gaps extended to all bases. Fourier and union use frequencies 1 and 3. Each term contributes squared coefficient energy to all parent variables. These expansions are mechanism-informed benchmarks. Picking a winner after inspecting each mechanism gives optimistic results.

X_only_marker contains 14 domain-only methods, including the original RF-OOB, HSIC1 and HSICmed. Since X is fixed across all 92 contrasts within a seed, each method is evaluated once per seed. Those rows are negative controls for changing only the response relationship. The X-only ranking would be identical at every SNR. Its top-three recovery has expectation 3/20 under exchangeability.

F1@3 is top-three recovery with ties broken using a seed-specific common order. Fractional credit at tied cutoffs is reported separately. AUC compares active to inactive features. Neither marker constitutes an alarm calibration or test of global power. There are 31 response-based rankings per seed and contrast, plus 14 X-only controls per seed, for 85,980 unique rows.

## Numerical audit

verification.txt records maximum absolute discrepancies for seed 8126000. The direct regression and nonlinear checks compare slope-derived scores for 5 shared intensities plus zero against archived arrays. The FSDS check runs the unfiltered Ridge module and compares 7 representative cases against the selected branches. The comparison uses the same permutation streams restricted to 20 features and 30 seeds.
