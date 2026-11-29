# Paired attribution comparison (p=15000, n=750, 38 drifting alphas, 15 replicates)

## clean_sr1: 15 replicates

| method          |   AUC |   AUC_se |   precision |   decoy_share |   within_oracle_AUC |   within_se |
|:----------------|------:|---------:|------------:|--------------:|--------------------:|------------:|
| permucate       | 0.5   |    0.013 |       0.005 |           nan |               0.492 |       0.013 |
| sgshift_spec    | 0.535 |    0.006 |       0.028 |           nan |               0.534 |       0.006 |
| sgshift_misspec | 0.523 |    0.005 |       0.026 |           nan |               0.523 |       0.005 |
| sgshift_path    | 0.538 |    0.005 |       0.033 |           nan |               0.539 |       0.005 |
| zscore          | 0.621 |    0.016 |       0.06  |           nan |               0.62  |       0.017 |

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_path | all p AUC | -0.038 | [-0.068, -0.008] | 5/15 |
| permucate - sgshift_path | oracle set AUC | -0.047 | [-0.075, -0.018] | 3/15 |
| permucate - sgshift_spec | all p AUC | -0.035 | [-0.067, -0.002] | 5/15 |
| permucate - sgshift_spec | oracle set AUC | -0.043 | [-0.074, -0.012] | 4/15 |
| permucate - zscore | all p AUC | -0.121 | [-0.165, -0.077] | 1/15 |
| permucate - zscore | oracle set AUC | -0.128 | [-0.173, -0.082] | 1/15 |
| sgshift_path - zscore | all p AUC | -0.083 | [-0.113, -0.052] | 2/15 |
| sgshift_path - zscore | oracle set AUC | -0.081 | [-0.114, -0.048] | 2/15 |
| sgshift_path - sgshift_spec | all p AUC | +0.003 | [-0.003, +0.010] | 9/15 |
| sgshift_path - sgshift_spec | oracle set AUC | +0.004 | [-0.003, +0.011] | 8/15 |

## messy_sr0.25: 15 replicates

| method          |   AUC |   AUC_se |   precision |   decoy_share |   within_oracle_AUC |   within_se |
|:----------------|------:|---------:|------------:|--------------:|--------------------:|------------:|
| permucate       | 0.52  |    0.012 |       0.002 |         0.118 |               0.525 |       0.013 |
| sgshift_spec    | 0.506 |    0.004 |       0.011 |         0.161 |               0.506 |       0.004 |
| sgshift_misspec | 0.5   |    0.002 |       0.007 |         0.358 |               0.499 |       0.002 |
| sgshift_path    | 0.513 |    0.004 |       0.012 |         0.1   |               0.511 |       0.004 |
| zscore          | 0.556 |    0.014 |       0.012 |         0.095 |               0.558 |       0.014 |

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_path | all p AUC | +0.008 | [-0.020, +0.035] | 7/15 |
| permucate - sgshift_path | oracle set AUC | +0.013 | [-0.016, +0.043] | 10/15 |
| permucate - sgshift_spec | all p AUC | +0.014 | [-0.016, +0.044] | 8/15 |
| permucate - sgshift_spec | oracle set AUC | +0.019 | [-0.014, +0.052] | 9/15 |
| permucate - zscore | all p AUC | -0.036 | [-0.075, +0.003] | 4/15 |
| permucate - zscore | oracle set AUC | -0.033 | [-0.075, +0.008] | 5/15 |
| sgshift_path - zscore | all p AUC | -0.044 | [-0.074, -0.013] | 3/15 |
| sgshift_path - zscore | oracle set AUC | -0.047 | [-0.075, -0.018] | 3/15 |
| sgshift_path - sgshift_spec | all p AUC | +0.006 | [-0.000, +0.012] | 10/15 |
| sgshift_path - sgshift_spec | oracle set AUC | +0.006 | [-0.003, +0.014] | 11/15 |
