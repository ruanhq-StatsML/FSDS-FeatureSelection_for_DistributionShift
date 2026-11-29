# Paired attribution comparison (p=15000, n=750, 38 drifting alphas)

## ar1_sr0.25: 15 replicates

| method          |    AUC |   AUC_se |   precision |   decoy_share |   within_oracle_AUC |   within_se |   AUPRC |   AUPRC_se |   oracle_set_AUPRC |
|:----------------|-------:|---------:|------------:|--------------:|--------------------:|------------:|--------:|-----------:|-------------------:|
| permucate       | 0.5018 |   0.0122 |      0.0053 |           nan |              0.5003 |      0.0127 |  0.0039 |     0.0006 |             0.0912 |
| sgshift_spec    | 0.7451 |   0.0119 |      0.3018 |           nan |              0.7457 |      0.0122 |  0.2462 |     0.0196 |             0.4967 |
| sgshift_misspec | 0.6359 |   0.01   |      0.1772 |           nan |              0.6356 |      0.01   |  0.1281 |     0.013  |             0.3072 |
| sgshift_path    | 0.7407 |   0.0125 |      0.3316 |           nan |              0.7412 |      0.0126 |  0.2696 |     0.0187 |             0.5063 |
| zscore          | 0.6307 |   0.0109 |      0.0211 |           nan |              0.6302 |      0.0117 |  0.0107 |     0.0021 |             0.1655 |

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_path | all p AUC | -0.2389 | [-0.2786, -0.1993] | 0/15 |
| permucate - sgshift_path | oracle set AUC | -0.2409 | [-0.2808, -0.2010] | 0/15 |
| permucate - sgshift_path | all p AUPRC | -0.2657 | [-0.3064, -0.2249] | 0/15 |
| permucate - sgshift_path | oracle set AUPRC | -0.4151 | [-0.4703, -0.3599] | 0/15 |
| permucate - sgshift_spec | all p AUC | -0.2433 | [-0.2814, -0.2051] | 0/15 |
| permucate - sgshift_spec | oracle set AUC | -0.2454 | [-0.2838, -0.2070] | 0/15 |
| permucate - sgshift_spec | all p AUPRC | -0.2423 | [-0.2849, -0.1997] | 0/15 |
| permucate - sgshift_spec | oracle set AUPRC | -0.4055 | [-0.4679, -0.3431] | 0/15 |
| permucate - zscore | all p AUC | -0.1289 | [-0.1676, -0.0902] | 1/15 |
| permucate - zscore | oracle set AUC | -0.1300 | [-0.1689, -0.0910] | 1/15 |
| permucate - zscore | all p AUPRC | -0.0067 | [-0.0111, -0.0023] | 1/15 |
| permucate - zscore | oracle set AUPRC | -0.0744 | [-0.0964, -0.0523] | 0/15 |
| sgshift_path - zscore | all p AUC | +0.1100 | [+0.0768, +0.1432] | 14/15 |
| sgshift_path - zscore | oracle set AUC | +0.1109 | [+0.0806, +0.1413] | 14/15 |
| sgshift_path - zscore | all p AUPRC | +0.2589 | [+0.2171, +0.3007] | 15/15 |
| sgshift_path - zscore | oracle set AUPRC | +0.3407 | [+0.2875, +0.3939] | 15/15 |
| sgshift_path - sgshift_spec | all p AUC | -0.0043 | [-0.0103, +0.0016] | 7/15 |
| sgshift_path - sgshift_spec | oracle set AUC | -0.0045 | [-0.0109, +0.0018] | 5/15 |
| sgshift_path - sgshift_spec | all p AUPRC | +0.0233 | [-0.0006, +0.0473] | 9/15 |
| sgshift_path - sgshift_spec | oracle set AUPRC | +0.0096 | [-0.0070, +0.0262] | 9/15 |

## ar1_sr1: 15 replicates

| method          |    AUC |   AUC_se |   precision |   decoy_share |   within_oracle_AUC |   within_se |   AUPRC |   AUPRC_se |   oracle_set_AUPRC |
|:----------------|-------:|---------:|------------:|--------------:|--------------------:|------------:|--------:|-----------:|-------------------:|
| permucate       | 0.5145 |   0.0077 |      0.007  |           nan |              0.5167 |      0.0082 |  0.0056 |     0.0018 |             0.0989 |
| sgshift_spec    | 0.7744 |   0.0116 |      0.4544 |           nan |              0.7739 |      0.012  |  0.4361 |     0.0242 |             0.5726 |
| sgshift_misspec | 0.7444 |   0.0111 |      0.3684 |           nan |              0.7444 |      0.0108 |  0.354  |     0.019  |             0.514  |
| sgshift_path    | 0.7708 |   0.0111 |      0.4509 |           nan |              0.7706 |      0.0111 |  0.4377 |     0.0231 |             0.5735 |
| zscore          | 0.8011 |   0.0096 |      0.1158 |           nan |              0.8004 |      0.0103 |  0.0682 |     0.008  |             0.4028 |

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_path | all p AUC | -0.2563 | [-0.2882, -0.2244] | 0/15 |
| permucate - sgshift_path | oracle set AUC | -0.2539 | [-0.2874, -0.2204] | 0/15 |
| permucate - sgshift_path | all p AUPRC | -0.4321 | [-0.4825, -0.3818] | 0/15 |
| permucate - sgshift_path | oracle set AUPRC | -0.4746 | [-0.5214, -0.4279] | 0/15 |
| permucate - sgshift_spec | all p AUC | -0.2599 | [-0.2937, -0.2260] | 0/15 |
| permucate - sgshift_spec | oracle set AUC | -0.2571 | [-0.2928, -0.2215] | 0/15 |
| permucate - sgshift_spec | all p AUPRC | -0.4305 | [-0.4833, -0.3776] | 0/15 |
| permucate - sgshift_spec | oracle set AUPRC | -0.4737 | [-0.5251, -0.4223] | 0/15 |
| permucate - zscore | all p AUC | -0.2866 | [-0.3128, -0.2604] | 0/15 |
| permucate - zscore | oracle set AUC | -0.2837 | [-0.3111, -0.2563] | 0/15 |
| permucate - zscore | all p AUPRC | -0.0626 | [-0.0795, -0.0458] | 0/15 |
| permucate - zscore | oracle set AUPRC | -0.3039 | [-0.3421, -0.2657] | 0/15 |
| sgshift_path - zscore | all p AUC | -0.0303 | [-0.0634, +0.0028] | 5/15 |
| sgshift_path - zscore | oracle set AUC | -0.0298 | [-0.0616, +0.0020] | 5/15 |
| sgshift_path - zscore | all p AUPRC | +0.3695 | [+0.3180, +0.4211] | 15/15 |
| sgshift_path - zscore | oracle set AUPRC | +0.1707 | [+0.1056, +0.2358] | 13/15 |
| sgshift_path - sgshift_spec | all p AUC | -0.0036 | [-0.0116, +0.0045] | 8/15 |
| sgshift_path - sgshift_spec | oracle set AUC | -0.0032 | [-0.0128, +0.0063] | 9/15 |
| sgshift_path - sgshift_spec | all p AUPRC | +0.0017 | [-0.0111, +0.0144] | 8/15 |
| sgshift_path - sgshift_spec | oracle set AUPRC | +0.0009 | [-0.0120, +0.0139] | 9/15 |
