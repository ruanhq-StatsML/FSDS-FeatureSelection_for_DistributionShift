# isolet: real X, injected concept drift

## sr0.25: 6 replicates

| method          |    AUC |   AUC_se |   precision |   decoy_share |   within_oracle_AUC |   within_se |   AUPRC |   AUPRC_se |   oracle_set_AUPRC |
|:----------------|-------:|---------:|------------:|--------------:|--------------------:|------------:|--------:|-----------:|-------------------:|
| permucate       | 0.5227 |   0.0444 |      0.0667 |           nan |              0.5255 |      0.0528 |  0.055  |     0.0102 |             0.3496 |
| sgshift_spec    | 0.4941 |   0.0233 |      0.0222 |           nan |              0.4953 |      0.0342 |  0.0305 |     0.004  |             0.2926 |
| sgshift_misspec | 0.5157 |   0.0106 |      0.0333 |           nan |              0.5229 |      0.0194 |  0.0313 |     0.0037 |             0.2798 |
| sgshift_path    | 0.562  |   0.0229 |      0.0444 |           nan |              0.5752 |      0.0242 |  0.0421 |     0.006  |             0.346  |
| zscore          | 0.6062 |   0.0359 |      0.0889 |           nan |              0.6051 |      0.0411 |  0.092  |     0.0287 |             0.4208 |

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_path | all p AUC | -0.0392 | [-0.1793, +0.1009] | 3/6 |
| permucate - sgshift_path | oracle set AUC | -0.0498 | [-0.2112, +0.1117] | 3/6 |
| permucate - sgshift_path | all p AUPRC | +0.0128 | [-0.0215, +0.0472] | 3/6 |
| permucate - sgshift_path | oracle set AUPRC | +0.0036 | [-0.1147, +0.1219] | 4/6 |
| permucate - sgshift_spec | all p AUC | +0.0286 | [-0.0967, +0.1539] | 3/6 |
| permucate - sgshift_spec | oracle set AUC | +0.0302 | [-0.1219, +0.1823] | 5/6 |
| permucate - sgshift_spec | all p AUPRC | +0.0244 | [-0.0036, +0.0525] | 4/6 |
| permucate - sgshift_spec | oracle set AUPRC | +0.0570 | [-0.0781, +0.1922] | 5/6 |
| permucate - zscore | all p AUC | -0.0835 | [-0.2306, +0.0636] | 1/6 |
| permucate - zscore | oracle set AUC | -0.0796 | [-0.2599, +0.1007] | 2/6 |
| permucate - zscore | all p AUPRC | -0.0370 | [-0.0983, +0.0243] | 1/6 |
| permucate - zscore | oracle set AUPRC | -0.0712 | [-0.2024, +0.0600] | 2/6 |
| sgshift_path - zscore | all p AUC | -0.0442 | [-0.1455, +0.0570] | 3/6 |
| sgshift_path - zscore | oracle set AUC | -0.0298 | [-0.1417, +0.0821] | 3/6 |
| sgshift_path - zscore | all p AUPRC | -0.0499 | [-0.1342, +0.0345] | 2/6 |
| sgshift_path - zscore | oracle set AUPRC | -0.0748 | [-0.1754, +0.0258] | 1/6 |
| sgshift_path - sgshift_spec | all p AUC | +0.0678 | [+0.0304, +0.1053] | 5/6 |
| sgshift_path - sgshift_spec | oracle set AUC | +0.0800 | [+0.0185, +0.1414] | 5/6 |
| sgshift_path - sgshift_spec | all p AUPRC | +0.0116 | [-0.0081, +0.0312] | 5/6 |
| sgshift_path - sgshift_spec | oracle set AUPRC | +0.0534 | [-0.0556, +0.1624] | 4/6 |

## sr1: 6 replicates

| method          |    AUC |   AUC_se |   precision |   decoy_share |   within_oracle_AUC |   within_se |   AUPRC |   AUPRC_se |   oracle_set_AUPRC |
|:----------------|-------:|---------:|------------:|--------------:|--------------------:|------------:|--------:|-----------:|-------------------:|
| permucate       | 0.5645 |   0.0198 |      0.0889 |           nan |              0.5671 |      0.0263 |  0.0917 |     0.031  |             0.4121 |
| sgshift_spec    | 0.598  |   0.0354 |      0.1222 |           nan |              0.6046 |      0.0265 |  0.0928 |     0.0227 |             0.4123 |
| sgshift_misspec | 0.6077 |   0.0426 |      0.1333 |           nan |              0.601  |      0.0388 |  0.1031 |     0.0246 |             0.4426 |
| sgshift_path    | 0.6178 |   0.0295 |      0.1667 |           nan |              0.6297 |      0.0342 |  0.1083 |     0.0318 |             0.4594 |
| zscore          | 0.6281 |   0.0398 |      0.1667 |           nan |              0.6155 |      0.0485 |  0.1316 |     0.0324 |             0.4443 |

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_path | all p AUC | -0.0533 | [-0.1378, +0.0313] | 2/6 |
| permucate - sgshift_path | oracle set AUC | -0.0626 | [-0.1571, +0.0319] | 1/6 |
| permucate - sgshift_path | all p AUPRC | -0.0166 | [-0.0837, +0.0505] | 2/6 |
| permucate - sgshift_path | oracle set AUPRC | -0.0472 | [-0.1414, +0.0470] | 2/6 |
| permucate - sgshift_spec | all p AUC | -0.0335 | [-0.1465, +0.0795] | 1/6 |
| permucate - sgshift_spec | oracle set AUC | -0.0374 | [-0.1299, +0.0550] | 2/6 |
| permucate - sgshift_spec | all p AUPRC | -0.0012 | [-0.0772, +0.0749] | 3/6 |
| permucate - sgshift_spec | oracle set AUPRC | -0.0001 | [-0.1666, +0.1664] | 4/6 |
| permucate - zscore | all p AUC | -0.0636 | [-0.1603, +0.0331] | 1/6 |
| permucate - zscore | oracle set AUC | -0.0483 | [-0.1600, +0.0634] | 1/6 |
| permucate - zscore | all p AUPRC | -0.0399 | [-0.0874, +0.0076] | 1/6 |
| permucate - zscore | oracle set AUPRC | -0.0322 | [-0.1086, +0.0443] | 2/6 |
| sgshift_path - zscore | all p AUC | -0.0103 | [-0.1177, +0.0970] | 2/6 |
| sgshift_path - zscore | oracle set AUC | +0.0143 | [-0.1218, +0.1503] | 2/6 |
| sgshift_path - zscore | all p AUPRC | -0.0233 | [-0.0535, +0.0068] | 1/6 |
| sgshift_path - zscore | oracle set AUPRC | +0.0150 | [-0.1329, +0.1629] | 3/6 |
| sgshift_path - sgshift_spec | all p AUC | +0.0197 | [-0.0475, +0.0870] | 3/6 |
| sgshift_path - sgshift_spec | oracle set AUC | +0.0251 | [-0.0747, +0.1250] | 3/6 |
| sgshift_path - sgshift_spec | all p AUPRC | +0.0154 | [-0.0466, +0.0774] | 2/6 |
| sgshift_path - sgshift_spec | oracle set AUPRC | +0.0471 | [-0.1466, +0.2408] | 4/6 |
