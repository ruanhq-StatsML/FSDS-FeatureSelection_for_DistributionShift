# bioresponse: real X, injected concept drift

## sr0.25: 6 replicates

| method          |    AUC |   AUC_se |   precision |   decoy_share |   within_oracle_AUC |   within_se |   AUPRC |   AUPRC_se |   oracle_set_AUPRC |
|:----------------|-------:|---------:|------------:|--------------:|--------------------:|------------:|--------:|-----------:|-------------------:|
| permucate       | 0.5703 |   0.0338 |      0.0111 |           nan |              0.5643 |      0.0276 |  0.0155 |     0.0019 |             0.1388 |
| sgshift_spec    | 0.5641 |   0.0213 |      0.0222 |           nan |              0.5584 |      0.0185 |  0.02   |     0.0044 |             0.131  |
| sgshift_misspec | 0.5588 |   0.0354 |      0.0222 |           nan |              0.5678 |      0.0399 |  0.0212 |     0.0065 |             0.1488 |
| sgshift_path    | 0.5661 |   0.0237 |      0.0444 |           nan |              0.5655 |      0.0275 |  0.0232 |     0.005  |             0.1677 |
| zscore          | 0.5656 |   0.0296 |      0.0556 |           nan |              0.5567 |      0.0329 |  0.0433 |     0.0087 |             0.192  |

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_path | all p AUC | +0.0042 | [-0.0560, +0.0645] | 4/6 |
| permucate - sgshift_path | oracle set AUC | -0.0012 | [-0.0626, +0.0602] | 2/6 |
| permucate - sgshift_path | all p AUPRC | -0.0077 | [-0.0193, +0.0038] | 3/6 |
| permucate - sgshift_path | oracle set AUPRC | -0.0290 | [-0.0723, +0.0144] | 1/6 |
| permucate - sgshift_spec | all p AUC | +0.0062 | [-0.0643, +0.0767] | 4/6 |
| permucate - sgshift_spec | oracle set AUC | +0.0059 | [-0.0614, +0.0732] | 3/6 |
| permucate - sgshift_spec | all p AUPRC | -0.0046 | [-0.0165, +0.0073] | 3/6 |
| permucate - sgshift_spec | oracle set AUPRC | +0.0077 | [-0.0333, +0.0488] | 3/6 |
| permucate - zscore | all p AUC | +0.0048 | [-0.1525, +0.1620] | 3/6 |
| permucate - zscore | oracle set AUC | +0.0077 | [-0.1429, +0.1582] | 4/6 |
| permucate - zscore | all p AUPRC | -0.0278 | [-0.0497, -0.0059] | 0/6 |
| permucate - zscore | oracle set AUPRC | -0.0533 | [-0.1057, -0.0008] | 0/6 |
| sgshift_path - zscore | all p AUC | +0.0005 | [-0.1170, +0.1181] | 3/6 |
| sgshift_path - zscore | oracle set AUC | +0.0089 | [-0.1255, +0.1432] | 4/6 |
| sgshift_path - zscore | all p AUPRC | -0.0201 | [-0.0420, +0.0018] | 1/6 |
| sgshift_path - zscore | oracle set AUPRC | -0.0243 | [-0.1092, +0.0606] | 3/6 |
| sgshift_path - sgshift_spec | all p AUC | +0.0020 | [-0.0148, +0.0188] | 4/6 |
| sgshift_path - sgshift_spec | oracle set AUC | +0.0071 | [-0.0243, +0.0385] | 3/6 |
| sgshift_path - sgshift_spec | all p AUPRC | +0.0032 | [-0.0063, +0.0127] | 4/6 |
| sgshift_path - sgshift_spec | oracle set AUPRC | +0.0367 | [-0.0193, +0.0927] | 5/6 |

## sr1: 6 replicates

| method          |    AUC |   AUC_se |   precision |   decoy_share |   within_oracle_AUC |   within_se |   AUPRC |   AUPRC_se |   oracle_set_AUPRC |
|:----------------|-------:|---------:|------------:|--------------:|--------------------:|------------:|--------:|-----------:|-------------------:|
| permucate       | 0.5763 |   0.0124 |      0.0778 |           nan |              0.5763 |      0.0139 |  0.0824 |     0.0172 |             0.2104 |
| sgshift_spec    | 0.6418 |   0.0341 |      0.1333 |           nan |              0.6396 |      0.033  |  0.0987 |     0.0313 |             0.2782 |
| sgshift_misspec | 0.6373 |   0.0418 |      0.1778 |           nan |              0.6411 |      0.0452 |  0.1343 |     0.0413 |             0.2985 |
| sgshift_path    | 0.6531 |   0.0209 |      0.1667 |           nan |              0.6549 |      0.0212 |  0.1187 |     0.0382 |             0.3399 |
| zscore          | 0.65   |   0.0237 |      0.1444 |           nan |              0.6428 |      0.0289 |  0.1345 |     0.0277 |             0.2862 |

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_path | all p AUC | -0.0768 | [-0.1319, -0.0217] | 0/6 |
| permucate - sgshift_path | oracle set AUC | -0.0786 | [-0.1392, -0.0180] | 0/6 |
| permucate - sgshift_path | all p AUPRC | -0.0363 | [-0.1018, +0.0292] | 2/6 |
| permucate - sgshift_path | oracle set AUPRC | -0.1296 | [-0.1836, -0.0755] | 0/6 |
| permucate - sgshift_spec | all p AUC | -0.0654 | [-0.1559, +0.0250] | 1/6 |
| permucate - sgshift_spec | oracle set AUC | -0.0633 | [-0.1585, +0.0319] | 2/6 |
| permucate - sgshift_spec | all p AUPRC | -0.0164 | [-0.0635, +0.0308] | 2/6 |
| permucate - sgshift_spec | oracle set AUPRC | -0.0678 | [-0.1370, +0.0014] | 1/6 |
| permucate - zscore | all p AUC | -0.0736 | [-0.1322, -0.0151] | 0/6 |
| permucate - zscore | oracle set AUC | -0.0665 | [-0.1342, +0.0012] | 1/6 |
| permucate - zscore | all p AUPRC | -0.0521 | [-0.0982, -0.0061] | 1/6 |
| permucate - zscore | oracle set AUPRC | -0.0759 | [-0.1541, +0.0024] | 1/6 |
| sgshift_path - zscore | all p AUC | +0.0032 | [-0.0886, +0.0949] | 4/6 |
| sgshift_path - zscore | oracle set AUC | +0.0121 | [-0.0947, +0.1189] | 4/6 |
| sgshift_path - zscore | all p AUPRC | -0.0158 | [-0.0723, +0.0406] | 3/6 |
| sgshift_path - zscore | oracle set AUPRC | +0.0537 | [-0.0336, +0.1410] | 4/6 |
| sgshift_path - sgshift_spec | all p AUC | +0.0113 | [-0.0459, +0.0686] | 3/6 |
| sgshift_path - sgshift_spec | oracle set AUC | +0.0153 | [-0.0415, +0.0721] | 3/6 |
| sgshift_path - sgshift_spec | all p AUPRC | +0.0200 | [-0.0038, +0.0437] | 5/6 |
| sgshift_path - sgshift_spec | oracle set AUPRC | +0.0618 | [-0.0000, +0.1236] | 5/6 |
