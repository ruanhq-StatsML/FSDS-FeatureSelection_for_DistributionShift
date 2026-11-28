# mnist: real X, injected concept drift

## sr0.25: 6 replicates

| method          |    AUC |   AUC_se |   precision |   decoy_share |   within_oracle_AUC |   within_se |   AUPRC |   AUPRC_se |   oracle_set_AUPRC |
|:----------------|-------:|---------:|------------:|--------------:|--------------------:|------------:|--------:|-----------:|-------------------:|
| permucate       | 0.5484 |   0.0197 |      0.0778 |           nan |              0.5433 |      0.0254 |  0.0467 |     0.0082 |             0.2915 |
| sgshift_spec    | 0.5275 |   0.0203 |      0.1111 |           nan |              0.5315 |      0.0261 |  0.0577 |     0.0137 |             0.3103 |
| sgshift_misspec | 0.5458 |   0.0227 |      0.0778 |           nan |              0.5344 |      0.0237 |  0.0554 |     0.0115 |             0.2984 |
| sgshift_path    | 0.5456 |   0.0215 |      0.1    |           nan |              0.5581 |      0.0222 |  0.0599 |     0.0084 |             0.3126 |
| zscore          | 0.5866 |   0.0138 |      0.1111 |           nan |              0.6067 |      0.0149 |  0.0883 |     0.0114 |             0.4182 |

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_path | all p AUC | +0.0028 | [-0.0830, +0.0886] | 2/6 |
| permucate - sgshift_path | oracle set AUC | -0.0149 | [-0.1036, +0.0738] | 3/6 |
| permucate - sgshift_path | all p AUPRC | -0.0133 | [-0.0517, +0.0252] | 2/6 |
| permucate - sgshift_path | oracle set AUPRC | -0.0211 | [-0.0760, +0.0338] | 2/6 |
| permucate - sgshift_spec | all p AUC | +0.0209 | [-0.0479, +0.0898] | 4/6 |
| permucate - sgshift_spec | oracle set AUC | +0.0117 | [-0.0926, +0.1160] | 4/6 |
| permucate - sgshift_spec | all p AUPRC | -0.0111 | [-0.0586, +0.0365] | 2/6 |
| permucate - sgshift_spec | oracle set AUPRC | -0.0188 | [-0.1124, +0.0749] | 3/6 |
| permucate - zscore | all p AUC | -0.0382 | [-0.1089, +0.0325] | 2/6 |
| permucate - zscore | oracle set AUC | -0.0635 | [-0.1353, +0.0083] | 1/6 |
| permucate - zscore | all p AUPRC | -0.0416 | [-0.0855, +0.0022] | 1/6 |
| permucate - zscore | oracle set AUPRC | -0.1267 | [-0.1863, -0.0670] | 0/6 |
| sgshift_path - zscore | all p AUC | -0.0410 | [-0.0787, -0.0033] | 1/6 |
| sgshift_path - zscore | oracle set AUC | -0.0486 | [-0.0805, -0.0167] | 0/6 |
| sgshift_path - zscore | all p AUPRC | -0.0283 | [-0.0554, -0.0013] | 1/6 |
| sgshift_path - zscore | oracle set AUPRC | -0.1056 | [-0.1463, -0.0649] | 0/6 |
| sgshift_path - sgshift_spec | all p AUC | +0.0181 | [-0.0470, +0.0833] | 4/6 |
| sgshift_path - sgshift_spec | oracle set AUC | +0.0266 | [-0.0590, +0.1122] | 4/6 |
| sgshift_path - sgshift_spec | all p AUPRC | +0.0022 | [-0.0284, +0.0328] | 3/6 |
| sgshift_path - sgshift_spec | oracle set AUPRC | +0.0023 | [-0.0837, +0.0883] | 3/6 |

## sr1: 6 replicates

| method          |    AUC |   AUC_se |   precision |   decoy_share |   within_oracle_AUC |   within_se |   AUPRC |   AUPRC_se |   oracle_set_AUPRC |
|:----------------|-------:|---------:|------------:|--------------:|--------------------:|------------:|--------:|-----------:|-------------------:|
| permucate       | 0.5828 |   0.034  |      0.1333 |           nan |              0.5865 |      0.0199 |  0.0873 |     0.016  |             0.3903 |
| sgshift_spec    | 0.5784 |   0.026  |      0.2222 |           nan |              0.5872 |      0.0289 |  0.1468 |     0.025  |             0.464  |
| sgshift_misspec | 0.6164 |   0.024  |      0.2667 |           nan |              0.6064 |      0.0253 |  0.1992 |     0.0373 |             0.4636 |
| sgshift_path    | 0.654  |   0.0327 |      0.2556 |           nan |              0.6571 |      0.0368 |  0.163  |     0.0204 |             0.4692 |
| zscore          | 0.6381 |   0.0238 |      0.2111 |           nan |              0.656  |      0.0262 |  0.1669 |     0.009  |             0.5019 |

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_path | all p AUC | -0.0712 | [-0.1808, +0.0384] | 2/6 |
| permucate - sgshift_path | oracle set AUC | -0.0706 | [-0.1567, +0.0155] | 1/6 |
| permucate - sgshift_path | all p AUPRC | -0.0757 | [-0.1408, -0.0106] | 0/6 |
| permucate - sgshift_path | oracle set AUPRC | -0.0789 | [-0.1918, +0.0340] | 2/6 |
| permucate - sgshift_spec | all p AUC | +0.0044 | [-0.0818, +0.0906] | 3/6 |
| permucate - sgshift_spec | oracle set AUC | -0.0007 | [-0.0534, +0.0520] | 4/6 |
| permucate - sgshift_spec | all p AUPRC | -0.0594 | [-0.1298, +0.0110] | 1/6 |
| permucate - sgshift_spec | oracle set AUPRC | -0.0737 | [-0.1968, +0.0494] | 2/6 |
| permucate - zscore | all p AUC | -0.0553 | [-0.1510, +0.0405] | 2/6 |
| permucate - zscore | oracle set AUC | -0.0694 | [-0.1358, -0.0031] | 0/6 |
| permucate - zscore | all p AUPRC | -0.0796 | [-0.1260, -0.0333] | 0/6 |
| permucate - zscore | oracle set AUPRC | -0.1116 | [-0.1888, -0.0344] | 0/6 |
| sgshift_path - zscore | all p AUC | +0.0159 | [-0.0231, +0.0550] | 3/6 |
| sgshift_path - zscore | oracle set AUC | +0.0012 | [-0.0416, +0.0440] | 3/6 |
| sgshift_path - zscore | all p AUPRC | -0.0039 | [-0.0596, +0.0518] | 3/6 |
| sgshift_path - zscore | oracle set AUPRC | -0.0327 | [-0.1149, +0.0495] | 3/6 |
| sgshift_path - sgshift_spec | all p AUC | +0.0756 | [+0.0486, +0.1026] | 6/6 |
| sgshift_path - sgshift_spec | oracle set AUC | +0.0699 | [+0.0261, +0.1138] | 5/6 |
| sgshift_path - sgshift_spec | all p AUPRC | +0.0162 | [-0.0309, +0.0633] | 4/6 |
| sgshift_path - sgshift_spec | oracle set AUPRC | +0.0052 | [-0.0397, +0.0501] | 4/6 |
