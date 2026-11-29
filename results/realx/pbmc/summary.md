# pbmc: real X, injected concept drift

## sr0.25: 6 replicates

| method          |    AUC |   AUC_se |   precision |   decoy_share |   within_oracle_AUC |   within_se |   AUPRC |   AUPRC_se |   oracle_set_AUPRC |
|:----------------|-------:|---------:|------------:|--------------:|--------------------:|------------:|--------:|-----------:|-------------------:|
| permucate       | 0.5137 |   0.0207 |      0.0556 |           nan |              0.5142 |      0.0196 |  0.0453 |     0.0134 |             0.1066 |
| sgshift_spec    | 0.6362 |   0.0312 |      0.1222 |           nan |              0.6362 |      0.0311 |  0.0819 |     0.0212 |             0.2133 |
| sgshift_misspec | 0.5439 |   0.0073 |      0.0556 |           nan |              0.544  |      0.0077 |  0.0346 |     0.013  |             0.11   |
| sgshift_path    | 0.6383 |   0.0239 |      0.1667 |           nan |              0.6382 |      0.0253 |  0.0889 |     0.0254 |             0.239  |
| zscore          | 0.6298 |   0.0134 |      0.1111 |           nan |              0.6338 |      0.0111 |  0.0831 |     0.0128 |             0.1763 |

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_path | all p AUC | -0.1246 | [-0.2344, -0.0147] | 0/6 |
| permucate - sgshift_path | oracle set AUC | -0.1240 | [-0.2324, -0.0155] | 0/6 |
| permucate - sgshift_path | all p AUPRC | -0.0436 | [-0.1128, +0.0255] | 1/6 |
| permucate - sgshift_path | oracle set AUPRC | -0.1324 | [-0.2868, +0.0220] | 1/6 |
| permucate - sgshift_spec | all p AUC | -0.1225 | [-0.2459, +0.0008] | 0/6 |
| permucate - sgshift_spec | oracle set AUC | -0.1220 | [-0.2434, -0.0006] | 0/6 |
| permucate - sgshift_spec | all p AUPRC | -0.0366 | [-0.1001, +0.0270] | 2/6 |
| permucate - sgshift_spec | oracle set AUPRC | -0.1066 | [-0.2434, +0.0301] | 1/6 |
| permucate - zscore | all p AUC | -0.1161 | [-0.1786, -0.0537] | 0/6 |
| permucate - zscore | oracle set AUC | -0.1196 | [-0.1755, -0.0638] | 0/6 |
| permucate - zscore | all p AUPRC | -0.0378 | [-0.0700, -0.0056] | 0/6 |
| permucate - zscore | oracle set AUPRC | -0.0697 | [-0.1287, -0.0107] | 0/6 |
| sgshift_path - zscore | all p AUC | +0.0084 | [-0.0493, +0.0662] | 4/6 |
| sgshift_path - zscore | oracle set AUC | +0.0043 | [-0.0595, +0.0682] | 3/6 |
| sgshift_path - zscore | all p AUPRC | +0.0058 | [-0.0807, +0.0923] | 2/6 |
| sgshift_path - zscore | oracle set AUPRC | +0.0627 | [-0.0848, +0.2102] | 3/6 |
| sgshift_path - sgshift_spec | all p AUC | +0.0020 | [-0.0474, +0.0515] | 3/6 |
| sgshift_path - sgshift_spec | oracle set AUC | +0.0020 | [-0.0453, +0.0493] | 3/6 |
| sgshift_path - sgshift_spec | all p AUPRC | +0.0071 | [-0.0273, +0.0414] | 2/6 |
| sgshift_path - sgshift_spec | oracle set AUPRC | +0.0258 | [-0.0868, +0.1384] | 3/6 |

## sr1: 6 replicates

| method          |    AUC |   AUC_se |   precision |   decoy_share |   within_oracle_AUC |   within_se |   AUPRC |   AUPRC_se |   oracle_set_AUPRC |
|:----------------|-------:|---------:|------------:|--------------:|--------------------:|------------:|--------:|-----------:|-------------------:|
| permucate       | 0.5531 |   0.0144 |      0.1444 |           nan |              0.5576 |      0.0132 |  0.1328 |     0.0195 |             0.1921 |
| sgshift_spec    | 0.6404 |   0.0213 |      0.1222 |           nan |              0.6412 |      0.0221 |  0.09   |     0.0131 |             0.2036 |
| sgshift_misspec | 0.6349 |   0.0243 |      0.2    |           nan |              0.6352 |      0.024  |  0.1728 |     0.0402 |             0.2783 |
| sgshift_path    | 0.6579 |   0.0212 |      0.1667 |           nan |              0.6569 |      0.0215 |  0.1081 |     0.0168 |             0.2774 |
| zscore          | 0.7191 |   0.0165 |      0.2111 |           nan |              0.724  |      0.0157 |  0.1815 |     0.0307 |             0.311  |

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_path | all p AUC | -0.1048 | [-0.1874, -0.0221] | 1/6 |
| permucate - sgshift_path | oracle set AUC | -0.0993 | [-0.1770, -0.0216] | 0/6 |
| permucate - sgshift_path | all p AUPRC | +0.0247 | [-0.0357, +0.0850] | 4/6 |
| permucate - sgshift_path | oracle set AUPRC | -0.0853 | [-0.1753, +0.0048] | 1/6 |
| permucate - sgshift_spec | all p AUC | -0.0873 | [-0.1695, -0.0051] | 1/6 |
| permucate - sgshift_spec | oracle set AUC | -0.0835 | [-0.1633, -0.0038] | 1/6 |
| permucate - sgshift_spec | all p AUPRC | +0.0428 | [-0.0131, +0.0987] | 4/6 |
| permucate - sgshift_spec | oracle set AUPRC | -0.0115 | [-0.0858, +0.0628] | 3/6 |
| permucate - zscore | all p AUC | -0.1660 | [-0.2291, -0.1028] | 0/6 |
| permucate - zscore | oracle set AUC | -0.1664 | [-0.2129, -0.1199] | 0/6 |
| permucate - zscore | all p AUPRC | -0.0487 | [-0.1117, +0.0142] | 0/6 |
| permucate - zscore | oracle set AUPRC | -0.1189 | [-0.2034, -0.0343] | 0/6 |
| sgshift_path - zscore | all p AUC | -0.0612 | [-0.1074, -0.0150] | 1/6 |
| sgshift_path - zscore | oracle set AUC | -0.0671 | [-0.1225, -0.0117] | 1/6 |
| sgshift_path - zscore | all p AUPRC | -0.0734 | [-0.1292, -0.0176] | 0/6 |
| sgshift_path - zscore | oracle set AUPRC | -0.0336 | [-0.1268, +0.0596] | 2/6 |
| sgshift_path - sgshift_spec | all p AUC | +0.0175 | [-0.0361, +0.0711] | 3/6 |
| sgshift_path - sgshift_spec | oracle set AUC | +0.0157 | [-0.0367, +0.0681] | 3/6 |
| sgshift_path - sgshift_spec | all p AUPRC | +0.0181 | [+0.0015, +0.0348] | 6/6 |
| sgshift_path - sgshift_spec | oracle set AUPRC | +0.0738 | [+0.0047, +0.1428] | 6/6 |
