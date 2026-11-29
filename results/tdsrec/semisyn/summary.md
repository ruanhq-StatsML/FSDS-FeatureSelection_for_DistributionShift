# TDSRec semi-synthetic (real X, injected concept drift)

## tds_sr0.25: 12 replicates

| method          |    AUC |   AUC_se |   precision |   decoy_share |   within_oracle_AUC |   within_se |   AUPRC |   AUPRC_se |   oracle_set_AUPRC |
|:----------------|-------:|---------:|------------:|--------------:|--------------------:|------------:|--------:|-----------:|-------------------:|
| permucate       | 0.5407 |   0.0209 |      0.1429 |        0.0536 |              0.5438 |      0.016  |  0.1469 |     0.0177 |             0.3299 |
| sgshift_spec    | 0.6381 |   0.0203 |      0.2202 |        0.0536 |              0.6443 |      0.0246 |  0.1806 |     0.0233 |             0.4259 |
| sgshift_misspec | 0.6232 |   0.0144 |      0.1964 |        0.0476 |              0.6312 |      0.0169 |  0.1698 |     0.0264 |             0.3864 |
| sgshift_path    | 0.6068 |   0.0136 |      0.2024 |        0.0417 |              0.611  |      0.0162 |  0.1496 |     0.0235 |             0.3483 |
| zscore          | 0.662  |   0.0167 |      0.1548 |        0.0833 |              0.6619 |      0.0167 |  0.1417 |     0.0138 |             0.3784 |

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_path | all p AUC | -0.0661 | [-0.1171, -0.0151] | 3/12 |
| permucate - sgshift_path | oracle set AUC | -0.0673 | [-0.1086, -0.0260] | 2/12 |
| permucate - sgshift_path | all p AUPRC | -0.0027 | [-0.0653, +0.0599] | 7/12 |
| permucate - sgshift_path | oracle set AUPRC | -0.0184 | [-0.0834, +0.0466] | 4/12 |
| permucate - sgshift_spec | all p AUC | -0.0974 | [-0.1598, -0.0349] | 2/12 |
| permucate - sgshift_spec | oracle set AUC | -0.1006 | [-0.1710, -0.0302] | 2/12 |
| permucate - sgshift_spec | all p AUPRC | -0.0337 | [-0.0931, +0.0258] | 3/12 |
| permucate - sgshift_spec | oracle set AUPRC | -0.0960 | [-0.1798, -0.0121] | 3/12 |
| permucate - zscore | all p AUC | -0.1212 | [-0.1669, -0.0756] | 0/12 |
| permucate - zscore | oracle set AUC | -0.1181 | [-0.1553, -0.0809] | 0/12 |
| permucate - zscore | all p AUPRC | +0.0052 | [-0.0281, +0.0384] | 6/12 |
| permucate - zscore | oracle set AUPRC | -0.0485 | [-0.0989, +0.0019] | 4/12 |
| sgshift_path - zscore | all p AUC | -0.0551 | [-0.1007, -0.0095] | 3/12 |
| sgshift_path - zscore | oracle set AUC | -0.0508 | [-0.0981, -0.0036] | 3/12 |
| sgshift_path - zscore | all p AUPRC | +0.0079 | [-0.0407, +0.0564] | 7/12 |
| sgshift_path - zscore | oracle set AUPRC | -0.0301 | [-0.0840, +0.0238] | 4/12 |
| sgshift_path - sgshift_spec | all p AUC | -0.0313 | [-0.0808, +0.0182] | 4/12 |
| sgshift_path - sgshift_spec | oracle set AUC | -0.0333 | [-0.0935, +0.0268] | 5/12 |
| sgshift_path - sgshift_spec | all p AUPRC | -0.0310 | [-0.0481, -0.0138] | 1/12 |
| sgshift_path - sgshift_spec | oracle set AUPRC | -0.0776 | [-0.1494, -0.0058] | 2/12 |

## tds_sr1: 12 replicates

| method          |    AUC |   AUC_se |   precision |   decoy_share |   within_oracle_AUC |   within_se |   AUPRC |   AUPRC_se |   oracle_set_AUPRC |
|:----------------|-------:|---------:|------------:|--------------:|--------------------:|------------:|--------:|-----------:|-------------------:|
| permucate       | 0.6168 |   0.0252 |      0.2202 |        0.0476 |              0.6274 |      0.0247 |  0.2413 |     0.027  |             0.4346 |
| sgshift_spec    | 0.7041 |   0.0142 |      0.3214 |        0.0417 |              0.7063 |      0.0149 |  0.2686 |     0.0248 |             0.5032 |
| sgshift_misspec | 0.6948 |   0.0186 |      0.3214 |        0.0476 |              0.6961 |      0.0196 |  0.2701 |     0.0277 |             0.5102 |
| sgshift_path    | 0.6805 |   0.015  |      0.2857 |        0.0357 |              0.6885 |      0.0163 |  0.2208 |     0.0235 |             0.46   |
| zscore          | 0.6747 |   0.0161 |      0.1488 |        0.0833 |              0.6734 |      0.0157 |  0.1601 |     0.015  |             0.3945 |

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_path | all p AUC | -0.0637 | [-0.1237, -0.0037] | 3/12 |
| permucate - sgshift_path | oracle set AUC | -0.0611 | [-0.1266, +0.0045] | 2/12 |
| permucate - sgshift_path | all p AUPRC | +0.0205 | [-0.0381, +0.0791] | 7/12 |
| permucate - sgshift_path | oracle set AUPRC | -0.0254 | [-0.1056, +0.0547] | 3/12 |
| permucate - sgshift_spec | all p AUC | -0.0872 | [-0.1521, -0.0223] | 3/12 |
| permucate - sgshift_spec | oracle set AUC | -0.0789 | [-0.1497, -0.0082] | 3/12 |
| permucate - sgshift_spec | all p AUPRC | -0.0273 | [-0.0879, +0.0333] | 6/12 |
| permucate - sgshift_spec | oracle set AUPRC | -0.0686 | [-0.1423, +0.0051] | 3/12 |
| permucate - zscore | all p AUC | -0.0579 | [-0.1231, +0.0073] | 4/12 |
| permucate - zscore | oracle set AUC | -0.0459 | [-0.1079, +0.0160] | 3/12 |
| permucate - zscore | all p AUPRC | +0.0811 | [+0.0188, +0.1435] | 9/12 |
| permucate - zscore | oracle set AUPRC | +0.0401 | [-0.0241, +0.1044] | 7/12 |
| sgshift_path - zscore | all p AUC | +0.0058 | [-0.0337, +0.0453] | 8/12 |
| sgshift_path - zscore | oracle set AUC | +0.0151 | [-0.0245, +0.0548] | 7/12 |
| sgshift_path - zscore | all p AUPRC | +0.0606 | [+0.0228, +0.0984] | 11/12 |
| sgshift_path - zscore | oracle set AUPRC | +0.0656 | [+0.0281, +0.1030] | 10/12 |
| sgshift_path - sgshift_spec | all p AUC | -0.0236 | [-0.0471, +0.0000] | 4/12 |
| sgshift_path - sgshift_spec | oracle set AUC | -0.0179 | [-0.0492, +0.0135] | 5/12 |
| sgshift_path - sgshift_spec | all p AUPRC | -0.0478 | [-0.0872, -0.0085] | 3/12 |
| sgshift_path - sgshift_spec | oracle set AUPRC | -0.0432 | [-0.1011, +0.0147] | 3/12 |
