# har: real X, injected concept drift

## sr0.25: 6 replicates

| method          |    AUC |   AUC_se |   precision |   decoy_share |   within_oracle_AUC |   within_se |   AUPRC |   AUPRC_se |   oracle_set_AUPRC |
|:----------------|-------:|---------:|------------:|--------------:|--------------------:|------------:|--------:|-----------:|-------------------:|
| permucate       | 0.5396 |   0.0196 |      0.0556 |           nan |              0.5252 |      0.037  |  0.0505 |     0.0101 |             0.3235 |
| sgshift_spec    | 0.5238 |   0.0314 |      0.0778 |           nan |              0.5457 |      0.0423 |  0.047  |     0.0087 |             0.3483 |
| sgshift_misspec | 0.4977 |   0.0308 |      0.0444 |           nan |              0.487  |      0.0284 |  0.0425 |     0.0068 |             0.3041 |
| sgshift_path    | 0.5025 |   0.0156 |      0.0333 |           nan |              0.4817 |      0.0287 |  0.0355 |     0.0028 |             0.2869 |
| zscore          | 0.5806 |   0.021  |      0.0778 |           nan |              0.579  |      0.0255 |  0.0664 |     0.0133 |             0.3822 |

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_path | all p AUC | +0.0371 | [-0.0442, +0.1185] | 3/6 |
| permucate - sgshift_path | oracle set AUC | +0.0435 | [-0.0961, +0.1830] | 3/6 |
| permucate - sgshift_path | all p AUPRC | +0.0151 | [-0.0063, +0.0365] | 5/6 |
| permucate - sgshift_path | oracle set AUPRC | +0.0367 | [-0.0386, +0.1120] | 4/6 |
| permucate - sgshift_spec | all p AUC | +0.0158 | [-0.0686, +0.1001] | 3/6 |
| permucate - sgshift_spec | oracle set AUC | -0.0205 | [-0.1376, +0.0966] | 2/6 |
| permucate - sgshift_spec | all p AUPRC | +0.0035 | [-0.0327, +0.0398] | 2/6 |
| permucate - sgshift_spec | oracle set AUPRC | -0.0247 | [-0.1566, +0.1072] | 2/6 |
| permucate - zscore | all p AUC | -0.0410 | [-0.1240, +0.0421] | 2/6 |
| permucate - zscore | oracle set AUC | -0.0538 | [-0.1690, +0.0613] | 2/6 |
| permucate - zscore | all p AUPRC | -0.0159 | [-0.0434, +0.0117] | 1/6 |
| permucate - zscore | oracle set AUPRC | -0.0587 | [-0.1513, +0.0339] | 1/6 |
| sgshift_path - zscore | all p AUC | -0.0781 | [-0.1377, -0.0186] | 1/6 |
| sgshift_path - zscore | oracle set AUC | -0.0973 | [-0.2154, +0.0208] | 1/6 |
| sgshift_path - zscore | all p AUPRC | -0.0309 | [-0.0604, -0.0015] | 0/6 |
| sgshift_path - zscore | oracle set AUPRC | -0.0954 | [-0.1993, +0.0085] | 0/6 |
| sgshift_path - sgshift_spec | all p AUC | -0.0214 | [-0.1083, +0.0655] | 3/6 |
| sgshift_path - sgshift_spec | oracle set AUC | -0.0640 | [-0.1969, +0.0690] | 2/6 |
| sgshift_path - sgshift_spec | all p AUPRC | -0.0116 | [-0.0316, +0.0085] | 2/6 |
| sgshift_path - sgshift_spec | oracle set AUPRC | -0.0614 | [-0.1423, +0.0195] | 1/6 |

## sr1: 6 replicates

| method          |    AUC |   AUC_se |   precision |   decoy_share |   within_oracle_AUC |   within_se |   AUPRC |   AUPRC_se |   oracle_set_AUPRC |
|:----------------|-------:|---------:|------------:|--------------:|--------------------:|------------:|--------:|-----------:|-------------------:|
| permucate       | 0.5519 |   0.0189 |      0.0889 |           nan |              0.5358 |      0.0199 |  0.0794 |     0.0142 |             0.3374 |
| sgshift_spec    | 0.5338 |   0.0245 |      0.1    |           nan |              0.5493 |      0.0403 |  0.0645 |     0.0174 |             0.3742 |
| sgshift_misspec | 0.5452 |   0.0403 |      0.0889 |           nan |              0.534  |      0.0431 |  0.0674 |     0.0167 |             0.3635 |
| sgshift_path    | 0.5447 |   0.0174 |      0.1    |           nan |              0.5305 |      0.0241 |  0.06   |     0.0123 |             0.3246 |
| zscore          | 0.582  |   0.0298 |      0.0778 |           nan |              0.5783 |      0.0331 |  0.0878 |     0.02   |             0.3844 |

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_path | all p AUC | +0.0072 | [-0.0758, +0.0902] | 3/6 |
| permucate - sgshift_path | oracle set AUC | +0.0053 | [-0.0940, +0.1046] | 4/6 |
| permucate - sgshift_path | all p AUPRC | +0.0194 | [-0.0134, +0.0521] | 4/6 |
| permucate - sgshift_path | oracle set AUPRC | +0.0128 | [-0.0296, +0.0553] | 4/6 |
| permucate - sgshift_spec | all p AUC | +0.0181 | [-0.0545, +0.0906] | 3/6 |
| permucate - sgshift_spec | oracle set AUC | -0.0135 | [-0.1316, +0.1046] | 2/6 |
| permucate - sgshift_spec | all p AUPRC | +0.0149 | [-0.0250, +0.0548] | 4/6 |
| permucate - sgshift_spec | oracle set AUPRC | -0.0368 | [-0.1459, +0.0723] | 3/6 |
| permucate - zscore | all p AUC | -0.0301 | [-0.1382, +0.0780] | 2/6 |
| permucate - zscore | oracle set AUC | -0.0425 | [-0.1442, +0.0593] | 2/6 |
| permucate - zscore | all p AUPRC | -0.0084 | [-0.0482, +0.0314] | 2/6 |
| permucate - zscore | oracle set AUPRC | -0.0470 | [-0.1603, +0.0664] | 2/6 |
| sgshift_path - zscore | all p AUC | -0.0373 | [-0.1114, +0.0368] | 1/6 |
| sgshift_path - zscore | oracle set AUC | -0.0478 | [-0.1641, +0.0685] | 2/6 |
| sgshift_path - zscore | all p AUPRC | -0.0278 | [-0.0642, +0.0087] | 1/6 |
| sgshift_path - zscore | oracle set AUPRC | -0.0598 | [-0.1752, +0.0556] | 3/6 |
| sgshift_path - sgshift_spec | all p AUC | +0.0109 | [-0.0434, +0.0651] | 4/6 |
| sgshift_path - sgshift_spec | oracle set AUC | -0.0188 | [-0.1150, +0.0775] | 2/6 |
| sgshift_path - sgshift_spec | all p AUPRC | -0.0045 | [-0.0231, +0.0142] | 3/6 |
| sgshift_path - sgshift_spec | oracle set AUPRC | -0.0496 | [-0.1383, +0.0390] | 2/6 |
