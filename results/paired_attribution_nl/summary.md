# Paired attribution comparison (p=15000, n=750, 38 drifting alphas)

## nl_sr0.25: 15 replicates

| method          |    AUC |   AUC_se |   precision |   decoy_share |   within_oracle_AUC |   within_se |   AUPRC |   AUPRC_se |   oracle_set_AUPRC |
|:----------------|-------:|---------:|------------:|--------------:|--------------------:|------------:|--------:|-----------:|-------------------:|
| permucate       | 0.5047 |   0.0117 |      0.0035 |           nan |              0.5046 |      0.0121 |  0.003  |     0.0002 |             0.0857 |
| sgshift_spec    | 0.4985 |   0.0054 |      0      |           nan |              0.498  |      0.0064 |  0.0027 |     0.0001 |             0.0804 |
| sgshift_misspec | 0.5012 |   0.0025 |      0.0053 |           nan |              0.5013 |      0.0023 |  0.0029 |     0.0002 |             0.0829 |
| sgshift_path    | 0.499  |   0.0043 |      0.0018 |           nan |              0.4996 |      0.0043 |  0.0027 |     0.0001 |             0.0802 |
| zscore          | 0.5136 |   0.0139 |      0.0018 |           nan |              0.519  |      0.0135 |  0.003  |     0.0001 |             0.0897 |

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_path | all p AUC | +0.0057 | [-0.0220, +0.0335] | 8/15 |
| permucate - sgshift_path | oracle set AUC | +0.0049 | [-0.0221, +0.0320] | 8/15 |
| permucate - sgshift_path | all p AUPRC | +0.0003 | [-0.0001, +0.0006] | 10/15 |
| permucate - sgshift_path | oracle set AUPRC | +0.0056 | [-0.0028, +0.0140] | 11/15 |
| permucate - sgshift_spec | all p AUC | +0.0062 | [-0.0275, +0.0400] | 6/15 |
| permucate - sgshift_spec | oracle set AUC | +0.0065 | [-0.0291, +0.0421] | 6/15 |
| permucate - sgshift_spec | all p AUPRC | +0.0003 | [-0.0001, +0.0007] | 9/15 |
| permucate - sgshift_spec | oracle set AUPRC | +0.0054 | [-0.0039, +0.0147] | 10/15 |
| permucate - zscore | all p AUC | -0.0089 | [-0.0427, +0.0249] | 8/15 |
| permucate - zscore | oracle set AUC | -0.0144 | [-0.0462, +0.0174] | 6/15 |
| permucate - zscore | all p AUPRC | -0.0000 | [-0.0004, +0.0004] | 8/15 |
| permucate - zscore | oracle set AUPRC | -0.0040 | [-0.0123, +0.0044] | 7/15 |
| sgshift_path - zscore | all p AUC | -0.0146 | [-0.0445, +0.0152] | 5/15 |
| sgshift_path - zscore | oracle set AUC | -0.0193 | [-0.0469, +0.0082] | 5/15 |
| sgshift_path - zscore | all p AUPRC | -0.0003 | [-0.0006, +0.0000] | 4/15 |
| sgshift_path - zscore | oracle set AUPRC | -0.0095 | [-0.0174, -0.0017] | 4/15 |
| sgshift_path - sgshift_spec | all p AUC | +0.0005 | [-0.0095, +0.0105] | 8/15 |
| sgshift_path - sgshift_spec | oracle set AUC | +0.0016 | [-0.0111, +0.0143] | 6/15 |
| sgshift_path - sgshift_spec | all p AUPRC | +0.0000 | [-0.0001, +0.0001] | 8/15 |
| sgshift_path - sgshift_spec | oracle set AUPRC | -0.0002 | [-0.0049, +0.0045] | 9/15 |

## nl_sr1: 15 replicates

| method          |    AUC |   AUC_se |   precision |   decoy_share |   within_oracle_AUC |   within_se |   AUPRC |   AUPRC_se |   oracle_set_AUPRC |
|:----------------|-------:|---------:|------------:|--------------:|--------------------:|------------:|--------:|-----------:|-------------------:|
| permucate       | 0.4968 |   0.0118 |      0.0053 |           nan |              0.4934 |      0.0121 |  0.0043 |     0.001  |             0.0881 |
| sgshift_spec    | 0.5047 |   0.0054 |      0.0035 |           nan |              0.5068 |      0.0054 |  0.0032 |     0.0004 |             0.0854 |
| sgshift_misspec | 0.5018 |   0.0028 |      0.0035 |           nan |              0.5011 |      0.0027 |  0.0029 |     0.0002 |             0.0817 |
| sgshift_path    | 0.5041 |   0.0055 |      0.0018 |           nan |              0.5018 |      0.0053 |  0.0032 |     0.0004 |             0.0831 |
| zscore          | 0.542  |   0.0151 |      0.007  |           nan |              0.5477 |      0.0154 |  0.0038 |     0.0002 |             0.1094 |

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_path | all p AUC | -0.0073 | [-0.0295, +0.0148] | 8/15 |
| permucate - sgshift_path | oracle set AUC | -0.0084 | [-0.0318, +0.0150] | 7/15 |
| permucate - sgshift_path | all p AUPRC | +0.0011 | [-0.0013, +0.0036] | 8/15 |
| permucate - sgshift_path | oracle set AUPRC | +0.0050 | [-0.0056, +0.0156] | 8/15 |
| permucate - sgshift_spec | all p AUC | -0.0079 | [-0.0289, +0.0131] | 7/15 |
| permucate - sgshift_spec | oracle set AUC | -0.0134 | [-0.0363, +0.0095] | 7/15 |
| permucate - sgshift_spec | all p AUPRC | +0.0011 | [-0.0014, +0.0036] | 8/15 |
| permucate - sgshift_spec | oracle set AUPRC | +0.0027 | [-0.0071, +0.0125] | 9/15 |
| permucate - zscore | all p AUC | -0.0452 | [-0.0784, -0.0120] | 3/15 |
| permucate - zscore | oracle set AUC | -0.0542 | [-0.0907, -0.0177] | 1/15 |
| permucate - zscore | all p AUPRC | +0.0005 | [-0.0015, +0.0025] | 4/15 |
| permucate - zscore | oracle set AUPRC | -0.0213 | [-0.0291, -0.0135] | 0/15 |
| sgshift_path - zscore | all p AUC | -0.0379 | [-0.0709, -0.0049] | 3/15 |
| sgshift_path - zscore | oracle set AUC | -0.0458 | [-0.0777, -0.0139] | 3/15 |
| sgshift_path - zscore | all p AUPRC | -0.0007 | [-0.0018, +0.0004] | 2/15 |
| sgshift_path - zscore | oracle set AUPRC | -0.0263 | [-0.0404, -0.0122] | 1/15 |
| sgshift_path - sgshift_spec | all p AUC | -0.0006 | [-0.0079, +0.0067] | 9/15 |
| sgshift_path - sgshift_spec | oracle set AUC | -0.0050 | [-0.0118, +0.0018] | 5/15 |
| sgshift_path - sgshift_spec | all p AUPRC | -0.0000 | [-0.0002, +0.0001] | 5/15 |
| sgshift_path - sgshift_spec | oracle set AUPRC | -0.0023 | [-0.0088, +0.0041] | 6/15 |

## nl_sr4: 15 replicates

| method          |    AUC |   AUC_se |   precision |   decoy_share |   within_oracle_AUC |   within_se |   AUPRC |   AUPRC_se |   oracle_set_AUPRC |
|:----------------|-------:|---------:|------------:|--------------:|--------------------:|------------:|--------:|-----------:|-------------------:|
| permucate       | 0.5119 |   0.0133 |      0.0263 |           nan |              0.5052 |      0.0144 |  0.0093 |     0.0025 |             0.1148 |
| sgshift_spec    | 0.5297 |   0.006  |      0.007  |           nan |              0.532  |      0.0055 |  0.0054 |     0.0018 |             0.1029 |
| sgshift_misspec | 0.5201 |   0.0048 |      0.0105 |           nan |              0.5192 |      0.0049 |  0.0049 |     0.0012 |             0.0974 |
| sgshift_path    | 0.532  |   0.0061 |      0.0123 |           nan |              0.5318 |      0.0063 |  0.0052 |     0.0009 |             0.1062 |
| zscore          | 0.5919 |   0.018  |      0.0263 |           nan |              0.5959 |      0.0182 |  0.0116 |     0.0017 |             0.1819 |

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_path | all p AUC | -0.0201 | [-0.0508, +0.0106] | 6/15 |
| permucate - sgshift_path | oracle set AUC | -0.0266 | [-0.0606, +0.0074] | 5/15 |
| permucate - sgshift_path | all p AUPRC | +0.0041 | [-0.0016, +0.0097] | 10/15 |
| permucate - sgshift_path | oracle set AUPRC | +0.0086 | [-0.0160, +0.0332] | 8/15 |
| permucate - sgshift_spec | all p AUC | -0.0178 | [-0.0515, +0.0159] | 6/15 |
| permucate - sgshift_spec | oracle set AUC | -0.0268 | [-0.0624, +0.0087] | 6/15 |
| permucate - sgshift_spec | all p AUPRC | +0.0038 | [-0.0028, +0.0105] | 10/15 |
| permucate - sgshift_spec | oracle set AUPRC | +0.0118 | [-0.0090, +0.0327] | 9/15 |
| permucate - zscore | all p AUC | -0.0799 | [-0.1327, -0.0271] | 3/15 |
| permucate - zscore | oracle set AUC | -0.0908 | [-0.1459, -0.0356] | 3/15 |
| permucate - zscore | all p AUPRC | -0.0024 | [-0.0089, +0.0041] | 4/15 |
| permucate - zscore | oracle set AUPRC | -0.0672 | [-0.1015, -0.0328] | 2/15 |
| sgshift_path - zscore | all p AUC | -0.0599 | [-0.0962, -0.0235] | 4/15 |
| sgshift_path - zscore | oracle set AUC | -0.0642 | [-0.1004, -0.0279] | 2/15 |
| sgshift_path - zscore | all p AUPRC | -0.0064 | [-0.0112, -0.0017] | 2/15 |
| sgshift_path - zscore | oracle set AUPRC | -0.0757 | [-0.1018, -0.0497] | 1/15 |
| sgshift_path - sgshift_spec | all p AUC | +0.0023 | [-0.0066, +0.0112] | 11/15 |
| sgshift_path - sgshift_spec | oracle set AUC | -0.0002 | [-0.0100, +0.0095] | 6/15 |
| sgshift_path - sgshift_spec | all p AUPRC | -0.0002 | [-0.0029, +0.0025] | 10/15 |
| sgshift_path - sgshift_spec | oracle set AUPRC | +0.0032 | [-0.0085, +0.0150] | 7/15 |
