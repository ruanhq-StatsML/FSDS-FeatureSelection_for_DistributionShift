# Paired attribution comparison (p=15000, n=750, 38 drifting alphas)

## clean_sr1: 15 replicates

| method          |    AUC |   AUC_se |   precision |   decoy_share |   within_oracle_AUC |   within_se |   AUPRC |   AUPRC_se |   oracle_set_AUPRC |
|:----------------|-------:|---------:|------------:|--------------:|--------------------:|------------:|--------:|-----------:|-------------------:|
| permucate       | 0.5027 |   0.0137 |      0.0053 |           nan |              0.4941 |      0.0137 |  0.0034 |     0.0003 |             0.0926 |
| sgshift_spec    | 0.535  |   0.0059 |      0.0281 |           nan |              0.5345 |      0.0056 |  0.0105 |     0.0027 |             0.1182 |
| sgshift_misspec | 0.5228 |   0.0046 |      0.0263 |           nan |              0.5226 |      0.0046 |  0.0104 |     0.0037 |             0.1038 |
| sgshift_path    | 0.5384 |   0.0046 |      0.0333 |           nan |              0.5386 |      0.0046 |  0.012  |     0.003  |             0.1256 |
| zscore          | 0.6213 |   0.0159 |      0.0596 |           nan |              0.6196 |      0.0169 |  0.0372 |     0.0064 |             0.2056 |

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_path | all p AUC | -0.0357 | [-0.0669, -0.0045] | 5/15 |
| permucate - sgshift_path | oracle set AUC | -0.0445 | [-0.0740, -0.0149] | 5/15 |
| permucate - sgshift_path | all p AUPRC | -0.0086 | [-0.0152, -0.0019] | 2/15 |
| permucate - sgshift_path | oracle set AUPRC | -0.0330 | [-0.0468, -0.0192] | 1/15 |
| permucate - sgshift_spec | all p AUC | -0.0323 | [-0.0659, +0.0013] | 5/15 |
| permucate - sgshift_spec | oracle set AUC | -0.0404 | [-0.0726, -0.0083] | 4/15 |
| permucate - sgshift_spec | all p AUPRC | -0.0071 | [-0.0129, -0.0013] | 1/15 |
| permucate - sgshift_spec | oracle set AUPRC | -0.0257 | [-0.0470, -0.0043] | 4/15 |
| permucate - zscore | all p AUC | -0.1185 | [-0.1642, -0.0729] | 1/15 |
| permucate - zscore | oracle set AUC | -0.1255 | [-0.1725, -0.0785] | 1/15 |
| permucate - zscore | all p AUPRC | -0.0338 | [-0.0474, -0.0202] | 0/15 |
| permucate - zscore | oracle set AUPRC | -0.1131 | [-0.1454, -0.0808] | 0/15 |
| sgshift_path - zscore | all p AUC | -0.0829 | [-0.1135, -0.0523] | 2/15 |
| sgshift_path - zscore | oracle set AUC | -0.0810 | [-0.1139, -0.0481] | 2/15 |
| sgshift_path - zscore | all p AUPRC | -0.0252 | [-0.0402, -0.0102] | 2/15 |
| sgshift_path - zscore | oracle set AUPRC | -0.0800 | [-0.1078, -0.0522] | 0/15 |
| sgshift_path - sgshift_spec | all p AUC | +0.0034 | [-0.0031, +0.0099] | 9/15 |
| sgshift_path - sgshift_spec | oracle set AUC | +0.0041 | [-0.0033, +0.0114] | 8/15 |
| sgshift_path - sgshift_spec | all p AUPRC | +0.0015 | [-0.0044, +0.0074] | 9/15 |
| sgshift_path - sgshift_spec | oracle set AUPRC | +0.0074 | [-0.0032, +0.0180] | 11/15 |

## messy_sr0.25: 15 replicates

| method          |    AUC |   AUC_se |   precision |   decoy_share |   within_oracle_AUC |   within_se |   AUPRC |   AUPRC_se |   oracle_set_AUPRC |
|:----------------|-------:|---------:|------------:|--------------:|--------------------:|------------:|--------:|-----------:|-------------------:|
| permucate       | 0.5193 |   0.0117 |      0.0018 |        0.1193 |              0.5234 |      0.0131 |  0.0034 |     0.0003 |             0.1011 |
| sgshift_spec    | 0.5065 |   0.0039 |      0.0105 |        0.1614 |              0.5059 |      0.0041 |  0.0046 |     0.0007 |             0.0942 |
| sgshift_misspec | 0.4999 |   0.0018 |      0.007  |        0.3579 |              0.4992 |      0.0017 |  0.004  |     0.0009 |             0.0824 |
| sgshift_path    | 0.5126 |   0.004  |      0.0123 |        0.1    |              0.5114 |      0.0041 |  0.0058 |     0.0018 |             0.0954 |
| zscore          | 0.5562 |   0.0143 |      0.0123 |        0.0947 |              0.558  |      0.0142 |  0.0055 |     0.0007 |             0.1186 |

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_path | all p AUC | +0.0067 | [-0.0203, +0.0337] | 6/15 |
| permucate - sgshift_path | oracle set AUC | +0.0120 | [-0.0170, +0.0410] | 10/15 |
| permucate - sgshift_path | all p AUPRC | -0.0024 | [-0.0063, +0.0015] | 5/15 |
| permucate - sgshift_path | oracle set AUPRC | +0.0057 | [-0.0199, +0.0313] | 8/15 |
| permucate - sgshift_spec | all p AUC | +0.0128 | [-0.0169, +0.0425] | 8/15 |
| permucate - sgshift_spec | oracle set AUC | +0.0175 | [-0.0151, +0.0501] | 9/15 |
| permucate - sgshift_spec | all p AUPRC | -0.0012 | [-0.0028, +0.0005] | 7/15 |
| permucate - sgshift_spec | oracle set AUPRC | +0.0069 | [-0.0181, +0.0320] | 6/15 |
| permucate - zscore | all p AUC | -0.0369 | [-0.0759, +0.0022] | 4/15 |
| permucate - zscore | oracle set AUC | -0.0346 | [-0.0756, +0.0063] | 5/15 |
| permucate - zscore | all p AUPRC | -0.0021 | [-0.0036, -0.0006] | 2/15 |
| permucate - zscore | oracle set AUPRC | -0.0175 | [-0.0448, +0.0098] | 5/15 |
| sgshift_path - zscore | all p AUC | -0.0436 | [-0.0738, -0.0134] | 3/15 |
| sgshift_path - zscore | oracle set AUC | -0.0466 | [-0.0748, -0.0184] | 3/15 |
| sgshift_path - zscore | all p AUPRC | +0.0003 | [-0.0041, +0.0048] | 5/15 |
| sgshift_path - zscore | oracle set AUPRC | -0.0232 | [-0.0407, -0.0058] | 5/15 |
| sgshift_path - sgshift_spec | all p AUC | +0.0061 | [-0.0002, +0.0124] | 10/15 |
| sgshift_path - sgshift_spec | oracle set AUC | +0.0055 | [-0.0029, +0.0140] | 11/15 |
| sgshift_path - sgshift_spec | all p AUPRC | +0.0013 | [-0.0018, +0.0043] | 9/15 |
| sgshift_path - sgshift_spec | oracle set AUPRC | +0.0012 | [-0.0098, +0.0122] | 7/15 |
