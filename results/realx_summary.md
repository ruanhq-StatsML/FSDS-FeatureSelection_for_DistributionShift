# Real-X semi-synthetic benchmark (injected sparse concept drift), all datasets

## shift sr1

**AUC**

| dataset     |   permucate |   sgshift_spec |   sgshift_misspec |   sgshift_path |   zscore |
|:------------|------------:|---------------:|------------------:|---------------:|---------:|
| bioresponse |       0.576 |          0.642 |             0.637 |          0.653 |    0.65  |
| har         |       0.552 |          0.534 |             0.545 |          0.545 |    0.582 |
| isolet      |       0.565 |          0.598 |             0.608 |          0.618 |    0.628 |
| mnist       |       0.583 |          0.578 |             0.616 |          0.654 |    0.638 |
| pbmc        |       0.553 |          0.64  |             0.635 |          0.658 |    0.719 |
| tdsrec      |       0.617 |          0.704 |             0.695 |          0.681 |    0.675 |
| mean        |       0.574 |          0.616 |             0.623 |          0.635 |    0.649 |

**AUPRC lift over chance (1 = chance)**

| dataset     |   permucate |   sgshift_spec |   sgshift_misspec |   sgshift_path |   zscore |
|:------------|------------:|---------------:|------------------:|---------------:|---------:|
| bioresponse |       9.753 |         11.69  |            15.906 |         14.054 |   15.927 |
| har         |       2.969 |          2.412 |             2.522 |          2.245 |    3.283 |
| isolet      |       3.771 |          3.818 |             4.24  |          4.453 |    5.413 |
| mnist       |       4.185 |          7.035 |             9.547 |          7.813 |    8.001 |
| pbmc        |      79.225 |         53.693 |           103.068 |         64.517 |  108.304 |
| tdsrec      |       4.791 |          5.334 |             5.363 |          4.383 |    3.18  |
| mean        |      17.449 |         13.997 |            23.441 |         16.244 |   24.018 |

replicates: bioresponse=6, har=6, isolet=6, mnist=6, pbmc=6, tdsrec=12

Paired over all (dataset, replicate) pairs:

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_spec | AUC | -0.048 | [-0.078, -0.019] | 12/42 |
| permucate - sgshift_path | AUC | -0.061 | [-0.088, -0.034] | 11/42 |
| permucate - zscore | AUC | -0.072 | [-0.101, -0.043] | 9/42 |
| permucate - sgshift_spec | AP lift | +2.881 | [-1.731, +7.494] | 20/42 |
| permucate - sgshift_path | AP lift | +1.091 | [-3.187, +5.368] | 19/42 |
| permucate - zscore | AP lift | -5.400 | [-10.467, -0.334] | 13/42 |

## shift sr0.25

**AUC**

| dataset     |   permucate |   sgshift_spec |   sgshift_misspec |   sgshift_path |   zscore |
|:------------|------------:|---------------:|------------------:|---------------:|---------:|
| bioresponse |       0.57  |          0.564 |             0.559 |          0.566 |    0.566 |
| har         |       0.54  |          0.524 |             0.498 |          0.502 |    0.581 |
| isolet      |       0.523 |          0.494 |             0.516 |          0.562 |    0.606 |
| mnist       |       0.548 |          0.527 |             0.546 |          0.546 |    0.587 |
| pbmc        |       0.514 |          0.636 |             0.544 |          0.638 |    0.63  |
| tdsrec      |       0.541 |          0.638 |             0.623 |          0.607 |    0.662 |
| mean        |       0.539 |          0.564 |             0.548 |          0.57  |    0.605 |

**AUPRC lift over chance (1 = chance)**

| dataset     |   permucate |   sgshift_spec |   sgshift_misspec |   sgshift_path |   zscore |
|:------------|------------:|---------------:|------------------:|---------------:|---------:|
| bioresponse |       1.833 |          2.374 |             2.508 |          2.75  |    5.127 |
| har         |       1.89  |          1.758 |             1.59  |          1.326 |    2.483 |
| isolet      |       2.261 |          1.256 |             1.287 |          1.732 |    3.783 |
| mnist       |       2.237 |          2.767 |             2.654 |          2.873 |    4.232 |
| pbmc        |      27.022 |         48.834 |            20.67  |         53.045 |   49.586 |
| tdsrec      |       2.916 |          3.585 |             3.372 |          2.97  |    2.814 |
| mean        |       6.36  |         10.096 |             5.347 |         10.783 |   11.337 |

replicates: bioresponse=6, har=6, isolet=6, mnist=6, pbmc=6, tdsrec=12

Paired over all (dataset, replicate) pairs:

| comparison | metric | mean diff | 95% CI | wins |
|---|---|---|---|---|
| permucate - sgshift_spec | AUC | -0.035 | [-0.069, -0.001] | 16/42 |
| permucate - sgshift_path | AUC | -0.036 | [-0.067, -0.005] | 15/42 |
| permucate - zscore | AUC | -0.074 | [-0.106, -0.042] | 8/42 |
| permucate - sgshift_spec | AP lift | -3.298 | [-7.922, +1.327] | 16/42 |
| permucate - sgshift_path | AP lift | -3.799 | [-8.966, +1.369] | 21/42 |
| permucate - zscore | AP lift | -4.252 | [-7.396, -1.107] | 9/42 |
