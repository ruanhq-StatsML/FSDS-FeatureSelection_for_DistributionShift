# Messy-DGP screening ablation (K = 500; mean over 5 reps; recall = |S & drift| / min(|drift|, K))

## Centre cell (p=10000, n=1000, rho=0.5, pd=0.0025, ps=0.02, nl=0.5, cs=1.0, sd=1.0, conc=0.7, messy=1)

| method           |   size |   recall |   rec_lin |   rec_nl |   prec |   decoy |   stable |    sec |
|:-----------------|-------:|---------:|----------:|---------:|-------:|--------:|---------:|-------:|
| oracle           |  500   |    1     |     1     |    1     |  0.05  |   0.104 |    0.022 |  0     |
| u_csis_fac_diff  |  500   |    0.528 |     0.72  |    0.316 |  0.026 |   0.092 |    0.026 |  0.142 |
| u_csis_pc_diff   |  500   |    0.528 |     0.72  |    0.316 |  0.026 |   0.09  |    0.027 | 12.107 |
| u_csis_fac_union |  500   |    0.52  |     0.72  |    0.296 |  0.026 |   0.091 |    0.027 |  0.142 |
| csis_union       |  500   |    0.52  |     0.72  |    0.296 |  0.026 |   0.091 |    0.027 | 12.449 |
| u_csis_pc_union  |  500   |    0.52  |     0.72  |    0.296 |  0.026 |   0.091 |    0.027 | 12.107 |
| g_block_noisy    |  500   |    0.496 |     0.678 |    0.296 |  0.025 |   0.095 |    0.024 | 12.449 |
| g_block          |  500   |    0.496 |     0.678 |    0.296 |  0.025 |   0.093 |    0.023 | 12.449 |
| drift_aware      |  500   |    0.488 |     0.678 |    0.281 |  0.024 |   0.082 |    0.024 | 12.449 |
| csis_np_union    |  418   |    0.488 |     0.662 |    0.306 |  0.029 |   0.091 |    0.027 | 15.035 |
| nl_union         |  500   |    0.48  |     0.616 |    0.342 |  0.024 |   0.097 |    0.024 | 15.691 |
| csis_pooled      |  500   |    0.44  |     0.614 |    0.25  |  0.022 |   0.116 |    0.026 |  0.709 |
| u_tppis          |  489   |    0.376 |     0.537 |    0.199 |  0.019 |   0.098 |    0.029 | 57.779 |
| u_dcsis_union    |  500   |    0.328 |     0.465 |    0.184 |  0.016 |   0.1   |    0.022 | 14.207 |
| u_dcsis_diff     |  500   |    0.256 |     0.358 |    0.148 |  0.013 |   0.095 |    0.021 | 14.207 |
| sis_union        |  500   |    0.248 |     0.402 |    0.082 |  0.012 |   0.099 |    0.024 |  0.393 |
| u_sis_union      |  500   |    0.248 |     0.402 |    0.082 |  0.012 |   0.099 |    0.024 |  0.077 |
| u_sis_diff       |  500   |    0.232 |     0.385 |    0.066 |  0.012 |   0.095 |    0.024 |  0.077 |
| u_abess          |  496.4 |    0.232 |     0.37  |    0.082 |  0.012 |   0.098 |    0.024 |  0.982 |
| u_enet           |  489.6 |    0.128 |     0.22  |    0.032 |  0.007 |   0.095 |    0.024 | 22.936 |
| u_ip_diff        |  500   |    0.104 |     0.118 |    0.079 |  0.005 |   0.097 |    0.02  |  0.186 |
| u_ip_union       |  500   |    0.104 |     0.106 |    0.096 |  0.005 |   0.095 |    0.016 |  0.186 |
| random           |  500   |    0.048 |     0.03  |    0.065 |  0.002 |   0.105 |    0.016 |  0     |

decoy chance = 0.10 (10% of features carry covariate shift only); stable chance = 0.02.


## Axis `n` (others at centre): recall

| method           |   1000 |   2000 |
|:-----------------|-------:|-------:|
| random           |   0.05 |   0.05 |
| sis_union        |   0.25 |   0.34 |
| u_ip_union       |   0.1  |   0.1  |
| u_enet           |   0.13 |   0.23 |
| u_abess          |   0.23 |   0.32 |
| u_tppis          |   0.38 |   0.43 |
| u_dcsis_union    |   0.33 |   0.41 |
| csis_union       |   0.52 |   0.75 |
| u_csis_fac_union |   0.52 |   0.74 |
| csis_pooled      |   0.44 |   0.62 |
| csis_np_union    |   0.49 |   0.74 |
| drift_aware      |   0.49 |   0.72 |
| nl_union         |   0.48 |   0.71 |
| g_block          |   0.5  |   0.73 |
| g_block_noisy    |   0.5  |   0.72 |
| oracle           |   1    |   1    |


## Axis `rho` (others at centre): recall

| method           |   0.2 |   0.5 |   0.8 |   0.95 |
|:-----------------|------:|------:|------:|-------:|
| random           |  0.05 |  0.05 |  0.05 |   0.05 |
| sis_union        |  0.48 |  0.25 |  0.15 |   0.17 |
| u_ip_union       |  0.08 |  0.1  |  0.11 |   0.07 |
| u_enet           |  0.26 |  0.13 |  0.02 |   0    |
| u_abess          |  0.48 |  0.23 |  0.15 |   0.17 |
| u_tppis          |  0.43 |  0.38 |  0.34 |   0.22 |
| u_dcsis_union    |  0.56 |  0.33 |  0.19 |   0.14 |
| csis_union       |  0.54 |  0.52 |  0.35 |   0.12 |
| u_csis_fac_union |  0.53 |  0.52 |  0.36 |   0.12 |
| csis_pooled      |  0.46 |  0.44 |  0.33 |   0.15 |
| csis_np_union    |  0.55 |  0.49 |  0.3  |   0.08 |
| drift_aware      |  0.51 |  0.49 |  0.3  |   0.06 |
| nl_union         |  0.59 |  0.48 |  0.27 |   0.05 |
| g_block          |  0.58 |  0.5  |  0.33 |   0.11 |
| g_block_noisy    |  0.57 |  0.5  |  0.32 |   0.1  |
| oracle           |  1    |  1    |  1    |   1    |


## Axis `pd` (others at centre): recall

| method           |   0.001 |   0.0025 |   0.01 |   0.04 |
|:-----------------|--------:|---------:|-------:|-------:|
| random           |    0.02 |     0.05 |   0.05 |   0.06 |
| sis_union        |    0.5  |     0.25 |   0.42 |   0.24 |
| u_ip_union       |    0.14 |     0.1  |   0.04 |   0.06 |
| u_enet           |    0.42 |     0.13 |   0.11 |   0.06 |
| u_abess          |    0.5  |     0.23 |   0.41 |   0.23 |
| u_tppis          |    0.62 |     0.38 |   0.59 |   0.35 |
| u_dcsis_union    |    0.52 |     0.33 |   0.45 |   0.23 |
| csis_union       |    0.7  |     0.52 |   0.71 |   0.4  |
| u_csis_fac_union |    0.7  |     0.52 |   0.71 |   0.4  |
| csis_pooled      |    0.54 |     0.44 |   0.65 |   0.4  |
| csis_np_union    |    0.64 |     0.49 |   0.66 |   0.37 |
| drift_aware      |    0.66 |     0.49 |   0.68 |   0.4  |
| nl_union         |    0.68 |     0.48 |   0.63 |   0.36 |
| g_block          |    0.68 |     0.5  |   0.72 |   0.4  |
| g_block_noisy    |    0.64 |     0.5  |   0.68 |   0.39 |
| oracle           |    1    |     1    |   1    |   1    |


## Axis `ps` (others at centre): recall

| method           |   0.0 |   0.02 |
|:-----------------|------:|-------:|
| random           |  0.05 |   0.05 |
| sis_union        |  0.34 |   0.25 |
| u_ip_union       |  0.07 |   0.1  |
| u_enet           |  0.14 |   0.13 |
| u_abess          |  0.34 |   0.23 |
| u_tppis          |  0.38 |   0.38 |
| u_dcsis_union    |  0.34 |   0.33 |
| csis_union       |  0.57 |   0.52 |
| u_csis_fac_union |  0.58 |   0.52 |
| csis_pooled      |  0.62 |   0.44 |
| csis_np_union    |  0.53 |   0.49 |
| drift_aware      |  0.55 |   0.49 |
| nl_union         |  0.5  |   0.48 |
| g_block          |  0.59 |   0.5  |
| g_block_noisy    |  0.57 |   0.5  |
| oracle           |  1    |   1    |


## Axis `nl` (others at centre): recall

| method           |   0.0 |   0.5 |
|:-----------------|------:|------:|
| random           |  0.05 |  0.05 |
| sis_union        |  0.45 |  0.25 |
| u_ip_union       |  0.08 |  0.1  |
| u_enet           |  0.26 |  0.13 |
| u_abess          |  0.44 |  0.23 |
| u_tppis          |  0.66 |  0.38 |
| u_dcsis_union    |  0.47 |  0.33 |
| csis_union       |  0.79 |  0.52 |
| u_csis_fac_union |  0.8  |  0.52 |
| csis_pooled      |  0.64 |  0.44 |
| csis_np_union    |  0.74 |  0.49 |
| drift_aware      |  0.8  |  0.49 |
| nl_union         |  0.74 |  0.48 |
| g_block          |  0.78 |  0.5  |
| g_block_noisy    |  0.74 |  0.5  |
| oracle           |  1    |  1    |


## Axis `cs` (others at centre): recall

| method           |   0.0 |   0.5 |   1.0 |
|:-----------------|------:|------:|------:|
| random           |  0.05 |  0.05 |  0.05 |
| sis_union        |  0.39 |  0.28 |  0.25 |
| u_ip_union       |  0.08 |  0.11 |  0.1  |
| u_enet           |  0.3  |  0.17 |  0.13 |
| u_abess          |  0.38 |  0.27 |  0.23 |
| u_tppis          |  0.58 |  0.45 |  0.38 |
| u_dcsis_union    |  0.39 |  0.34 |  0.33 |
| csis_union       |  0.74 |  0.55 |  0.52 |
| u_csis_fac_union |  0.75 |  0.55 |  0.52 |
| csis_pooled      |  0.54 |  0.48 |  0.44 |
| csis_np_union    |  0.69 |  0.53 |  0.49 |
| drift_aware      |  0.73 |  0.56 |  0.49 |
| nl_union         |  0.68 |  0.52 |  0.48 |
| g_block          |  0.75 |  0.59 |  0.5  |
| g_block_noisy    |  0.74 |  0.58 |  0.5  |
| oracle           |  1    |  1    |  1    |


`cs`: decoy rate of retained set (chance 0.10)

| method           |   0.5 |   1.0 |
|:-----------------|------:|------:|
| random           |  0.11 |  0.11 |
| sis_union        |  0.1  |  0.1  |
| u_ip_union       |  0.09 |  0.1  |
| u_enet           |  0.1  |  0.1  |
| u_abess          |  0.1  |  0.1  |
| u_tppis          |  0.1  |  0.1  |
| u_dcsis_union    |  0.1  |  0.1  |
| csis_union       |  0.09 |  0.09 |
| u_csis_fac_union |  0.09 |  0.09 |
| csis_pooled      |  0.1  |  0.12 |
| csis_np_union    |  0.09 |  0.09 |
| drift_aware      |  0.09 |  0.08 |
| nl_union         |  0.1  |  0.1  |
| g_block          |  0.09 |  0.09 |
| g_block_noisy    |  0.1  |  0.1  |
| oracle           |  0.1  |  0.1  |


## Axis `sd` (others at centre): recall

| method           |   0.5 |   1.0 |   2.0 |
|:-----------------|------:|------:|------:|
| random           |  0.05 |  0.05 |  0.05 |
| sis_union        |  0.21 |  0.25 |  0.32 |
| u_ip_union       |  0.09 |  0.1  |  0.13 |
| u_enet           |  0.09 |  0.13 |  0.21 |
| u_abess          |  0.19 |  0.23 |  0.32 |
| u_tppis          |  0.29 |  0.38 |  0.48 |
| u_dcsis_union    |  0.29 |  0.33 |  0.38 |
| csis_union       |  0.39 |  0.52 |  0.62 |
| u_csis_fac_union |  0.38 |  0.52 |  0.62 |
| csis_pooled      |  0.36 |  0.44 |  0.52 |
| csis_np_union    |  0.37 |  0.49 |  0.56 |
| drift_aware      |  0.38 |  0.49 |  0.6  |
| nl_union         |  0.32 |  0.48 |  0.56 |
| g_block          |  0.45 |  0.5  |  0.62 |
| g_block_noisy    |  0.43 |  0.5  |  0.58 |
| oracle           |  1    |  1    |  1    |


## Axis `conc` (others at centre): recall

| method           |   0.0 |   0.7 |   1.0 |
|:-----------------|------:|------:|------:|
| random           |  0.06 |  0.05 |  0.08 |
| sis_union        |  0.16 |  0.25 |  0.39 |
| u_ip_union       |  0.07 |  0.1  |  0.06 |
| u_enet           |  0.06 |  0.13 |  0.21 |
| u_abess          |  0.18 |  0.23 |  0.38 |
| u_tppis          |  0.13 |  0.38 |  0.63 |
| u_dcsis_union    |  0.15 |  0.33 |  0.44 |
| csis_union       |  0.25 |  0.52 |  0.73 |
| u_csis_fac_union |  0.25 |  0.52 |  0.73 |
| csis_pooled      |  0.13 |  0.44 |  0.67 |
| csis_np_union    |  0.18 |  0.49 |  0.73 |
| drift_aware      |  0.25 |  0.49 |  0.71 |
| nl_union         |  0.17 |  0.48 |  0.76 |
| g_block          |  0.23 |  0.5  |  0.74 |
| g_block_noisy    |  0.2  |  0.5  |  0.73 |
| oracle           |  1    |  1    |  1    |


## Axis `messy` (others at centre): recall

| method           |    0 |    1 |
|:-----------------|-----:|-----:|
| random           | 0.05 | 0.05 |
| sis_union        | 0.23 | 0.25 |
| u_ip_union       | 0.16 | 0.1  |
| u_enet           | 0.38 | 0.13 |
| u_abess          | 0.22 | 0.23 |
| u_tppis          | 0.28 | 0.38 |
| u_dcsis_union    | 0.27 | 0.33 |
| csis_union       | 0.43 | 0.52 |
| u_csis_fac_union | 0.44 | 0.52 |
| csis_pooled      | 0.26 | 0.44 |
| csis_np_union    | 0.4  | 0.49 |
| drift_aware      | 0.44 | 0.49 |
| nl_union         | 0.5  | 0.48 |
| g_block          | 0.63 | 0.5  |
| g_block_noisy    | 0.49 | 0.5  |
| oracle           | 1    | 1    |


`messy`: decoy rate of retained set (chance 0.10)

| method           |    1 |
|:-----------------|-----:|
| random           | 0.11 |
| sis_union        | 0.1  |
| u_ip_union       | 0.1  |
| u_enet           | 0.1  |
| u_abess          | 0.1  |
| u_tppis          | 0.1  |
| u_dcsis_union    | 0.1  |
| csis_union       | 0.09 |
| u_csis_fac_union | 0.09 |
| csis_pooled      | 0.12 |
| csis_np_union    | 0.09 |
| drift_aware      | 0.08 |
| nl_union         | 0.1  |
| g_block          | 0.09 |
| g_block_noisy    | 0.1  |
| oracle           | 0.1  |


## Seconds per replicate, by n and p (both batches; contended machine, see README)

|                            |   10000 |
|:---------------------------|--------:|
| (1000, 'csis_np_union')    |    7.9  |
| (1000, 'csis_pooled')      |    0.61 |
| (1000, 'csis_union')       |    5.56 |
| (1000, 'drift_aware')      |    5.56 |
| (1000, 'g_block')          |    5.56 |
| (1000, 'g_block_noisy')    |    5.56 |
| (1000, 'nl_union')         |    8.48 |
| (1000, 'oracle')           |    0    |
| (1000, 'random')           |    0    |
| (1000, 'sis_union')        |    0.37 |
| (1000, 'u_abess')          |    0.97 |
| (1000, 'u_csis_fac_union') |    0.14 |
| (1000, 'u_dcsis_union')    |   15    |
| (1000, 'u_enet')           |   21.9  |
| (1000, 'u_ip_union')       |    0.16 |
| (1000, 'u_tppis')          |   47.03 |
| (2000, 'csis_np_union')    |   15.11 |
| (2000, 'csis_pooled')      |    1.16 |
| (2000, 'csis_union')       |   10.09 |
| (2000, 'drift_aware')      |   10.09 |
| (2000, 'g_block')          |   10.09 |
| (2000, 'g_block_noisy')    |   10.09 |
| (2000, 'nl_union')         |   16.24 |
| (2000, 'oracle')           |    0    |
| (2000, 'random')           |    0    |
| (2000, 'sis_union')        |    0.68 |
| (2000, 'u_abess')          |    1.96 |
| (2000, 'u_csis_fac_union') |    0.26 |
| (2000, 'u_dcsis_union')    |   35.2  |
| (2000, 'u_enet')           |   37.05 |
| (2000, 'u_ip_union')       |    0.29 |
| (2000, 'u_tppis')          |   75.44 |
