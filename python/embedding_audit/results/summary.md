### E2 增量 Δ(M|Z) x1000 logloss [95% CI], linear head (Z full)
|                                  | Z+M_all          | Z+M_spacy       | Z+M_spacy_shuffled   | Z+surface       | Z+syntax        | Z+vader          |
|:---------------------------------|:-----------------|:----------------|:---------------------|:----------------|:----------------|:-----------------|
| ('cola', 'bge_small')            | 1.3 [-0.2,2.8]   | 1.2 [-0.3,2.6]  | -1.6 [-2.9,-0.4]     | 0.8 [-0.3,1.9]  | 0.6 [-0.4,1.8]  | -0.5 [-1.0,0.1]  |
| ('cola', 'minilm')               | 0.5 [-1.0,2.0]   | 1.0 [-0.5,2.5]  | -1.3 [-2.7,-0.1]     | 0.6 [-0.5,1.6]  | 0.5 [-0.6,1.6]  | -0.8 [-1.3,-0.3] |
| ('cola', 'mpnet')                | 1.6 [0.0,3.2]    | 2.2 [0.7,3.8]   | -1.1 [-2.3,0.2]      | 1.2 [-0.1,2.4]  | 0.5 [-0.5,1.6]  | -0.0 [-0.7,0.6]  |
| ('emotion', 'bge_small')         | 19.9 [15.8,24.2] | 2.3 [0.7,3.9]   | -0.9 [-2.0,0.2]      | 0.8 [-0.1,1.8]  | 1.9 [0.5,3.4]   | 17.1 [13.0,21.3] |
| ('emotion', 'minilm')            | 45.9 [39.5,52.4] | 2.9 [1.2,4.6]   | -0.3 [-1.3,0.8]      | 0.5 [-0.3,1.3]  | 2.2 [0.6,3.8]   | 42.3 [36.3,48.4] |
| ('emotion', 'mpnet')             | 51.1 [44.2,58.4] | 0.7 [-0.8,2.3]  | -0.7 [-1.8,0.4]      | 0.2 [-0.8,1.1]  | 0.5 [-0.8,1.7]  | 49.0 [42.1,56.2] |
| ('rotten_tomatoes', 'bge_small') | 0.4 [-1.1,2.0]   | -0.1 [-1.3,1.1] | 0.0 [-1.2,1.2]       | -0.6 [-1.2,0.0] | 0.4 [-0.5,1.4]  | 0.4 [-0.7,1.4]   |
| ('rotten_tomatoes', 'minilm')    | 7.2 [4.0,10.2]   | 0.4 [-1.0,1.8]  | -1.5 [-2.4,-0.5]     | 0.7 [-0.4,1.9]  | -0.2 [-1.1,0.7] | 7.3 [4.5,10.0]   |
| ('rotten_tomatoes', 'mpnet')     | 1.4 [-0.5,3.3]   | -0.2 [-1.3,1.0] | -1.5 [-2.7,-0.4]     | -0.2 [-1.0,0.6] | -0.3 [-1.2,0.5] | 1.3 [-0.4,2.9]   |

相对增益 (%)
|                                  |   Z+M_all |   Z+M_spacy |   Z+M_spacy_shuffled |   Z+surface |   Z+syntax |   Z+vader |
|:---------------------------------|----------:|------------:|---------------------:|------------:|-----------:|----------:|
| ('cola', 'bge_small')            |      0.22 |        0.19 |                -0.27 |        0.13 |       0.1  |     -0.07 |
| ('cola', 'minilm')               |      0.08 |        0.17 |                -0.22 |        0.09 |       0.08 |     -0.13 |
| ('cola', 'mpnet')                |      0.29 |        0.39 |                -0.19 |        0.21 |       0.09 |     -0.01 |
| ('emotion', 'bge_small')         |      6.12 |        0.69 |                -0.29 |        0.25 |       0.58 |      5.26 |
| ('emotion', 'minilm')            |     11.77 |        0.74 |                -0.07 |        0.12 |       0.57 |     10.84 |
| ('emotion', 'mpnet')             |     12.51 |        0.17 |                -0.17 |        0.04 |       0.11 |     12    |
| ('rotten_tomatoes', 'bge_small') |      0.12 |       -0.03 |                 0.01 |       -0.16 |       0.11 |      0.1  |
| ('rotten_tomatoes', 'minilm')    |      1.43 |        0.09 |                -0.29 |        0.14 |      -0.04 |      1.46 |
| ('rotten_tomatoes', 'mpnet')     |      0.41 |       -0.05 |                -0.44 |       -0.06 |      -0.1  |      0.36 |

### E2 增量 Δ(M|Z) x1000 logloss [95% CI], nonlinear head (PCA-30(Z) + M)
|                                  | Z+M_all             | Z+M_spacy       | Z+M_spacy_shuffled   |
|:---------------------------------|:--------------------|:----------------|:---------------------|
| ('cola', 'bge_small')            | 4.0 [1.9,6.1]       | 3.6 [1.4,5.7]   | 0.9 [-0.9,2.6]       |
| ('cola', 'minilm')               | 2.6 [0.5,4.7]       | 2.8 [0.6,5.0]   | -1.2 [-3.0,0.5]      |
| ('cola', 'mpnet')                | 3.5 [1.4,5.6]       | 2.8 [0.8,4.9]   | -0.6 [-2.3,1.1]      |
| ('emotion', 'bge_small')         | 56.8 [49.5,64.1]    | 3.5 [1.1,6.0]   | -1.0 [-2.0,0.1]      |
| ('emotion', 'minilm')            | 117.5 [107.7,127.1] | 1.2 [-0.3,2.7]  | -0.7 [-1.7,0.2]      |
| ('emotion', 'mpnet')             | 136.8 [126.6,147.0] | 3.7 [1.9,5.5]   | 0.6 [-0.5,1.6]       |
| ('rotten_tomatoes', 'bge_small') | 1.2 [-0.2,2.8]      | 0.8 [-0.4,2.1]  | -0.4 [-1.4,0.7]      |
| ('rotten_tomatoes', 'minilm')    | 13.7 [9.1,17.8]     | -0.5 [-1.8,0.9] | -1.2 [-2.4,-0.1]     |
| ('rotten_tomatoes', 'mpnet')     | 1.7 [-0.1,3.6]      | -0.1 [-1.2,1.1] | -1.8 [-2.7,-0.9]     |

相对增益 (%)
|                                  |   Z+M_all |   Z+M_spacy |   Z+M_spacy_shuffled |
|:---------------------------------|----------:|------------:|---------------------:|
| ('cola', 'bge_small')            |      0.65 |        0.59 |                 0.14 |
| ('cola', 'minilm')               |      0.44 |        0.46 |                -0.21 |
| ('cola', 'mpnet')                |      0.57 |        0.47 |                -0.1  |
| ('emotion', 'bge_small')         |     14.63 |        0.91 |                -0.25 |
| ('emotion', 'minilm')            |     25.19 |        0.26 |                -0.16 |
| ('emotion', 'mpnet')             |     27.83 |        0.75 |                 0.12 |
| ('rotten_tomatoes', 'bge_small') |      0.33 |        0.21 |                -0.11 |
| ('rotten_tomatoes', 'minilm')    |      2.54 |       -0.09 |                -0.23 |
| ('rotten_tomatoes', 'mpnet')     |      0.47 |       -0.02 |                -0.49 |

### M 单独的 skill (1 - logloss/null), linear head
|                                  |   M_all |   M_spacy |
|:---------------------------------|--------:|----------:|
| ('cola', 'bge_small')            |    0    |      0    |
| ('cola', 'minilm')               |    0    |      0    |
| ('cola', 'mpnet')                |    0    |      0    |
| ('emotion', 'bge_small')         |    0.4  |      0.01 |
| ('emotion', 'minilm')            |    0.4  |      0.01 |
| ('emotion', 'mpnet')             |    0.4  |      0.01 |
| ('rotten_tomatoes', 'bge_small') |    0.11 |      0.02 |
| ('rotten_tomatoes', 'minilm')    |    0.11 |      0.02 |
| ('rotten_tomatoes', 'mpnet')     |    0.11 |      0.02 |

### E1 可恢复性 U_j(Z) (把 meta-feature 当 Y), 各组中位数 (test_var>0.05 的特征)
|                                |   U_linear |   U_nonlinear |
|:-------------------------------|-----------:|--------------:|
| ('cola', 'surface')            |       0.62 |          0.76 |
| ('cola', 'syntax')             |       0.58 |          0.69 |
| ('cola', 'vader')              |       0.51 |          0.74 |
| ('emotion', 'surface')         |       0.59 |          0.63 |
| ('emotion', 'syntax')          |       0.39 |          0.41 |
| ('emotion', 'vader')           |       0.52 |          0.58 |
| ('rotten_tomatoes', 'surface') |       0.42 |          0.47 |
| ('rotten_tomatoes', 'syntax')  |       0.34 |          0.34 |
| ('rotten_tomatoes', 'vader')   |       0.36 |          0.4  |

全部 (任务、模型) 的单特征中位数 U
|                                 |   U_linear |   U_nonlinear |
|:--------------------------------|-----------:|--------------:|
| ('char_len', 'surface')         |       0.85 |          0.85 |
| ('word_count', 'surface')       |       0.85 |          0.85 |
| ('token_count', 'surface')      |       0.85 |          0.85 |
| ('avg_sent_len', 'surface')     |       0.75 |          0.75 |
| ('upper_ratio', 'surface')      |       0.54 |          0.72 |
| ('vader_neg', 'vader')          |       0.5  |          0.69 |
| ('avg_dep_depth', 'syntax')     |       0.63 |          0.65 |
| ('polar_gap', 'vader')          |       0.5  |          0.65 |
| ('max_dep_depth', 'syntax')     |       0.57 |          0.64 |
| ('avg_token_len', 'surface')    |       0.59 |          0.63 |
| ('space_ratio', 'surface')      |       0.56 |          0.6  |
| ('punct_ratio', 'surface')      |       0.53 |          0.59 |
| ('neg_ratio', 'syntax')         |       0.52 |          0.57 |
| ('vader_neu', 'vader')          |       0.49 |          0.56 |
| ('vader_compound', 'vader')     |       0.48 |          0.55 |
| ('vader_pos', 'vader')          |       0.49 |          0.55 |
| ('digit_ratio', 'surface')      |       0.31 |          0.53 |
| ('noun_ratio', 'syntax')        |       0.47 |          0.53 |
| ('type_token_ratio', 'surface') |       0.35 |          0.47 |
| ('modal_ratio', 'syntax')       |       0.46 |          0.47 |
| ('question_ratio', 'surface')   |       0.33 |          0.47 |
| ('entity_density', 'syntax')    |       0.38 |          0.45 |
| ('avg_dep_distance', 'syntax')  |       0.42 |          0.44 |
| ('verb_ratio', 'syntax')        |       0.33 |          0.37 |
| ('hapax_ratio', 'surface')      |       0.33 |          0.37 |
| ('clause_ratio', 'syntax')      |       0.33 |          0.35 |
| ('contrast_ratio', 'syntax')    |       0.2  |          0.23 |
| ('sent_count', 'surface')       |       0.21 |          0.2  |
| ('sentiment_std', 'vader')      |       0.18 |          0.16 |
| ('exclam_ratio', 'surface')     |       0.24 |          0.16 |
| ('hedge_ratio', 'syntax')       |       0.02 |          0.02 |

### 单特征 stacked 增量 (给定 Z-only 的 OOF logit), x1000, CI 排除 0 的个数 / 31 与 top-5
- cola/bge_small: 显著为正 0 个 (其中 spaCy 类 0); top: clause_ratio(0.3), noun_ratio(0.2), polar_gap(0.1), vader_compound(0.1), space_ratio(0.1)
- cola/minilm: 显著为正 0 个 (其中 spaCy 类 0); top: clause_ratio(0.3), noun_ratio(0.2), space_ratio(0.1), avg_token_len(0.1), polar_gap(0.1)
- cola/mpnet: 显著为正 0 个 (其中 spaCy 类 0); top: clause_ratio(0.1), polar_gap(0.1), avg_token_len(0.1), hapax_ratio(0.1), avg_sent_len(0.1)
- emotion/bge_small: 显著为正 4 个 (其中 spaCy 类 0); top: polar_gap(14.2), vader_neg(14.1), vader_compound(8.6), vader_pos(7.2), neg_ratio(0.9)
- emotion/minilm: 显著为正 4 个 (其中 spaCy 类 0); top: polar_gap(39.7), vader_neg(39.0), vader_compound(26.4), vader_pos(20.7), neg_ratio(0.8)
- emotion/mpnet: 显著为正 4 个 (其中 spaCy 类 0); top: polar_gap(48.6), vader_neg(48.2), vader_compound(36.8), vader_pos(26.0), avg_token_len(0.4)
- rotten_tomatoes/bge_small: 显著为正 1 个 (其中 spaCy 类 1); top: vader_compound(1.0), polar_gap(0.8), vader_pos(0.6), upper_ratio(0.3), vader_neg(0.2)
- rotten_tomatoes/minilm: 显著为正 4 个 (其中 spaCy 类 0); top: polar_gap(6.8), vader_compound(6.6), vader_pos(4.8), vader_neg(2.7), question_ratio(0.3)
- rotten_tomatoes/mpnet: 显著为正 4 个 (其中 spaCy 类 1); top: vader_compound(2.2), polar_gap(2.0), vader_pos(1.5), vader_neg(0.8), entity_density(0.3)

Spearman(U_j, 单特征增量 Δ_j) by task/model (U_linear):
| task            |   bge_small |   minilm |   mpnet |
|:----------------|------------:|---------:|--------:|
| cola            |        0.14 |     0.02 |   -0.07 |
| emotion         |        0.63 |    -0.01 |    0.23 |
| rotten_tomatoes |        0.19 |    -0.31 |   -0.17 |

### E4 标签等价: Z+M 在预算 b 的 logloss 相当于只用 Z 需要多少标注 (log-linear 插值, 取预算 1000 与 3000)
| task            | model     | view      |   budget |   risk(Z+M) |   risk(Z) | Z需要的标注数   |
|:----------------|:----------|:----------|---------:|------------:|----------:|:----------------|
| cola            | bge_small | Z+M_spacy |     1000 |      0.6434 |    0.6416 | 903             |
| cola            | bge_small | Z+M_spacy |     3000 |      0.6209 |    0.6203 | 2923            |
| cola            | bge_small | Z+M_all   |     1000 |      0.6439 |    0.6416 | 879             |
| cola            | bge_small | Z+M_all   |     3000 |      0.6213 |    0.6203 | 2863            |
| cola            | minilm    | Z+M_spacy |     1000 |      0.646  |    0.6454 | 956             |
| cola            | minilm    | Z+M_spacy |     3000 |      0.619  |    0.6186 | 2954            |
| cola            | minilm    | Z+M_all   |     1000 |      0.6464 |    0.6454 | 926             |
| cola            | minilm    | Z+M_all   |     3000 |      0.6197 |    0.6186 | 2863            |
| cola            | mpnet     | Z+M_spacy |     1000 |      0.6513 |    0.6511 | 995             |
| cola            | mpnet     | Z+M_spacy |     3000 |      0.5985 |    0.5991 | 3049            |
| cola            | mpnet     | Z+M_all   |     1000 |      0.6513 |    0.6511 | 996             |
| cola            | mpnet     | Z+M_all   |     3000 |      0.5983 |    0.5991 | 3072            |
| emotion         | bge_small | Z+M_spacy |     1000 |      0.3844 |    0.3853 | 1032            |
| emotion         | bge_small | Z+M_spacy |     3000 |      0.3513 |    0.3545 | 3397            |
| emotion         | bge_small | Z+M_all   |     1000 |      0.3666 |    0.3853 | 1944            |
| emotion         | bge_small | Z+M_all   |     3000 |      0.3345 |    0.3545 | >6400           |
| emotion         | minilm    | Z+M_spacy |     1000 |      0.4508 |    0.452  | 1048            |
| emotion         | minilm    | Z+M_spacy |     3000 |      0.4209 |    0.4241 | 3406            |
| emotion         | minilm    | Z+M_all   |     1000 |      0.405  |    0.452  | >6400           |
| emotion         | minilm    | Z+M_all   |     3000 |      0.3758 |    0.4241 | >6400           |
| emotion         | mpnet     | Z+M_spacy |     1000 |      0.5025 |    0.501  | 962             |
| emotion         | mpnet     | Z+M_spacy |     3000 |      0.4457 |    0.4483 | 3192            |
| emotion         | mpnet     | Z+M_all   |     1000 |      0.44   |    0.501  | 3653            |
| emotion         | mpnet     | Z+M_all   |     3000 |      0.39   |    0.4483 | >6400           |
| rotten_tomatoes | bge_small | Z+M_spacy |     1000 |      0.3637 |    0.3637 | 1005            |
| rotten_tomatoes | bge_small | Z+M_spacy |     3000 |      0.3506 |    0.3502 | 2911            |
| rotten_tomatoes | bge_small | Z+M_all   |     1000 |      0.3629 |    0.3637 | 1074            |
| rotten_tomatoes | bge_small | Z+M_all   |     3000 |      0.3497 |    0.3502 | 3143            |
| rotten_tomatoes | minilm    | Z+M_spacy |     1000 |      0.5356 |    0.5343 | 959             |
| rotten_tomatoes | minilm    | Z+M_spacy |     3000 |      0.5064 |    0.5063 | 2995            |
| rotten_tomatoes | minilm    | Z+M_all   |     1000 |      0.5249 |    0.5343 | 1446            |
| rotten_tomatoes | minilm    | Z+M_all   |     3000 |      0.4972 |    0.5063 | 4684            |
| rotten_tomatoes | mpnet     | Z+M_spacy |     1000 |      0.3654 |    0.3666 | 1079            |
| rotten_tomatoes | mpnet     | Z+M_spacy |     3000 |      0.3502 |    0.3505 | 3038            |
| rotten_tomatoes | mpnet     | Z+M_all   |     1000 |      0.3631 |    0.3666 | 1270            |
| rotten_tomatoes | mpnet     | Z+M_all   |     3000 |      0.3487 |    0.3505 | 3200            |

### 对 C 与 CV 种子的稳健性: Δ x1000 (按 task, view; 3 个 model 的中位数 [min,max])
|                                         |   median |   min |   max |
|:----------------------------------------|---------:|------:|------:|
| ('cola', 'Z+M_all', 0.003)              |     0.9  |  0.58 |  1.61 |
| ('cola', 'Z+M_all', 0.01)               |     1.31 |  0.47 |  1.63 |
| ('cola', 'Z+M_all', 0.03)               |     0.08 |  0.05 |  1.98 |
| ('cola', 'Z+M_all', 0.1)                |    -0.46 | -0.48 |  0.57 |
| ('cola', 'Z+M_spacy', 0.003)            |     1.06 |  1.05 |  1.82 |
| ('cola', 'Z+M_spacy', 0.01)             |     1.16 |  1    |  2.23 |
| ('cola', 'Z+M_spacy', 0.03)             |     1.25 |  0.63 |  1.88 |
| ('cola', 'Z+M_spacy', 0.1)              |     0.16 | -0.06 |  0.62 |
| ('emotion', 'Z+M_all', 0.003)           |    46.32 | 20.88 | 56.51 |
| ('emotion', 'Z+M_all', 0.01)            |    45.9  | 19.92 | 51.08 |
| ('emotion', 'Z+M_all', 0.03)            |    45.18 | 19.44 | 45.9  |
| ('emotion', 'Z+M_all', 0.1)             |    40.68 | 19.06 | 45.44 |
| ('emotion', 'Z+M_spacy', 0.003)         |     2.26 |  1.4  |  2.38 |
| ('emotion', 'Z+M_spacy', 0.01)          |     2.26 |  0.71 |  2.87 |
| ('emotion', 'Z+M_spacy', 0.03)          |     2.2  |  0.53 |  2.87 |
| ('emotion', 'Z+M_spacy', 0.1)           |     1.61 | -0.91 |  3.39 |
| ('rotten_tomatoes', 'Z+M_all', 0.003)   |     1.8  |  0.84 |  7.83 |
| ('rotten_tomatoes', 'Z+M_all', 0.01)    |     1.43 |  0.44 |  7.17 |
| ('rotten_tomatoes', 'Z+M_all', 0.03)    |     0.25 |  0.24 |  6.65 |
| ('rotten_tomatoes', 'Z+M_all', 0.1)     |     0.17 | -1.35 |  6.03 |
| ('rotten_tomatoes', 'Z+M_spacy', 0.003) |     0.22 |  0.19 |  0.44 |
| ('rotten_tomatoes', 'Z+M_spacy', 0.01)  |    -0.12 | -0.17 |  0.44 |
| ('rotten_tomatoes', 'Z+M_spacy', 0.03)  |    -0.92 | -1.02 |  0.02 |
| ('rotten_tomatoes', 'Z+M_spacy', 0.1)   |    -1.44 | -1.57 | -0.44 |

其中 CI 下界>0 的组合数 (每个 task 共 3 个 model):
|                                  |   0.003 |   0.01 |   0.03 |   0.1 |
|:---------------------------------|--------:|-------:|-------:|------:|
| ('cola', 'Z+M_all')              |       1 |      1 |      1 |     0 |
| ('cola', 'Z+M_spacy')            |       3 |      1 |      1 |     0 |
| ('emotion', 'Z+M_all')           |       3 |      3 |      3 |     3 |
| ('emotion', 'Z+M_spacy')         |       3 |      2 |      2 |     1 |
| ('rotten_tomatoes', 'Z+M_all')   |       2 |      1 |      1 |     1 |
| ('rotten_tomatoes', 'Z+M_spacy') |       0 |      0 |      0 |     0 |

CV 种子 1,2 (C=0.01) Δ x1000 中位数:
|                                  |     0 |     1 |     2 |
|:---------------------------------|------:|------:|------:|
| ('cola', 'Z+M_all')              |  1.31 |  0.66 |  0.84 |
| ('cola', 'Z+M_spacy')            |  1.16 |  1.24 |  1.23 |
| ('emotion', 'Z+M_all')           | 45.9  | 45.54 | 46.28 |
| ('emotion', 'Z+M_spacy')         |  2.26 |  2.61 |  2.05 |
| ('rotten_tomatoes', 'Z+M_all')   |  1.43 |  1.08 |  1.5  |
| ('rotten_tomatoes', 'Z+M_spacy') | -0.12 | -0.56 | -0.31 |