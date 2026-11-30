**leaf**: 显著 6/30; top 8 (Δ x1e4 MSE | corr(M,y) | corr(M,|y|)): vader_neg(13.9|-0.44|0.26); polar_gap(12.6|0.37|-0.13); neg_ratio(11.1|-0.30|0.17); vader_compound(6.5|0.31|-0.17); punct_ratio(4.4|-0.11|0.15); vader_pos(3.1|0.13|0.05); avg_dep_distance(1.1|-0.28|0.07); contrast_ratio(0.7|-0.13|0.06)
**mpnet**: 显著 16/30; top 8 (Δ x1e4 MSE | corr(M,y) | corr(M,|y|)): vader_neg(22.3|-0.44|0.26); polar_gap(17.3|0.37|-0.13); neg_ratio(15.4|-0.30|0.17); vader_compound(10.3|0.31|-0.17); avg_dep_distance(5.3|-0.28|0.07); punct_ratio(4.6|-0.11|0.15); token_count(3.5|-0.27|0.03); avg_sent_len(3.2|-0.25|0.01)

句长分位 -> mean|y|, sd(y):
| text         |   abs_mean |   y_sd |
|:-------------|-----------:|-------:|
| (3.999, 8.0] |      0.196 |  0.258 |
| (8.0, 13.0]  |      0.171 |  0.234 |
| (13.0, 20.0] |      0.158 |  0.215 |
| (20.0, 32.0] |      0.159 |  0.209 |
| (32.0, 80.0] |      0.197 |  0.225 |