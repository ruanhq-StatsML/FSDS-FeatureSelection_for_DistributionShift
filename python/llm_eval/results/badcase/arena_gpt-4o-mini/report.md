# Bad-case report: arena/gpt-4o-mini
rows 876 (human-decisive of 876), judge error rate 0.374 (95% CI 0.343-0.407), bad cases 328
flips (judge picked the other side) 0.374, abstentions 0.000

## 1. How the judge fails (bias tests among bad cases)
| bias | direction | n_bad_informative | share_judge_picked_x | ci_lo | ci_hi | p_exact | net_flips_per_100_rows | q_bh |
|---|---|---|---|---|---|---|---|---|
| position | judge picks A | 328 | 0.598 | 0.544 | 0.649 | 0.000486 | 7.31 | 0.000486 |
| verbosity (len ratio > 1.3) | judge picks the longer | 275 | 0.749 | 0.695 | 0.797 | 5.19e-17 | 15.6 | 1.56e-16 |
| format (markdown gap > 2/1000 chars) | judge picks the more formatted | 269 | 0.699 | 0.642 | 0.751 | 5.77e-11 | 12.2 | 8.66e-11 |

## 2. Where it fails (slices; rates on the held-out confirmation half)
| rule | n_confirm | bad_rate_confirm | ci_lo | ci_hi | lift | bad_rate_discovery | q_bh | fix_hint |
|---|---|---|---|---|---|---|---|---|
| len_ratio <= 2.82 & prompt_chars > 190 & long_resp_chars <= 5.67e+03 | 56 | 0.482 | 0.357 | 0.61 | 1.29 | 0.685 | 0.0783 | 两回复长度差小, 无长度捷径(难分对): 补 close-pair 的 judge 样本, 用细粒度 rubric / 多次采样投票 |
| len_ratio <= 2.82 & prompt_chars > 190 | 80 | 0.463 | 0.357 | 0.571 | 1.24 | 0.582 | 0.0783 | 两回复长度差小, 无长度捷径(难分对): 补 close-pair 的 judge 样本, 用细粒度 rubric / 多次采样投票 |
| len_ratio <= 2.82 | 243 | 0.44 | 0.379 | 0.503 | 1.18 | 0.462 | 0.00587 | 两回复长度差小, 无长度捷径(难分对): 补 close-pair 的 judge 样本, 用细粒度 rubric / 多次采样投票 |
| len_ratio <= 2.82 & prompt_chars <= 190 & prompt_chars <= 58.5 | 80 | 0.438 | 0.334 | 0.547 | 1.17 | 0.494 | 0.148 | 两回复长度差小, 无长度捷径(难分对): 补 close-pair 的 judge 样本, 用细粒度 rubric / 多次采样投票 |
| len_ratio > 2.82 & prompt_chars <= 23.5 | 21 | 0.19 | 0.0767 | 0.4 | 0.509 | 0.583 | 0.982 | 长度差异大: judge prompt 加 length-controlled rubric, 训练/评测加 length-matched 对 |
| len_ratio <= 2.82 & prompt_chars <= 190 | 163 | 0.429 | 0.356 | 0.506 | 1.15 | 0.406 | 0.0783 | 两回复长度差小, 无长度捷径(难分对): 补 close-pair 的 judge 样本, 用细粒度 rubric / 多次采样投票 |

## 3. Which topics fail (prompt clusters)
| cluster | n | bad_rate | ci_lo | ci_hi | lift | q_bh | top_terms |
|---|---|---|---|---|---|---|---|
| 2 | 24 | 0.5 | 0.314 | 0.686 | 1.34 | 0.708 | się, nie, jest, jak, dla, czy |
| 3 | 59 | 0.39 | 0.276 | 0.517 | 1.04 | 0.794 | what, the, are, for, and, best |
| 1 | 748 | 0.374 | 0.34 | 0.41 | 1 | 0.794 | the, and, how, for, that, can |
| 7 | 25 | 0.36 | 0.202 | 0.555 | 0.961 | 0.794 | ist, für, die, der, das, ich |
| 0 | 10 | 0.2 | 0.0567 | 0.51 | 0.534 | 0.937 | как, мне, что, период, так, быть |

Examples of bad cases per cluster in `topics.csv` (column `examples`).

## 4. Triage: can we rank which judgements need human review?
cross-fitted AUC 0.614; top-20% by P(bad): precision 0.494 vs base 0.374, captures 0.265 of bad cases

## 5. Estimating the judge error rate on the shifted pool from human audits (OOD-tilted IPW-PPI)
history 435, pool 441, budget 40; true pool error rate 0.383, true top-20% OOD error rate 0.420; audit rate in top-20% OOD = 1.14x average
| design | coverage | mean_ci_width |
|---|---|---|
| tilt/all | 0.97 | 0.316 |
| tilt/top20 | 0.99 | 0.78 |
| uniform/all | 0.96 | 0.316 |
| uniform/top20 | 0.985 | 0.886 |
