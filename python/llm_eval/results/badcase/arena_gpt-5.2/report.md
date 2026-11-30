# Bad-case report: arena/gpt-5.2
rows 876 (human-decisive of 876), judge error rate 0.439 (95% CI 0.407-0.473), bad cases 385
flips (judge picked the other side) 0.439, abstentions 0.000

## 1. How the judge fails (bias tests among bad cases)
| bias | direction | n_bad_informative | share_judge_picked_x | ci_lo | ci_hi | p_exact | net_flips_per_100_rows | q_bh |
|---|---|---|---|---|---|---|---|---|
| position | judge picks A | 385 | 0.545 | 0.496 | 0.594 | 0.083 | 4 | 0.083 |
| verbosity (len ratio > 1.3) | judge picks the longer | 328 | 0.293 | 0.246 | 0.344 | 3.9e-14 | -15.5 | 1.17e-13 |
| format (markdown gap > 2/1000 chars) | judge picks the more formatted | 308 | 0.416 | 0.362 | 0.471 | 0.00359 | -5.94 | 0.00539 |

## 2. Where it fails (slices; rates on the held-out confirmation half)
| rule | n_confirm | bad_rate_confirm | ci_lo | ci_hi | lift | bad_rate_discovery | q_bh | fix_hint |
|---|---|---|---|---|---|---|---|---|
| grp_pro <= 0.5 & short_resp_chars > 1.71e+03 & prompt_chars <= 213 | 55 | 0.455 | 0.33 | 0.585 | 1.04 | 0.776 | 0.566 | 按 topic / 分组补 judge 的 few-shot 与 SFT 数据 |
| grp_pro <= 0.5 & short_resp_chars > 1.71e+03 | 82 | 0.451 | 0.348 | 0.559 | 1.03 | 0.663 | 0.566 | 按 topic / 分组补 judge 的 few-shot 与 SFT 数据 |
| grp_pro <= 0.5 & short_resp_chars <= 1.71e+03 & digit_frac > 0.0325 | 30 | 0.433 | 0.274 | 0.608 | 0.989 | 0.692 | 0.595 | 有一方回复很短: 增加简短正确 vs 冗长回答的 judge 对比样本; 数学/数值题: 给 judge 参考答案或程序化校验 |
| grp_pro <= 0.5 | 284 | 0.472 | 0.415 | 0.53 | 1.08 | 0.497 | 0.172 | 按 topic / 分组补 judge 的 few-shot 与 SFT 数据 |
| grp_pro > 0.5 & md_gap <= 3.33 | 32 | 0.5 | 0.336 | 0.664 | 1.14 | 0.5 | 0.566 | 格式接近: 差异在内容细节, 需要事实/推理核验 |

## 3. Which topics fail (prompt clusters)
| cluster | n | bad_rate | ci_lo | ci_hi | lift | q_bh | top_terms |
|---|---|---|---|---|---|---|---|
| 2 | 24 | 0.625 | 0.427 | 0.788 | 1.42 | 0.251 | się, nie, jest, jak, dla, czy |
| 0 | 10 | 0.5 | 0.237 | 0.763 | 1.14 | 0.866 | как, мне, что, период, так, быть |
| 1 | 748 | 0.44 | 0.405 | 0.476 | 1 | 0.866 | the, and, how, for, that, can |
| 7 | 25 | 0.4 | 0.234 | 0.593 | 0.91 | 0.886 | ist, für, die, der, das, ich |
| 3 | 59 | 0.373 | 0.261 | 0.5 | 0.848 | 0.886 | what, the, are, for, and, best |

Examples of bad cases per cluster in `topics.csv` (column `examples`).

## 4. Triage: can we rank which judgements need human review?
cross-fitted AUC 0.689; top-20% by P(bad): precision 0.608 vs base 0.439, captures 0.278 of bad cases

## 5. Estimating the judge error rate on the shifted pool from human audits (OOD-tilted IPW-PPI)
history 435, pool 441, budget 40; true pool error rate 0.433, true top-20% OOD error rate 0.489; audit rate in top-20% OOD = 1.13x average
| design | coverage | mean_ci_width |
|---|---|---|
| tilt/all | 0.96 | 0.296 |
| tilt/top20 | 0.985 | 0.742 |
| uniform/all | 0.96 | 0.296 |
| uniform/top20 | 0.995 | 0.824 |
