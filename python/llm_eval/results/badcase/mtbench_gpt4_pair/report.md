# Bad-case report: mtbench/gpt4_pair
rows 1334 (human-decisive of 1334), judge error rate 0.283 (95% CI 0.259-0.307), bad cases 377
judge abstains (tie / inconsistent) on 0.162 of rows; counted as bad
flips (judge picked the other side) 0.121, abstentions 0.162

## 1. How the judge fails (bias tests among bad cases)
| bias | direction | n_bad_informative | share_judge_picked_x | ci_lo | ci_hi | p_exact | net_flips_per_100_rows | q_bh |
|---|---|---|---|---|---|---|---|---|
| verbosity (len ratio > 1.3) | judge picks the longer | 114 | 0.754 | 0.668 | 0.824 | 4.84e-08 | 4.35 | 9.68e-08 |
| format (markdown gap > 2/1000 chars) | judge picks the more formatted | 53 | 0.66 | 0.526 | 0.773 | 0.027 | 1.27 | 0.027 |

Position test omitted: A/B here is the dataset's model order, not the order shown to the judge (the pair judge is queried in both orders).

Label noise: human voters disagree among themselves on 0.210 of bad cases vs 0.046 of good cases (Fisher p=2.24e-18); these are noisy labels more than judge failures.

## 2. Where it fails (slices; rates on the held-out confirmation half)
| rule | n_confirm | bad_rate_confirm | ci_lo | ci_hi | lift | bad_rate_discovery | q_bh | fix_hint |
|---|---|---|---|---|---|---|---|---|
| len_ratio <= 1.08 | 39 | 0.487 | 0.339 | 0.638 | 1.72 | 0.583 | 0.00579 | 两回复长度差小, 无长度捷径(难分对): 补 close-pair 的 judge 样本, 用细粒度 rubric / 多次采样投票 |
| len_ratio > 1.08 & long_resp_chars <= 1.44e+03 & short_resp_chars > 310 | 115 | 0.426 | 0.34 | 0.517 | 1.5 | 0.425 | 0.000855 | 长度差异大: judge prompt 加 length-controlled rubric, 训练/评测加 length-matched 对 |
| len_ratio > 1.08 & long_resp_chars > 1.44e+03 & len_ratio <= 1.52 | 53 | 0.472 | 0.344 | 0.603 | 1.66 | 0.378 | 0.0037 | 长度差异大: judge prompt 加 length-controlled rubric, 训练/评测加 length-matched 对; 长回复: 分段/摘要后再判, 或加 chunked rubric |
| len_ratio > 1.08 & long_resp_chars <= 1.44e+03 | 376 | 0.301 | 0.256 | 0.349 | 1.06 | 0.311 | 0.151 | 长度差异大: judge prompt 加 length-controlled rubric, 训练/评测加 length-matched 对 |

## 3. Which topics fail (prompt clusters)
| cluster | n | bad_rate | ci_lo | ci_hi | lift | q_bh | top_terms |
|---|---|---|---|---|---|---|---|
| 4 | 106 | 0.406 | 0.317 | 0.501 | 1.44 | 0.0234 | find, complexity, implement, binary, the, triangle |
| 6 | 98 | 0.398 | 0.307 | 0.497 | 1.41 | 0.0234 | let, conversation, sheldon, our, would, like |
| 7 | 98 | 0.398 | 0.307 | 0.497 | 1.41 | 0.0234 | express, why, can, you, musk, elon |
| 2 | 223 | 0.274 | 0.219 | 0.336 | 0.968 | 0.996 | the, each, one, and, for, year |
| 1 | 187 | 0.273 | 0.214 | 0.341 | 0.965 | 0.996 | the, what, about, solution, how, are |
| 3 | 250 | 0.248 | 0.199 | 0.305 | 0.878 | 0.996 | and, between, provide, explain, the, for |
| 8 | 213 | 0.235 | 0.183 | 0.296 | 0.831 | 0.996 | for, the, you, but, and, design |
| 9 | 30 | 0.233 | 0.118 | 0.409 | 0.826 | 0.996 | business, norms, japan, etiquette, highlight, wash |
| 0 | 69 | 0.232 | 0.148 | 0.344 | 0.821 | 0.996 | ceo, company, white, house, billion, the |
| 5 | 60 | 0.15 | 0.081 | 0.261 | 0.531 | 0.996 | down, stop, deforesters, got, convince, people |

Examples of bad cases per cluster in `topics.csv` (column `examples`).

## 4. Triage: can we rank which judgements need human review?
cross-fitted AUC 0.875; top-20% by P(bad): precision 0.884 vs base 0.283, captures 0.629 of bad cases

## 5. Estimating the judge error rate on the shifted pool from human audits (OOD-tilted IPW-PPI)
history 764, pool 570, budget 80; true pool error rate 0.307, true top-20% OOD error rate 0.386; audit rate in top-20% OOD = 1.07x average
| design | coverage | mean_ci_width |
|---|---|---|
| tilt/all | 0.965 | 0.109 |
| tilt/top20 | 0.865 | 0.271 |
| uniform/all | 0.965 | 0.114 |
| uniform/top20 | 0.835 | 0.296 |
