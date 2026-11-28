# OOD-guided active evaluation

Estimate a pool-level metric (judge score, accuracy, ...) with a fixed human-audit budget.

```python
from ood_eval import active_evaluation
res = active_evaluation(X, ood_score, audit=lambda i: human_eval(i), budget=200, ood_lambda=0.1)
res["estimate"], res["ci"], res["proxy_model"], res["allocation"]
```

`X`: per-item meta-features (hand-built is fine: length, topic, model id, judge score ...).
`audit(i)`: returns the human metric of item `i`. Use `bounded=(0, 1)` for 0/1 outcomes.

## Algorithm

1. Split the pool into `K` strata by OOD score; audit `pilot` random items per stratum.
2. Proxy selection: among constant / ridge / RF on `[X, ood]`, pick the lowest 5-fold CV residual variance on the pilot (falls back to constant unless the best beats it by 5%).
3. Allocation: greedy, `argmin_k [-g_k - lambda * ood_k]`, `g_k` = relative variance gain of one more audit in stratum k. `lambda = 0` is Neyman.
4. Stratified difference (PPI) estimator `mean(proxy) + sum_pilot(r)/N + sum_k W_k * mean_k(r)`, with shrunk per-stratum variances, finite-population correction and a t interval.

Validity: sampling is uniform within strata with sizes fixed after the pilot, so the estimator is design-unbiased for any proxy and any `lambda`; those only move the variance. The estimand is the mean over the N-item pool.

## Benchmark

`python3 -m ood_eval.benchmark --reps 300 --jobs 2 --out results_ood` (4 simulated pools, budgets 100/300, 300 reps). Results in `results_ood/summary.csv`: coverage, CI width, RMSE, share of audits in the top-20% OOD items, width relative to simple random sampling.

### Results (300 reps, nominal 95%; width relative to simple random sampling)

| | budget 100 | budget 300 |
|---|---|---|
| continuous outcome, proxy useful | 1.09-1.13x (worse: pilot uses 50 audits) | 0.80x |
| binary outcome, weak proxy | 1.3-1.5x (worse) | 1.0-1.1x |
| coverage | 0.92-0.97 | 0.92-0.98 |

- The gain comes from the proxy (meta-features), not from the allocation: Neyman vs proportional allocation is within 3%.
- `lambda <= 0.5` costs nothing in width and raises the top-20%-OOD audit share from 0.20 to ~0.23-0.29; `lambda = 1` lets OOD dominate and widens the CI 1.5-3x.
- With a small budget the 50-item pilot is the bottleneck; use a smaller `K`/`pilot` or better meta-features.
