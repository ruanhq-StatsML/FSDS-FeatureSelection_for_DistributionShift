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

## Real datasets (`python3 -m ood_eval.realdata [--mode hist]`)

Task: a HistGradientBoosting model is trained on a source slice, the pool is a shifted slice (adult: age<=35 -> >35; bank: age<=40 -> rest; electricity: first 8k rows -> rows 30k+; magic: feature-0 median split; california: south -> north). Audit = loss of the item (0/1 error, squared error for california). 100-300 repeated audit draws, pool fixed. Feature sets: Judge (model confidence/prediction), Ctx (raw features), +OOD (kNN distance to train), +DC (domain-classifier score), All.

- `--mode pilot` (`results_ood_real/summary.csv`): proxy fitted only on the current pilot audits (50). Width vs SRS is 1.0-1.2x at budgets <= 400 even where the oracle OOF variance saving is 30-45%: 50 labels cannot learn the proxy.
- `--mode hist` (`hist_*.csv`): proxy trained on 1000 previously audited items (free in practice), eval pool = rest. 95% CI width relative to SRS, budget 100 / 400:

| | adult | bank | california | electricity | magic |
|---|---|---|---|---|---|
| PPI[Judge] | 0.93 | 0.93 | 1.02 | 0.97 | 0.99 |
| PPI[Ctx] | 0.97 | 0.91 | 0.83 | 0.83 | 0.87 |
| PPI[All] | 0.96 | 0.91 | 0.83 | 0.82 | 0.76 |
| ActiveInf-v[All] (learned variance model) | 0.90 | 0.72 | 0.71 | 0.75 | 0.67 |

Audits saved to match SRS's width at 200 audits (`hist_savings.csv`): ActiveInf-v 22% / 48% / 50% / 42% / 53%; PPI[All] 7% / 17% / 33% / 32% / 40%.
Coverage stays 0.92-0.97 at 95%; mean calibration gap over {50,80,90,95,99}% is 0.012-0.016 vs 0.020 for SRS.
Adding OOD / DC on top of Ctx changes width by <=0.01; the gain of `All` over `Ctx` comes from the model's own confidence/prediction (Judge). The OOD regulariser does not help estimation.

### PPI + OOD allocation with the historical proxy (`--mode hist`, 300 reps)

Same 1000-item historical proxy, K=10 OOD strata, budgets 100-800. 95% CI width vs SRS at budget 200:

| | adult | bank | california | electricity | magic |
|---|---|---|---|---|---|
| PPI[All] (SRS correction) | 0.96 | 0.91 | 0.82 | 0.82 | 0.76 |
| Neyman on OOD strata | 0.96 | 0.89 | 0.83 | 0.81 | 0.77 |
| OOD lambda=0.1 / 0.5 on OOD strata | same (+-0.02) | same | same | same | same |
| OOD lambda=1.0 | 1.2-3.8x | | | | |
| ActiveInf-v (Poisson, p ~ sqrt(v(X))) | 0.88 | 0.72 | 0.74 | 0.76 | 0.68 |

OOD-strata allocation = PPI[All] (OOD does not explain residual variance here); lambda <= 0.5 costs nothing and moves the top-20%-OOD audit share from 0.20 to 0.20-0.29; lambda = 1 sends ~88% of audits to the top strata and widens the CI. Coverage 0.947-0.949 for all lambda <= 0.5. The gain over PPI comes from sampling probabilities driven by the learned variance model v(X) (ActiveInf-v); coarse strata on v(X) do not reproduce it.

### OOD score directly as a sampling weight (hist proxy, budget 200, width vs SRS)

Poisson sampling with p_i proportional to w_i, IPW-PPI estimator.

| w_i | adult | bank | california | electricity | magic |
|---|---|---|---|---|---|
| sqrt(v(X)) | 0.88 | 0.72 | 0.73 | 0.76 | 0.68 |
| sqrt(v(X)) * (1 + 1*ood_rank) | 0.89 | 0.74 | 0.77 | 0.78 | 0.71 |
| sqrt(v(X)) * (1 + 4*ood_rank) | 0.94 | 0.80 | 0.83 | 0.83 | 0.75 |
| (1 + 1*ood_rank) only | 0.98 | 0.90 | 0.83 | 0.84 | 0.78 |
| (1 + 4*ood_rank) only | 1.08 | 0.94 | 0.86 | 0.92 | 0.82 |

Spearman(OOD score, |residual|) is -0.18 to 0.26 across the five datasets, vs 0.44-0.82 for sqrt(v(X)): the OOD score barely predicts where the proxy is wrong, so tilting weights toward it only costs variance (0.01-0.06 width at tilt 0.5-1). Coverage stays 0.94-0.95. Use it as a "more audits on high-drift items" constraint, not as a variance reducer.

### OOD weight and coverage of the high-OOD subgroup (`--mode subgroup`, budget 200, 300 reps)

Poisson sampling p_i ~ w_i, IPW-PPI estimator, normal CI, hist proxy. Targets: overall mean, top-20% OOD mean, each OOD decile mean.

| w_i | audits in top-20% OOD (of ~40 under uniform) | top-20% CI width vs PPI uniform | overall width vs PPI uniform | top-20% coverage |
|---|---|---|---|---|
| uniform | 40 | 1.00 | 1.00 | 0.94-0.96 |
| sqrt(v) | 35-56 | 0.70-1.00 | 0.77-0.98 | 0.94-0.97 |
| sqrt(v) * (1 + 1*ood) | 44-68 | 0.61-0.86 | 0.80-1.00 | 0.91-0.96 |
| sqrt(v) * (1 + 4*ood) | 54-78 | 0.55-0.78 | 0.83-1.00 | 0.92-0.96 |
| uniform * (1 + 4*ood) | 61 | 0.77-0.82 | 1.01-1.13 | 0.94-0.96 |
| SRS, no proxy | 40 | 1.08-2.26 | 1.15-1.62 | 0.90-0.93 |

(ranges over adult / bank / california / electricity / magic.) The OOD tilt puts 1.4-2x more audits on the high-OOD items and narrows their CI by 15-45%, with overall coverage 0.91-0.97 and overall width within about +-5% of sqrt(v) alone. Caveat: strong tilt (>=4) starves the lowest-OOD deciles; worst-decile coverage drops from 0.82-0.93 to 0.61-0.70 on bank (normal CI with ~10 audits per decile). Tilt 1-4 with a minimum per-item probability is the usable range.

### Re-tuned weights: mix with uniform (`ood_eval.sampling_probs`)

`p = budget * [alpha/N + (1-alpha) * w/sum(w)], w = sqrt(v(X)) * (1 + lam * ood_rank). Budget 200, 300 reps; width ratios are vs PPI uniform, range over the 5 datasets.

| design | top-20% OOD width | overall width | audits in top-20% (uniform: 40) | worst-decile coverage (uniform: 0.85-0.93) |
|---|---|---|---|---|
| lam=1, alpha=0 | 0.62-0.89 | 0.80-1.00 | 44-69 | 0.73-0.94 |
| lam=1, alpha=0.3 | 0.69-0.92 | 0.77-1.00 | 43-60 | 0.79-0.92 |
| lam=1, alpha=0.5 | 0.76-0.92 | 0.77-1.00 | 42-54 | 0.82-0.93 |
| lam=4, alpha=0.3 | 0.64-0.84 | 0.77-1.04 | 49-68 | 0.75-0.92 |

Top-20% coverage 0.90-0.96 throughout. Mixing with uniform keeps 60-80% of the high-OOD gain and pulls worst-decile coverage back toward the uniform design (bank: 0.71 -> 0.82). Default: lam=1, alpha=0.3-0.5.

Proxy trained only on near-source items (`--region low_ood`, proxy and v(X) never see the high-OOD half): the same ordering holds. Top-20% CI width vs uniform: sqrt(v) alone 0.83-0.98, with OOD tilt (lam=4) 0.66-0.81; coverage of the high-OOD subgroup stays 0.92-0.97, whereas the no-proxy SRS drops to 0.85-0.90 there. The IPW-PPI estimate stays valid because inclusion probabilities are known; OOD weights supply the information the near-source variance model lacks.
