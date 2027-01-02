# PO-risk in RLVR and the full RF PO-risk FSDS benchmark

Code: `python/fsds_porisk_rf.py`, `python/run_porisk_rf_benchmark.py`, `rlvr_porisk/`.
Hardware: 4 CPU cores, no GPU.

## 1. FSDS with the PO-risk, all nuisance models random forests

Outcome models mu0/mu1, propensity pi, pseudo-outcome model tau and the
conditional models nu_j are all random forests. Selection F1 at k = #true
shifted features and selection AUC. 5 reps per cell.

Synthetic DGPs (`synthetic_DGP.py`, p = 20):

| shift | PermuCATE on PO-risk (RF) F1 / AUC | LOCO on PO-risk (RF) F1 / AUC | RF domain classifier F1 / AUC |
|---|---|---|---|
| linear concept drift | **0.87 / 0.98** | 0.73 / 0.87 | 0.20 / 0.58 |
| nonlinear concept drift | **1.00 / 1.00** | 0.95 / 0.95 | 0.30 / 0.59 |
| linear covariate shift | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| nonlinear covariate shift | 0.95 / 0.95 | 0.95 / 0.95 | 1.00 / 1.00 |

7 tabular datasets (adult, bank32nh, cpu, elevators, house16H, kin, pol;
Ail skipped, p = 2) with injected concept drift on 30% of the features:

| injected drift | PermuCATE on PO-risk (RF) | LOCO on PO-risk (RF) | RF domain classifier |
|---|---|---|---|
| linear | 0.57 / 0.76 | **0.58** / 0.72 | 0.26 / 0.43 |
| nonlinear (sin + quadratic) | **0.84 / 0.92** | 0.77 / 0.88 | 0.32 / 0.56 |
| nonlinear interaction | **0.86 / 0.94** | 0.79 / 0.89 | 0.62 / 0.75 |

Per-run rows: `porisk_rf/metrics_{synthetic,tabular}.csv`.

## 2. PO-risk inside RLVR (GRPO), source A -> target B

Qwen2.5-0.5B-Instruct + LoRA, 120 GRPO steps (8 prompts x 8 samples),
exact-match verifiable reward; method details in `rlvr_porisk/README.md`.
p_B = mean probability of reward 1 on the 400-item target eval set; "final" =
mean of the last 3 evaluations; "steps to match" = first step at which the
seed-averaged smoothed p_B reaches the uniform arm's peak.

| pair (A -> B) | arm | seeds | p_B step 0 | p_B final | acc_B final | steps to match uniform peak p_B |
|---|---|---|---|---|---|---|
| ARC-Easy -> ARC-Challenge | uniform | 2 | 0.403 | 0.455 | 0.454 | 90 |
| | cov_iw | 1 | 0.398 | 0.468 | 0.474 | 110 |
| | **porisk** | 2 | 0.399 | **0.472** | **0.476** | 100 |
| CommonsenseQA -> ARC-Challenge | uniform | 2 | 0.399 | 0.427 | 0.425 | 50 |
| | cov_iw | 1 | 0.384 | 0.437 | 0.437 | 110 |
| | **porisk** | 2 | 0.399 | **0.439** | **0.441** | **20** |
| MMLU STEM -> humanities | uniform | 2 | 0.347 | 0.366 | 0.370 | 120 |
| | **cov_iw** | 1 | 0.346 | **0.395** | **0.404** | 90 |
| | porisk | 2 | 0.347 | 0.355 | 0.356 | not reached |
| SWE-bench train repos -> test repos (file localization) | **uniform** | 1 | 0.300 | **0.802** | **0.804** | 80 |
| | cov_iw | 1 | 0.301 | 0.791 | 0.792 | not reached |
| | porisk | 1 | 0.300 | 0.793 | 0.798 | not reached |

Per-seed final p_B (uniform / porisk): ARC 0.456 / 0.479 and 0.455 / 0.465;
CSQA->ARC 0.441 / 0.438 and 0.412 / 0.440; MMLU 0.375 / 0.364 and
0.357 / 0.346; SWE 0.802 / 0.793.

Curves: `rlvr/curves.png`. Noise floor: bf16 CPU inference changes step-0
p_B by up to ~0.01 between identical models; a 400-item eval has a standard
error of ~0.025 on accuracy.

FSDS diagnostics inside the porisk arm (mean over refreshes, `rlvr/fsds_diagnostics.csv`):

| pair | PO-risk | Var(phi) | PO-R^2 | rho | DR gap E[reward B - A given X] |
|---|---|---|---|---|---|
| ARC-E -> ARC-C | 0.925 | 0.885 | -0.044 | 0.000 | -0.171 |
| CSQA -> ARC-C | 0.252 | 0.244 | -0.031 | 0.000 | +0.013 |
| MMLU STEM -> hum | 0.812 | 0.799 | -0.014 | 0.009 | -0.011 |
| SWE train -> test | 0.365 | 0.353 | -0.044 | 0.000 | -0.013 |

## 3. Progressive fine-tuning (one policy, stage by stage)

CommonsenseQA -> ARC-Easy -> MMLU STEM -> SWE-bench train (30 GRPO steps per
stage), evaluated after each stage on 150-item target sets (p shown).

| after stage | arm | ARC-Challenge | MMLU humanities | SWE-bench test loc. | CommonsenseQA |
|---|---|---|---|---|---|
| base | - | 0.428 | 0.357 | 0.297 | 0.474 |
| 1 CSQA | uniform / porisk | 0.446 / 0.459 | 0.397 / 0.394 | 0.318 / 0.357 | 0.525 / 0.533 |
| 2 ARC-Easy | uniform / porisk | 0.514 / 0.501 | 0.409 / 0.412 | 0.338 / 0.436 | 0.499 / 0.550 |
| 3 MMLU STEM | uniform / porisk | 0.500 / 0.509 | 0.422 / 0.426 | 0.519 / 0.559 | 0.522 / 0.527 |
| 4 SWE train | uniform / porisk | 0.500 / 0.507 | 0.418 / 0.424 | 0.732 / 0.723 | 0.533 / 0.535 |

## Takeaways

- RF PO-risk FSDS recovers concept-drift features far better than the RF
  domain classifier (tabular nonlinear F1 0.84 vs 0.32) and costs ~40 s per
  dataset at n = 2000.
- In RLVR the PO-risk weighting helped on ARC-Easy -> ARC-Challenge (both
  seeds) and reached the uniform peak in fewer steps on CSQA -> ARC-Challenge
  (20 vs 50, driven by one weak uniform seed), but was worse on MMLU and tied
  on SWE-bench. It is not a consistent "same performance with fewer steps" win
  at this scale, and its scoring passes cost ~1.7x the model compute.
- PO-R^2 <= 0 in every pair: with ~500 scored prompts the per-prompt DR
  pseudo-outcome is dominated by noise, so the RF pseudo-outcome model never
  beats a constant shift and the gate keeps rho ~ 0. The weighting therefore
  acts through the FSDS-selected density ratio and the reward-headroom term,
  not through tau.
- Cross-scenario transfer is large: RL on CSQA / ARC / MMLU alone moved
  SWE-bench test localization from 0.30 to 0.52-0.56 before any SWE training.

Limitations: single-letter answers (no chain of thought), a 0.5B model,
1-2 seeds, SWE-bench used as file localization rather than the patch harness.
