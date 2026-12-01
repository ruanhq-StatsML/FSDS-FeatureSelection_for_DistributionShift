# PPI horse race on the repo's data

Section 7 of `PPI_Variants_and_OOD_Evaluation.md` on ChronoBerg, emotion and Chatbot Arena. One file, `horserace.py` (~170 lines); `python horserace.py` runs everything (~2 min on 4 cores), per-task CSVs go to `results/`.

完整 writeup: [writeup.pdf](writeup.pdf) (`writeup.tex`, tables from `make_tables.py`)。

每个策略的方差公式、oracle 预测与模拟的对照 (mean |gap| 0.006) 见 [DERIVATION.md](DERIVATION.md) (`python theory.py`)。

## Protocol
- Estimand: mean human label of a fixed, shifted evaluation pool; truth = full pool mean. 200 random audit draws per cell, same (expected) budget for every strategy, 95% t intervals.
- Every strategy is a surrogate x sampling design, evaluated with one Hajek-corrected PPI estimator (centred variance, finite-population via `1 - pi`), also for the top-20% OOD subgroup. Definitions are in the docstring.
- Tasks: `chrono_time` (history = time < 8; judge = ridge probe on MiniLM), `emotion_length` (history = shortest 60%; judge = logistic probe), `arena_*` (3 Arena pairs pooled, first half = history; real gpt-4o-mini / gpt-5.2 verdicts, MultiPPI uses both). Text-task judges are stand-ins; only arena has real judge/human pairs.
- `S` = out-of-fold domain-classifier P(pool | emb, meta), one cross-fit for history and pool. `[cv]` = surrogate fitted on the current audits (cross-fit ridge); `[hist]` = fitted on history (HistGB), valid for any drift because the audits correct it.

## CI width relative to Human-only

| strategy | chrono_time B=100 | chrono_time B=300 | emotion_length B=100 | emotion_length B=300 | arena_time B=40 | arena_time B=100 | arena_prompt_len B=40 | arena_prompt_len B=100 |
|---|---|---|---|---|---|---|---|---|
| Human-only | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| PPI | 0.84 | 0.85 | 0.80 | 0.80 | 1.28 | 1.26 | 1.29 | 1.29 |
| PPI++ | 0.83 | 0.84 | 0.79 | 0.79 | 0.99 | 0.99 | 0.99 | 1.00 |
| MultiPPI | - | - | - | - | 0.96 | 0.98 | 0.96 | 0.98 |
| RePPI[cv] | 0.88 | 0.85 | 0.84 | 0.80 | 0.99 | 0.99 | 0.99 | 0.98 |
| RePPI[hist] | 0.81 | 0.82 | 0.82 | 0.82 | 0.97 | 0.98 | 0.98 | 0.99 |
| Meta-RePPI[cv] | 0.85 | 0.81 | 0.83 | 0.79 | 0.99 | 0.99 | 0.99 | 0.99 |
| Meta-RePPI[hist] | 0.74 | 0.75 | 0.76 | 0.75 | 0.99 | 0.99 | 0.98 | 0.99 |
| OOD-RePPI[cv] | 0.85 | 0.80 | 0.83 | 0.79 | 0.99 | 0.99 | 0.99 | 0.99 |
| OOD-RePPI[hist] | 0.73 | 0.75 | 0.75 | 0.75 | 0.99 | 1.00 | 0.98 | 0.99 |
| StratPPI-prop | 0.83 | 0.84 | 0.80 | 0.79 | 0.97 | 0.98 | 0.97 | 0.99 |
| StratPPI-ney | 0.83 | 0.84 | 0.80 | 0.79 | 0.97 | 0.98 | 0.98 | 1.00 |
| Robust-Active PPI | 0.74 | 0.74 | 0.73 | 0.72 | 1.06 | 1.06 | 1.02 | 1.03 |
| Active OOD-RePPI | 0.73 | 0.74 | 0.72 | 0.72 | 1.09 | 1.08 | 1.00 | 1.03 |

Top-20% OOD subgroup width relative to Human-only:

| strategy | chrono_time B=100 | chrono_time B=300 | emotion_length B=100 | emotion_length B=300 | arena_time B=40 | arena_time B=100 | arena_prompt_len B=40 | arena_prompt_len B=100 |
|---|---|---|---|---|---|---|---|---|
| Human-only | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| PPI | 0.87 | 0.88 | 0.82 | 0.81 | 1.26 | 1.28 | 1.27 | 1.29 |
| PPI++ | 0.86 | 0.87 | 0.81 | 0.80 | 0.99 | 1.00 | 0.99 | 1.00 |
| MultiPPI | - | - | - | - | 0.97 | 0.99 | 0.99 | 0.99 |
| RePPI[cv] | 0.93 | 0.89 | 0.85 | 0.82 | 1.00 | 1.00 | 1.00 | 1.00 |
| RePPI[hist] | 0.87 | 0.89 | 0.82 | 0.82 | 0.94 | 0.95 | 0.98 | 0.98 |
| Meta-RePPI[cv] | 0.87 | 0.82 | 0.83 | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 |
| Meta-RePPI[hist] | 0.79 | 0.81 | 0.76 | 0.75 | 0.99 | 0.99 | 0.99 | 0.99 |
| OOD-RePPI[cv] | 0.88 | 0.82 | 0.83 | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 |
| OOD-RePPI[hist] | 0.79 | 0.81 | 0.76 | 0.75 | 0.99 | 0.99 | 0.98 | 0.99 |
| StratPPI-prop | 0.84 | 0.88 | 0.79 | 0.80 | 0.93 | 0.97 | 0.95 | 1.01 |
| StratPPI-ney | 0.84 | 0.86 | 0.78 | 0.80 | 0.92 | 0.95 | 0.96 | 1.01 |
| Robust-Active PPI | 0.79 | 0.80 | 0.72 | 0.72 | 1.01 | 1.03 | 1.06 | 1.04 |
| Active OOD-RePPI | 0.76 | 0.76 | 0.68 | 0.69 | 0.96 | 0.98 | 0.96 | 0.98 |

Coverage (nominal 0.95; MC se of one cell ~0.015):

| strategy | mean coverage (8 cells) | mean top-20% OOD coverage |
|---|---|---|
| Human-only | 0.948 | 0.894 |
| PPI | 0.951 | 0.927 |
| PPI++ | 0.943 | 0.914 |
| MultiPPI | 0.927 | 0.900 |
| RePPI[cv] | 0.943 | 0.924 |
| RePPI[hist] | 0.941 | 0.921 |
| Meta-RePPI[cv] | 0.942 | 0.918 |
| Meta-RePPI[hist] | 0.942 | 0.919 |
| OOD-RePPI[cv] | 0.939 | 0.919 |
| OOD-RePPI[hist] | 0.945 | 0.919 |
| StratPPI-prop | 0.944 | 0.934 |
| StratPPI-ney | 0.944 | 0.921 |
| Robust-Active PPI | 0.943 | 0.948 |
| Active OOD-RePPI | 0.935 | 0.951 |

## Reading
1. **Judge quality dominates.** Text judges correlate 0.54 / 0.61 with Y: PPI 0.80-0.85. Arena judges correlate 0.04-0.15 (0.04-0.09 for the first): PPI is 1.26-1.29x wider than Human-only, PPI++ falls back to lambda ~ 0, and nothing recovers more than 4%.
2. **Meta-features help the surrogate only when it is trained on history:** Meta-RePPI[hist] 0.74-0.76 on text tasks. `[cv]` surrogates fitted on 100-300 audits stay at PPI++ level (0.79-0.88).
3. **The OOD score does not improve the surrogate:** OOD-RePPI vs Meta-RePPI differ by <= 0.01 in width in every cell.
4. **OOD helps sampling, mostly for subgroup validity.** Active OOD-RePPI has the narrowest top-20% interval on both text tasks (0.68-0.76) and is ~0.96-0.98 on arena (no gain over the best SRS rows, 0.92-0.98). Overall width equals Robust-Active on text tasks (0.72-0.74) and is 1.00-1.09 on arena (not a sampling effect: the Poisson design effect there is ~1.00; the history surrogate is used with lambda = 1 and is biased/uninformative after the shift, see DERIVATION.md). SRS-based designs under-cover the top-20% subgroup (mean 0.89-0.93; Human-only 0.85-0.98); the two Poisson designs hold 0.92-0.97 (mean 0.95).
5. **StratPPI on OOD strata** is at PPI++ level on text tasks (0.80-0.84; Neyman = proportional) and ~0.97 on arena. MultiPPI is 0.96-0.98 on arena (no cost model).

## Caveats
One pool per task, 200 draws per cell (coverage differences <= 0.03 are noise); arena pools have 438 items; no concept-drift stress test. Not covered: cross-task PPI, CollabEval, PP-Rank, online PPI, PPBoot, Bayesian PPI, cost-aware routing, PO-risk. v1 (uncentred Horvitz-Thompson variance for subgroups and Poisson designs) inflated subgroup widths of all designs, SRS rows most; overall widths of the SRS rows are unchanged in v2.
