# PPI horse race on the repo's existing data

Implements section 7 of `PPI_Variants_and_OOD_Evaluation.md` (priority 1: OOD-RePPI, plus the active / stratified / multi-judge rows that the data supports).

```
python horserace.py                                   # all tasks, 200 reps, ~10 min on 4 cores
python horserace.py --tasks arena_time --reps 200 --budgets 40 100
```
Per-task CSVs (coverage, width, RMSE, P95 abs error, interval score, top-20%-OOD coverage / width / RMSE, proxy MSE) are in `results/`. The strategy definitions are in the docstring of `horserace.py`.

## Protocol
- Estimand: mean human label over a fixed evaluation pool (shifted w.r.t. a labelled history). Truth = full pool mean, so coverage / width / RMSE are exact. 200 random audit draws per cell, same budget for every strategy (expected size for the Poisson designs), 95% t intervals, finite-population correction.
- Tasks: `chrono_time` (ChronoBerg valence, history = time < 8, pool = later; judge = ridge probe on MiniLM, history cross-fit), `emotion_length` (history = shortest 60% of texts, pool = longest 40%; judge = logistic probe), `arena_time` / `arena_prompt_len` (the three Chatbot Arena pairs pooled; history = first half, pool = second half ordered by time or prompt length; real gpt-4o-mini and gpt-5.2 verdicts, MultiPPI uses both).
- Features: `ctx` = surface/length meta-features (arena: the 10 hand-built metadata columns), `meta` = all 31 spaCy/VADER features (arena: same 10), `emb` = 10 PCA components of MiniLM. `S` = out-of-fold domain-classifier P(pool | emb, meta), computed in one cross-fit for history and pool rows (no labels, no judge involved).
- `[cv]`: surrogate fitted on the current audits only (5-fold cross-fit ridge, lambda tuned). `[hist]`: surrogate fitted on history only (HistGB); the SRS correction keeps these unbiased for any drift, drift only costs efficiency.
- The text-task judges are stand-ins (probes trained on history), not LLM judges. Only arena has real judge/human pairs.

## Results: 95% CI width relative to Human-only (same budget)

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
| StratPPI-prop | 0.82 | 0.83 | 0.78 | 0.79 | 0.96 | 0.98 | 0.97 | 0.99 |
| StratPPI-ney | 0.83 | 0.84 | 0.78 | 0.79 | 0.96 | 0.98 | 0.97 | 0.99 |
| Robust-Active PPI | 0.74 | 0.74 | 0.73 | 0.72 | 1.06 | 1.06 | 1.06 | 1.07 |
| Active OOD-RePPI | 0.73 | 0.74 | 0.72 | 0.73 | 1.09 | 1.08 | 1.10 | 1.12 |

Top-20% OOD subgroup width relative to Human-only (subgroup estimate = Horvitz-Thompson on the strategy's own surrogate and inclusion probabilities):

| strategy | chrono_time B=100 | chrono_time B=300 | emotion_length B=100 | emotion_length B=300 | arena_time B=40 | arena_time B=100 | arena_prompt_len B=40 | arena_prompt_len B=100 |
|---|---|---|---|---|---|---|---|---|
| Human-only | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| PPI | 0.88 | 0.89 | 0.59 | 0.58 | 1.03 | 1.02 | 1.04 | 1.05 |
| PPI++ | 0.87 | 0.88 | 0.60 | 0.58 | 0.97 | 0.97 | 0.98 | 0.98 |
| MultiPPI | - | - | - | - | 0.90 | 0.92 | 0.93 | 0.92 |
| RePPI[cv] | 0.93 | 0.90 | 0.61 | 0.59 | 0.96 | 0.91 | 0.93 | 0.88 |
| RePPI[hist] | 0.87 | 0.89 | 0.64 | 0.63 | 0.84 | 0.85 | 0.85 | 0.85 |
| Meta-RePPI[cv] | 0.88 | 0.82 | 0.60 | 0.56 | 0.96 | 0.91 | 0.95 | 0.90 |
| Meta-RePPI[hist] | 0.80 | 0.81 | 0.56 | 0.56 | 0.92 | 0.93 | 0.87 | 0.87 |
| OOD-RePPI[cv] | 0.87 | 0.82 | 0.61 | 0.56 | 0.96 | 0.91 | 0.94 | 0.90 |
| OOD-RePPI[hist] | 0.79 | 0.81 | 0.56 | 0.56 | 0.94 | 0.95 | 0.85 | 0.85 |
| StratPPI-prop | 0.86 | 0.89 | 0.59 | 0.58 | 0.90 | 0.93 | 0.89 | 0.99 |
| StratPPI-ney | 0.85 | 0.87 | 0.58 | 0.59 | 0.90 | 0.90 | 0.91 | 0.99 |
| Robust-Active PPI | 0.80 | 0.80 | 0.51 | 0.52 | 0.82 | 0.80 | 0.82 | 0.83 |
| Active OOD-RePPI | 0.76 | 0.76 | 0.49 | 0.50 | 0.79 | 0.76 | 0.79 | 0.80 |

Overall coverage over all cells: mean 0.945, min 0.91 (MC se of one cell ~0.015); top-20% subgroup coverage mean 0.956.

## Reading
1. **Judge quality decides everything.** On the text tasks the judge correlates 0.54 / 0.61 with Y and plain PPI already gets 0.80-0.85. On arena (pooled pairs) the judge correlates ~0.04-0.09 with the human label: raw PPI is 1.26-1.29x wider than Human-only, PPI++ falls back to lambda ~ 0 (0.99-1.00), and nothing built on the judge recovers more than 2-4% overall.
2. **Meta-features in the surrogate are the useful add-on** (Meta-RePPI[hist] 0.74-0.76 vs PPI 0.80-0.85 on text tasks), but only when the surrogate is trained on a large history. `[cv]` surrogates fitted on 100-300 current audits do about as well as PPI++ (RePPI[cv] at B=100 is even worse, 0.84-0.88); `[cv]` catches up slowly at B=300 (0.79-0.81).
3. **The OOD score S adds nothing to the surrogate.** OOD-RePPI vs Meta-RePPI differs by <= 0.01 in width in every cell (both `[cv]` and `[hist]`); in the oracle formula of section 6A that is consistent with S being (nearly) a function of the existing features.
4. **OOD helps where it should: sampling for the shifted subgroup.** Active OOD-RePPI (tilt lambda=0.5 on the OOD rank) has the narrowest top-20%-OOD interval in all 8 cells (0.49-0.80 of Human-only; Robust-Active without OOD 0.51-0.83). Overall width is unchanged on text tasks (0.72-0.74, equal to Robust-Active), but with a useless judge both Poisson designs are 1.06-1.12x wider than SRS overall (the sampling probabilities concentrate on a proxy that does not pay for itself, and Poisson sample size is random). Active OOD is the best row for worst-group precision, not for overall width.
5. **StratPPI on OOD strata** (K=4, proportional or Neyman with the history residual model): 0.78-0.84 on text tasks, i.e. PPI++ level; Neyman vs proportional is within 0.02. Interval score is lower on arena (arena_prompt_len, B=100: 0.19 vs 0.24 Human-only) but coverage 0.92-0.96, so small-stratum effects are not resolved here.
6. **MultiPPI** (gpt-4o-mini + gpt-5.2 on the full pool, no cost model) gives 0.96-0.98, the best or tied-best overall width on arena; cost-aware allocation and OOD-conditional judge routing (section 4.1) are not implemented.

## Caveats
One pool per task, 200 draws per cell (coverage MC se ~0.015, so differences <= 0.03 between strategies are noise; the width columns are much more stable); arena pools have 438 items, so budget 100 is 23% of the pool. History-trained surrogates assume the history labels are the same kind as the pool labels; no concept-drift stress test. Poisson-design variance is the Horvitz-Thompson estimator without centering (conservative when the surrogate is biased). Not covered: priorities 3-6 beyond the rows above (cross-task PPI, CollabEval, PP-Rank, online / anytime-valid PPI), PPBoot, Bayesian PPI, and the PO-risk score.
