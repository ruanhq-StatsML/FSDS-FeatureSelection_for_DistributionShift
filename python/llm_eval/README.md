# llm_eval: OOD for LLM-judge evaluation (Arena human vs. judge pairs)

Setup: fixed LLM judge (gpt-4o-mini / gpt-5.2) vs. human preference labels (Chen et al., Chatbot Arena subsets, 3 model pairs).
Human audits are the budget; the target is the mean human win rate of the current pool. Estimator: PPI/PAI with a (calibrated) judge as proxy.
`run_arena.py` downloads the data (`data/arena`), `verify_design.py` runs exact finite-pool checks.

```
python verify_design.py
python run_arena.py --order time --repeats 300 --budget 50 --out results/arena    # walk-forward pools
python run_arena.py --order prompt_len ...                                         # real covariate shift (history = short prompts)
python path_report.py results/arena
python arena_ood_subgroup.py --order prompt_len --budgets 20 40 60                # subgroup coverage, OOD-tilted Poisson IPW-PPI
```

## Findings

1. Efficiency (path variance at 50 audits, `results/arena*`): QCut+OOD ~ QCut ~ Uniform-PAI, in every ordering (time, prompt_len, len_diff, claude_len).
   Paired QCut -> QCut+OOD delta is ~0 with mixed sign across the 12 pools. OOD does not buy efficiency here.
   Reason: judge residual is a 0/1 disagreement and is barely predictable from length/language/code metadata (the oracle gap is large, the learnable part is ~0), and the OOD score is uncorrelated with the residual (|rho| <= 0.2, mixed sign).
2. The lever that works is the proxy: calibrating the judge on history (Cal-Uniform-PPI vs Uniform-PPI) cuts CI width by 0.043 and terminal variance by 0.001 in 12/12 pools.
3. Subgroup robustness (`results/arena_subgroup`, budget 40 of ~150 items, 500 reps; width ratio vs uniform PPI, top-20% OOD items):

| design | top-20% width | overall width | audits in top-20% (uniform 8) | top-20% cov | worst-decile cov |
|---|---|---|---|---|---|
| uniform PPI | 1.00 | 0.248 | 7.9 | 0.925 | 0.83 |
| sqrt(v) | 0.98 | 0.248 | 7.9 | 0.923 | 0.83 |
| sqrt(v)(1+OOD), alpha=0 | 0.84 | 0.258 | 10.0 | 0.927 | 0.79 |
| sqrt(v)(1+OOD), mix 0.5 | 0.91 | 0.250 | 9.0 | 0.928 | 0.82 |
| sqrt(v)(1+4 OOD), mix 0.5 | 0.85 | 0.256 | 10.1 | 0.926 | 0.80 |

Same picture under prompt-length shift (domain AUC = 1.0): top-20% width 0.83-0.90 with overall width unchanged and coverage 0.92-0.95. SRS without a proxy has top-20% width 1.15-1.17 and worst-decile coverage 0.37-0.59.
Effect size is modest because pools are tiny (138-163 items) and the unreliable part of the judge is not tied to OOD-ness.

`model_registry_class.py`, `benchmark_config.py`, `ood_vimp_wrapper.py` were not used by this track (the arena path never imports them; `model_registry_class.py` has undefined names in its VIMP closures and a package-relative `.utils` import).

## Follow-up: estimator choice and PO-risk as a sampling score

`run_fsds.py` (new flags `--order`, `--judge-drift`) compares QCut with QCut + {legacy RF domain score, RF, MMD, MMD-LOCO, PO, all}. PO = historical pseudo-outcome score: DR-learned change of E[(y-f)^2 | x] between the labelled reference and the previous audited wave.

- LURE vs PAI estimator (`estimator_ablation.py results/arena`): same sampling path, terminal design variance 0.00350 -> 0.00232 (-34%) for QCut, equal to SRS with finite-population correction (0.00237). PAI's running average ignores the finite pool; at B=50 of ~150 items this is the largest free gain after judge calibration.
- Arena (`results/fsds_arena_*`): PO and all FSDS scores give no gain (risk-model MSE 0.2333 -> 0.2349 with PO; Spearman(PO, loss) = -0.03).
- UCI with covariate shift + synthetic judge calibration fault (`results/fsds_uci_drift`, adult/magic/spambase, wave 2-4), risk-model MSE for the current pool: QCut 0.0400, +RF 0.0344, +PO 0.0378, +FSDS 0.0329; terminal variance at B=100: QCut 9.10e-4, +RF 8.58e-4, +PO 8.94e-4, +FSDS 8.42e-4 (oracle 5.45e-4). PO helps in the last wave on magic (0.057 -> 0.046) and spambase (0.074 -> 0.063) but not on adult (propensity overlap 0.32).
- Pure judge drift without covariate shift (`results/fsds_uci_iid_drift`): domain AUC 0.50, RF score blind (rho -0.06); PO rho 0.09 but risk-MSE unchanged (0.0277 vs 0.0280). With 100 audits per wave PO is too noisy to help.

## Larger data and exact diagnostics (`ood_diag.py`)

- Arena pooled over the 3 model pairs: 876 usable rows per judge, target pool 439 (was 138-163 per pair). MT-Bench (`lmsys/mt_bench_human_judgments`, human votes matched to GPT-4 pair judgments, ties = 0.5): 1751 rows, history = open-ended categories, pool = reasoning/math/coding/extraction (858 rows); data downloaded automatically.
- `python ood_diag.py` writes `results/diag/{sd_calibration,exact_widths}.csv` and `coverage_cells.csv.gz`: residual-sd quality and calibration by OOD decile, exact design variances / expected CI widths by group (uniform, sd, sd x OOD tilt, importance-weighted sd, oracle), and coverage of every subgroup by its expected number of audits (Wald-z vs t).
- Corrected reading of the earlier results (see `ood_eval/ood_audit.tex`): on LLM tasks the sd model is ~useless (Spearman with |r| ~0.15, overall width 1.00-1.04 of uniform); the OOD tilt itself narrows the top-20% OOD CI by 6% (lam=1) / 11% (lam=4) relative to the same design without tilt and widens the other 80% by up to 2% / 4%; subgroup coverage is governed by audits per group (Wald-z < nominal below ~10 audits; use t).

## Bad-case analysis (`badcase.py`)

`python badcase.py --task arena --judge gpt-5.2 | --task mtbench | --task selftest` (add `--audit B` for the budgeted error-rate demo, `--export` for chosen/rejected judge-SFT pairs from the human labels). Any DataFrame with `prompt, resp_a, resp_b, judge, human` can be passed to `analyze()`.
Report sections: (1) exact McNemar-type bias tests among bad cases (position, verbosity, format) and label-noise check; (2) slices from a shallow tree discovered on one half and confirmed on the other (Wilson CI, Fisher, BH) with fix hints; (3) TF-IDF/KMeans topics; (4) cross-fitted P(bad) triage for human review queues; (5) OOD-tilted IPW-PPI estimate of the judge error rate on a shifted pool. Reports in `results/badcase/*/report.md`.

Findings (judge vs human, human-decisive rows only):

| | gpt-4o-mini (Arena) | gpt-5.2 (Arena) | GPT-4 pair judge (MT-Bench) |
|---|---|---|---|
| error rate | 0.374 | 0.439 | 0.283 (16% abstentions counted as bad) |
| judge picks the longer, among bad cases | 0.75 | 0.29 | 0.75 |
| judge picks the more formatted | 0.70 | 0.42 | 0.66 |
| judge picks A | 0.60 | 0.55 (p=0.08) | not testable |
| triage AUC (top-20% precision / base) | 0.61 (0.49 / 0.37) | 0.69 (0.61 / 0.44) | 0.88 (0.88 / 0.28) |

- The weaker judges (gpt-4o-mini, GPT-4 pair) show a clear verbosity bias; gpt-5.2 errs in the opposite direction (humans prefer longer answers more than it does).
- On MT-Bench human voters disagree among themselves on 21% of bad cases vs 5% of good cases, so a fifth of the bad cases are label noise.
- Confirmed slices (q<0.05, held-out half): MT-Bench pairs with similar length, ratio up to 1.5 (lift 1.5-1.7) and three topic clusters (coding/complexity, role-play, persona prompts; lift 1.4). On Arena no slice survives correction; discovery-half rates (0.66-0.78) shrink to 0.45 on the confirmation half, which is the winner's curse the split is there to expose.
