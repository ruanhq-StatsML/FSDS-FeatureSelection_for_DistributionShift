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
