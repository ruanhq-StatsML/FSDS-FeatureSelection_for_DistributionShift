# PO-risk-steered RLVR (GRPO) across distribution-shifted scenarios

RL with verifiable rewards on a source scenario A, evaluated on a shifted
target scenario B, with the FSDS doubly-robust PO-risk (random-forest
nuisances, `python/fsds_porisk_rf.py`) deciding which source prompts GRPO
trains on.

## Setup

- Model: `Qwen/Qwen2.5-0.5B-Instruct`, LoRA r=16 on all attention/MLP
  projections of layers 12-23, bf16 base, CPU only (4 cores, no GPU).
- RLVR: GRPO, 8 prompts x 8 samples per step, temperature 1, lr 2e-5,
  120 steps. Reward = 1 iff the answer letter matches the gold letter
  (exact-match verifier). Answers are a single letter (no chain of thought)
  so the experiment fits on CPU.
- Pairs (A -> B), `tasks.py`:

| pair | source A (RL pool, 2000) | target B (probe 200 / eval 400) | shift |
|---|---|---|---|
| `swebench_loc` | SWE-bench train split (35 repos) | SWE-bench test split (12 repos, disjoint) | repository |
| `mmlu_stem2hum` | MMLU STEM subjects | MMLU humanities | subject |
| `arc_e2c` | ARC-Easy | ARC-Challenge | difficulty |
| `csqa2arc` | CommonsenseQA | ARC-Challenge | task / domain |

  SWE-bench is used as **file localization**: given the issue, pick which of 4
  files of the repository the gold patch edits (single-file patches,
  distractors are files edited by other instances of the same repo). Running
  the full SWE-bench harness (Docker per repo, multi-thousand-token agent
  rollouts) is not feasible without GPUs.

## Arms (`run_rlvr.py`)

- `uniform`: vanilla GRPO, prompts uniform over A.
- `cov_iw`: covariate-shift ablation, q(x) ∝ r(x)^0.5 (eps + 1 - mu0(x)) with
  r = pi/(1-pi) from an RF domain classifier and mu0 an RF outcome model of the
  current policy's reward on A. No PO-risk.
- `porisk`: every 30 steps the policy is scored on 300 A prompts and the 200 B
  probe prompts (Y = probability of reward 1, W = target indicator, X = 16
  TF-IDF/SVD components + 5 meta-features). Then
  1. PermuCATE on the PO-risk with RF outcome / propensity / pseudo-outcome /
     conditional models selects the top-8 shift features S;
  2. the RF nuisances are refit on X_S and
     q(x) ∝ r_S(x)^0.5 (eps + 1 - clip(mu0(x) + rho tau(x)))
     with rho = clip(1 - PO-risk / Var(phi), 0, 1) measured on held-out data.

All arms take the same number of GRPO steps with the same batch and group
size. `porisk` / `cov_iw` additionally spend 4 x 500 scoring forward passes,
about 1.7x the model compute of `uniform` (120 steps x 8 prompts x ~3
forward-equivalents = 2880).

## Run

```bash
pip install torch transformers peft datasets scikit-learn pandas matplotlib "jinja2>=3.1.6"
bash rlvr_porisk/run_all.sh                    # pairs x arms x seeds -> results/rlvr
python rlvr_porisk/summarize.py                # results/rlvr/summary.csv, curves.png
python rlvr_porisk/run_chain.py --arm porisk   # progressive multi-stage run -> results/rlvr_chain
python python/run_porisk_rf_benchmark.py       # RF PO-risk FSDS benchmark -> results/porisk_rf
```

## Results

See `results/rlvr/summary.csv`, `results/rlvr/curves.png`,
`results/rlvr/fsds_diagnostics.csv` and `results/rlvr_chain/`. A summary is in
`results/RLVR_PORISK_REPORT.md`.
