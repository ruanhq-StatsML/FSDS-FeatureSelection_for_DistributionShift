# Finance + generative post-training mix (drift-aware)

Config: `python/nano_gpt/config/finance_gen_mix.py`

## What landed

- Base mix: `finance:stories = 0.55:0.45`
- Gate: RFPerm-style tree loss permutation + permute-then-refit disagreement (R-risk proxy)
- Behaviour: **benign passthrough** keeps the base ratio; **concept** shrinks the `finance` weight by `gamma * strength`

## Detector (Part A, 5 reps)

| shift   | P(benign) | P(concept) | mean p_tree | mean p_rrisk |
|---------|-----------|------------|-------------|--------------|
| none    | 0.00      | 0.00       | 0.30        | 1.00         |
| benign  | 0.40      | 0.00       | 0.30        | 1.00         |
| concept | 0.00      | 1.00       | 0.01        | 0.04         |

## Mix trajectories (Part B)

- Benign half: `aware_finance` stays at **0.550** (same as fixed)
- Concept half: `aware_finance` drops to **0.502**; fixed stays at 0.550
- Observed batch share after the stream: fixed finance 0.525 vs aware 0.519

## Efficiency (Part C)

- Detector ~2.1s / probe (n=800, p=32, B=80) on CPU
- Illustrative LLM-reward forward budget 32s → detector ≈ **6.7%** of that budget

## Smoke train

```bash
python train_bpe.py config/finance_gen_mix.py --max-iters 40 --device cpu
```

Uses `bank32nh` as the live panel when present; drift steps logged, base weights retained while `concept=False`.
