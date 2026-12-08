# Finance + generative post-training mix (drift-aware + DeepSeek reward)

Config: `python/nano_gpt/config/finance_gen_mix.py`

## What landed

- Base mix: `finance:stories = 0.55:0.45`
- Gate: RFPerm-style tree loss permutation + permute-then-refit disagreement (R-risk proxy)
- **DeepSeek reward** (heuristic / api / hf_local):
  - rank-calibrated base score
  - **source-conditional** concept penalty (finance only)
  - syntax-aug invariance bonus
  - softmax weights + soft `source_floor`

## Detector (Part A)

| shift   | P(benign) | P(concept) | mean p_tree | mean p_rrisk |
|---------|-----------|------------|-------------|--------------|
| none    | 0.00      | 0.00       | ~0.30       | ~1.00        |
| benign  | ~0.40     | 0.00       | ~0.30       | ~1.00        |
| concept | 0.00      | 1.00       | ~0.01       | ~0.04        |

## Polished reward effect (n=64, heuristic backend)

| shift   | concept | finance_mass_raw | Δ vs no-penalty | DPO finance-win |
|---------|---------|------------------|-----------------|-----------------|
| none    | False   | 0.924 → floored 0.80 | ~0           | 0.81            |
| benign  | False   | 0.924 → floored 0.80 | ~0           | 0.81            |
| concept | True    | **0.710**            | **-0.212**   | **0.67**        |

Reading: under concept drift the reward shrinks finance weight mass by ~21pp and DPO pairs stop being finance-monopoly (win rate 0.81 → 0.67). Benign/null keep the base ranking; `source_floor=0.20` only guards starvation.

## Efficiency

- Drift detector ~2s / probe on CPU
- Heuristic DeepSeek reward synthesis ≪ 10ms for 64 samples

## How to run

```bash
cd python/nano_gpt
python prepare_data.py --out data/mix --sources finance stories --token-budget 200000 --synthetic
python run_mix_demo.py config/finance_gen_mix.py
python finetune_deepseek.py config/finance_gen_mix.py --backend heuristic --shift concept --dry-run
# optional API / local model:
# DEEPSEEK_API_KEY=... python finetune_deepseek.py config/finance_gen_mix.py --backend api
# python finetune_deepseek.py config/finance_gen_mix.py --backend hf_local --device cuda
```
