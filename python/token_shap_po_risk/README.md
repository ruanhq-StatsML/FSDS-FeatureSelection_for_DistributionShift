# tokenShap × PO-risk — multimodal monitoring loop

**Product use case:** multimodal monitoring under a fixed ops budget.

| Layer | Answers | Product surface |
|---|---|---|
| tokenShap | Where is it failing? | Modality / atom alert board |
| PO-risk (RF, cross-fit) | Is it worth spending budget $B$? | Priority queue |
| Two-stage (Method B) | What do we do now? | Top-$B$ audit/clean tickets + subgroup quotas |

Alone, tokenShap is a heat-map; alone, PO-risk is a scalar. Together they localize *and* allocate.

## Run

```bash
# A) Multimodal audit monitor (hard ≠ high-value)
cd python
python run_tokenshap_porisk_audit.py --n 320 --budget 28 --reps 3 \
  --out ../results/token_shap_po_risk_audit

# B) OOD human-audit monitor (from ood_audit.tex)
python run_tokenshap_porisk_ood_audit.py --n-hist 400 --n-pool 500 --budget 50 --reps 2 \
  --out ../results/token_shap_po_risk_ood_audit
```

## Notes

- Product / method note: `results/token_shap_po_risk_audit/tokenshap_porisk.tex`
- OOD attachment: `results/token_shap_po_risk_ood_audit/usecase_note.tex`

## Design

- Baseline for Shapley is pre-registered (`mean_impute`); change it → change attributions.
- Fast path: global hierarchical Shapley → row activation scores.
- OOD path: `w = norm(s)·PO-risk`, then OOD tilt **once** inside `π_i`.
- Joint `v_PO`-Shapley = ablation only (`pipeline.run_joint_vpo_ablation`).
- Always-on negative control: shuffled-PO.
