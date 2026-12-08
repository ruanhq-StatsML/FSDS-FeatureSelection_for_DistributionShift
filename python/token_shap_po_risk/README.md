# tokenShap × PO-risk

Two-stage diagnosis→decision loop (Method B). Outcome / CATE models: **RandomForest**.

| Use case | Source | Entry |
|---|---|---|
| Multimodal audit (hard ≠ high-value) | tech note constructive | `python run_tokenshap_porisk_audit.py` |
| OOD-regularized human auditing | `python/ood_eval/ood_audit.tex` | `python run_tokenshap_porisk_ood_audit.py` |

## 1) Multimodal fixed-budget audit

Audio decoys look lossy; text×image interaction units have large audit τ.

```bash
cd python
python run_tokenshap_porisk_audit.py --n 320 --budget 28 --reps 3 \
  --out ../results/token_shap_po_risk_audit
```

## 2) OOD human audit (from the LaTeX note)

Keeps IPW-PPI + `π_i = B[α/N + (1-α) w_i/∑w]` from `ood_audit.tex`, but builds `w_i` from
tokenShap localization × RF PO-risk × OOD rank (instead of residual-sd alone).

```bash
cd python
python run_tokenshap_porisk_ood_audit.py --n-hist 400 --n-pool 500 --budget 50 --reps 2 \
  --out ../results/token_shap_po_risk_ood_audit
```

Write-ups:
- Main note: `results/token_shap_po_risk_audit/tokenshap_porisk.tex`
- OOD attachment: `results/token_shap_po_risk_ood_audit/usecase_note.tex`

## Design notes

- Shapley baseline is pre-registered (`mean_impute`); changing it changes attributions.
- Fast path: **global** hierarchical Shapley → row scores via local activation (not per-row MC).
- Joint `v_PO`-Shapley remains an ablation in `pipeline.run_joint_vpo_ablation`.
- Negative control: shuffled-PO (keeps marginal PO scores, breaks X–PO link).
