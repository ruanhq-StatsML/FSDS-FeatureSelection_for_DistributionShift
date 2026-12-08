# tokenShap × PO-risk — multimodal audit (low-hanging fruit)

**Use case:** fixed-budget audit / re-label selection under multimodal concept drift.

- **Diagnosis (tokenShap):** localize which modality atoms drive model risk (text tokens / image patches / audio frames as feature blocks).
- **Decision (PO-risk):** with RF outcome models + cross-fitting, estimate which samples have high audit treatment gain.
- **Loop (Method B):** `score = norm(tokenShap) × PO-risk × coverage_gap / cost`, pick top-B (optional subgroup quota).

Constructive DGP makes the point of the tech note: **hard ≠ high-value**. Audio decoys look lossy/uncertain but barely respond to audit; text×image interaction units do. Loss/uncertainty chase decoys; two-stage should recover fixable units.

## Run

```bash
cd python
python run_tokenshap_porisk_audit.py --n 360 --budget 30 --reps 3 --out ../results/token_shap_po_risk_audit
```

Outcome model: `RandomForestRegressor` (same spirit as `model_registry_class.rf_regressor`). Propensity: logistic (clip for overlap). Baseline for Shapley: pre-registered `mean_impute`. Negative control: `shuffled_PO`.

Joint `v_PO`-Shapley is exposed in `pipeline.run_joint_vpo_ablation` as an ablation only.
