# PO-ReMi: Pseudo-Outcome Risk for Minimax Mixing

Reuse the RF doubly-robust PO-risk stack from `llm_eval/fsds_scores.py` (no fork of the statistical core) to drive LLM domain mixing weights. Outcome / propensity / tau models are **Random Forest**, as in the paper.

## What this is

| Piece | Role |
|---|---|
| `po_remi_engine.py` | RF DR-learner, OOD propensity filter, excess PO-shift, minimax weights |
| `make_gotcha_data.py` | Web covariate shift + Code concept drift + stable Math DGP |
| `run_toy_pipeline.py` | End-to-end DoReMi vs PO-ReMi toy (hidden-state / NLL interface) |
| `plot_results.py` | Weight trajectory, signal contrast, forgetting curves |
| `hf_callback.py` | Optional HF Trainer hook (`extract_xy` → engine → sampler probs) |
| `po_remi_gotcha.tex` | Advisor-facing writeup of the Gotcha result |

## Quickstart

```bash
pip install scikit-learn numpy matplotlib
cd python/po_remi
python run_toy_pipeline.py --out results/po_remi_gotcha
python plot_results.py --dir results/po_remi_gotcha
```

## Gotcha script (intended story)

At step 1000:

- **Web (covariate shift):** long padded text → marginal next-token loss spikes; excess PO-shift stays near baseline.
- **Code (concept drift):** syntax-ok / logic-wrong, loss-isometric bootstrap of \(Y\) → excess loss ≈ 0, excess PO-shift spikes.

Then:

- **DoReMi** (excess loss) piles weight on Web and starves Code.
- **PO-ReMi** (excess \(E[\psi^2]\)) ignores Web and upweights Code.

## HF integration sketch

```python
from hf_callback import DomainMixCallback
cb = DomainMixCallback("po_remi", ["web","code","math"], val_loaders, every=200)
# inside training loop:
probs = cb.maybe_reweight(model, step)  # None unless step % 200 == 0
```
