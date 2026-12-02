# PO-ReMi: Pseudo-Outcome Risk for Minimax Mixing

**Economic claim (not model novelty):** RF + DR pseudo-outcome is a boring regression stack on purpose. The money is in the *mixing score*: under mixed CS/CD, DoReMi burns tokens on high-loss covariate mass; PO-ReMi puts ~2.8× more of the same budget on the concept-drifted source (mean \(w_{CD}\): 0.25 → 0.69) and ~24pp less on CS chase (0.65 → 0.41). See `po_remi_gotcha.tex`.

## Online pretraining use-case

Pull someone’s DoReMi / HF mixing repo, keep their trainer, swap the score:

```python
from hf_callback import DomainMixCallback
cb = DomainMixCallback("po_remi", ["web","code","math"], val_loaders, every=200)
probs = cb.maybe_reweight(model, step)  # update sampler weights
```

`X` = mean-pooled last hidden states, `Y` = next-token loss. Engine is ready.

## Package layout

| Piece | Role |
|---|---|
| `po_remi_engine.py` | RF DR-learner, OOD filter, excess PO-shift, minimax weights |
| `hf_callback.py` | HF Trainer drop-in |
| `make_gotcha_data.py` / `run_toy_pipeline.py` | LLM-proxy Gotcha |
| `datasets_suite.py` / `run_multi_dataset.py` | 31-pack multi-dataset suite |
| `po_remi_gotcha.tex` | Writeup |

## Multi-dataset evidence (31 packs)

Families: synthetic lin/nlin, Gotcha LLM-proxy, OpenML (`kin`, `house16H`, `pol`, `bank32nh`, `cpu`, `adult`), ChronoBerg, FMoW. Scenarios: `cs_only`, `cd_only`, `joint`.

| Headline | Result |
|---|---|
| Joint Gotcha (DoReMi→CS, PO-ReMi→CD) | **90.9%** (10/11) |
| PO-ReMi more CD weight than DoReMi | **95.2%** |
| PO-ReMi less CS chase than DoReMi | **66.7%** |
| Mean final \(w_{CD}\) DoReMi / PO-ReMi | 0.25 / **0.69** |
| Mean final \(w_{CS}\) DoReMi / PO-ReMi | 0.65 / **0.41** |

## Quickstart

```bash
pip install scikit-learn numpy matplotlib pandas
cd python/po_remi
python run_toy_pipeline.py --out results/po_remi_gotcha
python plot_results.py --dir results/po_remi_gotcha
python run_multi_dataset.py --out results/po_remi_multidataset
python plot_multidataset.py --dir results/po_remi_multidataset
python test_engine_smoke.py
```
