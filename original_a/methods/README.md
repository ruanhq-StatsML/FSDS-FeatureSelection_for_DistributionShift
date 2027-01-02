# Feature-selector extension

Private, noncommercial research replay. The paired input generator and all general-purpose ranking metrics are in the parent experiment. To recompute, place this directory beside wide/ or within it. The first command runs the small benchmark, the second the full panel benchmark, the third the published FSL-Net demo and the last the export checks.

    python bridge_run.py
    python pool_run.py 5
    python verify_fsl.py
    python check_export.py

If the release reports fewer than five panel replicates, use that number in place of 5 for the same partial experiment. Existing raw/ and pool/ checkpoints are reused. Run from a new copy without those generated directories to refit. scores.csv contains one row per feature for each case, replicate and method. pool_scores.csv contains one row per feature for each pooled-panel task and replicate evaluated by FSL-Net-NP. A native flag, where available, is descriptive only. Compare the score against other methods under a common cutoff. For a top-k boundary tied across multiple features, prefer expected fractional hit rates or the main experiment's common seeded ties. DataFix can return a fully tied vector when it selects no coordinates.

## Bridge at n = 100 per domain, p = 20

The user's Python source [benchmark_ultrahigh_dim.py](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/blob/main/python/benchmark_ultrahigh_dim.py), Git blob 3e0e14bec87676c2556390898056d1a48e4a11f6, supplied the RF-Shadow, RF-PIMP, RF-Boruta and DataFix functions. feature_bench.py isolates the functions, sets n_jobs to one and allows the forest size and fold count of DFLocate to vary. The domain indicator is the sole response.

* RF-Shadow uses 300 trees. The score is original-feature MDI minus the largest shadow MDI.
* RF-Boruta uses five rounds of 100 trees, shortened from 15. It counts wins over the largest shadow score and uses cumulative importance as a tie break.
* RF-PIMP uses a 100-tree forest and ten label permutations, shortened from 30. It scores standardized excess MDI. The three RF methods follow the repository Python benchmark. They do not invoke the standalone R implementations of vita or shadowVIMP.
* BorutaPy uses version 0.4.3 with automatic forest size, balanced classes, a minimum of round(sqrt(200)/2) observations per leaf, and max_iter=15. This is the separate rank-based implementation in the user's other_benchmark_method.py, with a shorter iteration budget.
* DataFix uses AI-sandbox's original DFLocate, with a depth-five forest, 75 trees and three stratified folds in place of 150 and five. Ranking uses importances_. The loader imports just the location module. No imputation or correction module was needed.
* FSL-Net-NP uses the published FSL-Net weights with a NumPy forward pass, as detailed below.

## Pretrained FSL-Net

The official checkpoint is from [AI-sandbox/FSL-Net](https://github.com/AI-sandbox/FSL-Net), Git blob e9686b7a48d205e7c783c60434d2c58d65e1f6b8. fsl_port.py implements the default configuration from fsl/config.py. It loads all 112 float arrays by interpreting the ZIP's storage information and never unpickles executable Python objects. The port uses cross-correlation, per-batch statistics at inference, the lower median, and the original CDF histogram first-bin convention. All features enter the network together, in their given order. The model has local convolutional filters, so column reordering can change scores.

verify_fsl.py checks independently computed convolution entries and the complete upstream [demo](https://github.com/AI-sandbox/FSL-Net/blob/main/demos/demo.ipynb) with the distributed reference, query and shifted positions from data/. At threshold 0.5, the port recovers the demo support [6] and published F1 of 1.0. fsl_check.txt records this check. Direct score comparisons with PyTorch are reported below.

## Source credits and license notices

* FSL-Net by Barrabés, Montserrat, Dev and Ioannidis, *Feature Shift Localization Network*, ICML 2025. Code, weights and demonstration inputs from [FSL-Net](https://github.com/AI-sandbox/FSL-Net). See fsl/LICENSE, CC BY-NC 4.0. The NumPy implementation is an adaptation.
* DFLocate from [AI-sandbox/DataFix](https://github.com/AI-sandbox/DataFix). Barrabés et al., *Adversarial Learning for Feature Shift Detection and Correction*, NeurIPS 2023. See df/LICENSE, CC BY-NC 4.0. The replay retains the original implementation and a location-only initialization module.
* BorutaPy 0.4.3 by Daniel Homola and kneed 0.9.0 are bundled with their license files in vendor/. The datafix project on PyPI under that name is unrelated and is not used.

## Export validation

check_export.py verifies seeds, supports, finite scores, feature order, and each available input matrix checksum in the parent grid. check_panel.py computes FSL-Net-NP diagnostics using fractional tie credit at the known support size. It weights each panel by one vote, with separate means by perturbation and support density. Panel identities can overlap in the underlying corpus.

## Additional FSL-Net panels

From this directory, regenerate **extend_scores.csv** with the same schema as pool_scores.csv. The parent’s engine.py and broaden.py supply the stacked input matrix. All scores use float32 matrices in their original column order. The number of coordinates assigned to perturbation and their identities are used only when writing truth labels, after prediction. The clean controls retain their matched pseudo-support, so a hit on a clean control is a chance comparison. Sparse and dense clean controls sharing a matrix reuse one deterministic prediction. No model is trained on any of these panels.

    python -B fsl_extend.py
    python -B check_extend.py

The extension includes all tasks with up to 60 features in the following groups.

| Group | Task count | Repeats |
|---|---:|---:|
| Clean controls paired with pooled and additional panels | 109 | 5 |
| Additional panels | 16 | 5 |
| Mean and variance sensitivity | 5 | 10 |
| Recovered shift generators | 93 | 10 |
| Multimodal paired controls and shuffles | 24 | 20 |

The script reuses per-replicate files under extend/ and atomically updates the combined CSV. To recompute every score from scratch, run in a fresh copy without that cache. check_extend.py verifies every feature row, input matrix checksum, seed and support against the generators. It also compares against the corresponding parent grid JSON files when present. It accepts --partial for an in-progress run. Both commands support --omit-modal for an explicitly reduced run.

The larger weekly tasks and multimodal panels were run using an optional single-thread CPU helper for two operations. The helper gathers 64-channel patches in the original order for NumPy matrix multiplication and computes channel normalization using double-precision accumulator loops in C++. To reproduce the accelerated path on Linux, compile locally and check against the unmodified NumPy implementation first.

    g++ -O3 -march=native -ffp-contract=off -fPIC -shared -o fsl_cpu_kernels.so fsl_cpu.cpp
    OPENBLAS_NUM_THREADS=1 python -B fsl_cpu.py
    python -B fsl_extend.py --cpu
    python -B check_extend.py

The local checks on (n per domain, p) of (500, 20), (500, 40), (200, 10) and (100, 3) found zero maximum absolute score difference between the two NumPy paths. Floating-point differences across hardware or BLAS implementations remain possible.

## Direct CPU PyTorch comparison

The upstream FSLNet implementation from fsl/fslnet.py ran on PyTorch 2.8.0+cpu with a single CPU thread. For the initial load, verify_torch.py supplies a state dictionary built from the same 112 verified float arrays. This avoids executing serialized Python objects. The original network runs its own normalization, statistical features and forward pass. No settings or weights are fitted to these inputs.

Across 109 inputs and 1,773 feature scores, the NumPy port and PyTorch agreed on the complete ranking, the top-k set and the 0.5 threshold mask in all 109 cases. Mean absolute score difference was 1.713e-6. The largest absolute difference was 4.486e-4, on DiabetesReadmission target with a dense nonlinear perturbation. These checks cover a sample of the benchmark. Score values can differ.

The comparison includes the official demo, all 40 bridge draws, one sparse shuffle from each of 53 panels, both additional dense nonlinear panels, all five sensitivity levels, four historical designs and four multimodal panels. Cases outside the demo and bridge use replicate zero. See torch_parity.csv for each case and torch_parity.txt for group summaries.

To reproduce the test, first generate the benchmark exports and the raw bridge JSON files described above. Install a CPU-only PyTorch wheel in the benchmark environment and run from this directory.

    python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
    python -B verify_torch.py
