# FSDS under ultra-high-dimensional covariate shift

This is a private experiment replay. The paper and figures are in paper/. No network connection is required to rerun the numerical experiments. The matrices used are in data/. The archival loaders additionally show how to reconstruct them from the original research packages.

## Quick start

Use Python 3.12 on a Linux machine with g++ supporting C++17. Install requirements.txt in an isolated environment. Run from the unzipped directory.

    python -m pip install -r requirements.txt
    bash replay.sh tables
    bash replay.sh tests

The first command after installation regenerates the tables, figures and LaTeX from recorded runs. Compiling the PDF uses Tectonic or XeLaTeX with Latin Modern. To rebuild all fits, work in a separate copy that omits raw/ and tree600/, then run the following.

    JOBS=4 bash replay.sh fits

Fits skip existing checkpoint filenames. Keep different configurations in separate directories. The C++ modules compile automatically on import, using the CXX environment variable or g++. No machine-specific binaries are bundled. Timing in the JSON files measures elapsed wall time under parallel load, unsuitable for algorithm timing comparisons.

For a single new replay, use the following example. Here 55 means the RAGTruth shuffling case and 48 is the corresponding clean comparison.

    python run.py --ids 48,55 --reps 1 --jobs 1 --root scratch_example

## What is in the results

* FSDS_Covariate_Grid.csv covers 72 settings with 20 seeds per setting. It has 379 method-by-setting rows. “case” is the zero-based index from design.grid(). All methods see the same matrices for a given case and seed.
* replicates.csv has 8,220 method-by-seed records, including the 80 additional seeds for cases 48 and 55. The 600-tree sensitivity is in trees.csv.
* paired_methods.csv contains mean RF-OOB minus comparator hits and 95% intervals for the 20-seed grid.
* paired_null.csv contrasts perturbed with clean lists on the same selected columns, seeds and rows. [start,stop) selects the replicate window. In the text extension [0,20) is the original grid, [20,100) the added checks and [0,100) all pairs. Windows overlap and must not be pooled again.
* rag_paired_gains.csv compares the matched change in RF-OOB and RF-MDI. word_pairs.csv reports the first four hits at seed 2451 and the unperturbed term most strongly associated with each in the original target sample. Partners are chosen by absolute correlation of document-presence indicators for illustration only.
* raw/ contains each support, actual entry counts, ranks and scores at the support, aggregate metrics, and the highest-ranked max(k,20) column IDs. Scores outside the support can be recovered by refitting with the provided seed. Column IDs are zero-based. Ranks start at one.
* tree600/ and results/trees.csv hold the 20 matched forest-size checks in case 65. These reuse the main matrices. There are 1,600 primary forest fits and 20 additional 600-tree fits.
* results/implementation_tests.txt and results/audit.txt record the implementation and data checks.

## Experimental design

Each sample has n rows per domain. SeedSequence([2451, replicate]) creates independent data, support and intervention streams. The forest seed is 2451 + 7919 times the replicate index. Forest permutations and seeded ranking ties use offsets 903 and 107. Rows and support are matched across strengths for a fixed design. Different n and p may change the sample, so the cross-size plots compare average results. No intervention labels enter a fit. The outcome is absent. The task is to rank altered covariates from two samples.

* Gaussian features are independent standard normals except in the correlation reversal and block designs. Mean changes use a common absolute size and independent signs across coordinates. Spread multiplies a coordinate by the stated factor. Local adds a signed two-standard-deviation shift on the same Bernoulli subset of target rows across all ten coordinates. Correlation reversal constructs five independent pairs with correlations +0.85 and −0.85. Both endpoints belong to the support, even though the simulator uses one coordinate to construct the second. The altered counts measure mechanical edits to the target sample. The ranking truth includes both endpoints.
* Block uses groups of ten with pairwise correlation 0.8 and one randomly designated source per selected block. A mean change moves only the sources. Propagation also moves their 90 neighbors by 80% of the primary shift. In that design hits count designated sources, proxy_at_k counts affected neighbors, and their sum is the number of affected coordinates in the first k positions. Recovered neighborhoods alone cannot establish which member was originally changed.
* Pick uses 1,674 distinct Pick-a-Pic v2 paired items from Multimodal_Metrics_Replay.zip. Each row concatenates 768 prompt, 768 left-image and 768 right-image coordinates. Standardization is frozen over the pre-intervention pool. No votes or IDs enter the model. See data/build_pick.py for the archive hashes and upstream mirror.
* RAG and Rare use 2,964 unique prompt texts from RAGTruth_Replay.zip, represented once by 10,000 TF-IDF unigrams. RAG uses 312 support candidates with document frequency [10%,50%). Rare uses 3,357 with frequency [0.5%,2%). All 10,000 columns enter every ranking. Drop zeros an entry independently with probability a. Insert fills each zero with probability a using a positive corpus value of the same word. Spread scales the weight of every entry by a. Shuffle independently permutes target values within each assigned column, keeping every marginal histogram fixed. There is no post-edit normalization. See data/build_ragtruth.py for the commit and input hash. The license for the source release is included.
* Clean controls assign a pseudo-support but perform no changes. Their hit counts reflect chance and ranking preferences. In particular, a high unconditional feature AUROC can arise from choosing frequent terms. A clean list alone cannot establish whether a shift exists.
* The matrices represent fixed empirical populations. Rows do not overlap within the two domains in a replicate. Rows and terms can recur across replicates. The additional seeds were chosen after inspecting the RAGTruth dependence result. They replicate a simulation on the same corpus. They do not establish out-of-corpus accuracy.

## Methods and verification

The fitting function and Brier utility in rf_source.py are extracted from the user's FSDS [repository](https://github.com/ruanhq-StatsML/FSDS-FeatureSelection_for_DistributionShift/tree/main/python). The domain_classifier.py Git blob is e92bc106401a234b85db7a17e4a107edaf9ce2bb. Only the binary forest adapter is needed. Its original standalone OOB branch references an external OOBVIMPConfig and _domain_oob_mask. This replay instead uses each tree's actual bootstrap membership to ensure that the vote for a row comes strictly from trees that excluded it. The model uses all input coordinates without screening.

* RF-OOB scores the signed increase in the binary Brier loss after shuffling one column across pooled rows. Every column uses the same ten index permutations, independent of the labels. path.cpp accumulates only changes to trees on whose original path that column appeared, including possible repeated splits. verify_rf.py compares this calculation with exhaustive perturbed predictions. This replay uses an adapted OOB evaluation wrapper.
* RF-MDI uses feature_importances_ of that same forest. The domain AUC is an OOB classifier diagnostic and is distinct from feature AUROC. In particular, OOB domain ranks need not be centered exactly at 0.5 under the null.
* MMD ranks the full clipped unbiased RBF MMD squared minus the corresponding deletion statistic, recalculating the median positive distance bandwidth for every removal. The reference is VIMP_mmd_benchmark.py, Git blob 2cba11c9fed0fa1397005383de1242a9183a1f8a. mmd.cpp reuses squared distances and recalculates the median using bounds. Scores are rounded to 14 decimals to remove floating noise at ties. mmd_test.py compares this with the original, including selected high-dimensional columns. MMD covers 50 of 72 settings, including a 100,000-dimensional case. Its O(n squared times p) cost motivated this subset. Missing rows correspond to methods that were not run in that setting.
* Welch is the absolute studentized mean gap. KS is the maximum absolute empirical CDF difference, grouping ties. BF is the absolute two-sample t statistic for distances from each group's median. Its square equals the two-sample Brown-Forsythe F statistic for equal n. BF covers 41 scale, local, sparse, shuffle and control cases.
* Full rankings are evaluated over all p coordinates. AUROC assigns half credit to ties. hits and f1 are H_k and H_k/k for the known support size k. frac_f1 averages tied selections fractionally. top20 and top50 count true coordinates at fixed list lengths. anyhit is the probability of at least one true hit. split is the fraction of support columns actually used by a tree split. true_zero is the fraction of exact zero scores in the support. zeros is the full-column zero fraction. altered_k counts selected columns with at least one edited target value. n_edited counts target entries edited in the support. For discrete and sparse data, assignment and realized edits can differ.
* Intervals use 10,000 percentile bootstrap draws of replicate-level means or paired differences. They are descriptive Monte Carlo intervals, with no simultaneous correction. An observed constant across 20 seeds can give a degenerate interval. Zero observed hits do not establish impossibility.

## Reading the result

For location or scale alone, use the corresponding marginal statistic as a serious comparator. Inspect coverage by split and score ties before interpreting poor high-dimensional recovery. For a co-occurrence intervention, subtract matched clean-list hits to remove frequency preferences. Distinguish isolated pair dependence from the broader dependence that arises in real texts.
