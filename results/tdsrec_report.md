# TDSRec and other real-X datasets: FSDS (PermuCATE) vs SGShift vs slope-change z

Pipeline code: `python/tdsrec_digest.py` (278 features: 54 categorical ids, 152 + 72 ordinal buckets, 36 sequential fields x {length, diversity, most recent token}),
`python/tdsrec_attribution.py` (semi-synthetic, ground truth), `python/tdsrec_natural.py` (natural drift), `python/realx_semisyn.py` + `python/summarize_realx.py` (other datasets).
Note: `TDSRec_DataDigestion.zip` was not available on this machine; the digestion was rebuilt from the written spec.

## 1. Natural day-to-day drift (click label; days 1-7, 1000 sessions = 12k rows per day) -- `results/tdsrec/natural/summary.md`
* Concept drift is not detectable: slope-change permutation tests (max / HC / sum of squares) have p >= 0.055 for all pairs.
* Covariate shift is small and grows with the gap (domain-classifier AUC 0.51 for 1->2, 0.56-0.60 for 1->3..7).
* A day-1 model keeps its AUC on later days (about 0.72-0.73 throughout).
* Removing the top-k attributed features from the day-1 model is no better than removing k random features for any method (mean difference within +-0.002 AUC); the methods' rankings are mutually uncorrelated (Spearman ~ 0). With no drift there is nothing to localise, so this is the expected outcome.

## 2. Semi-synthetic on real TDSRec X (injected sparse concept drift, 14 drifting features of 278) -- `results/tdsrec/semisyn/summary.md`
12 paired replicates over day pairs 1-2 ... 6-7 x shift 1.0 / 0.25. SGShift (BIC) beats PermuCATE on AUC (paired difference -0.09 [-0.15, -0.02] at x1, -0.10 [-0.16, -0.03] at x0.25); on AUPRC the differences are not significant. The z-score has the best AUC but a poor AUPRC at x1 (heterogeneous bucket / frequency features make the quadratic test noisy), where PermuCATE is better on AUPRC (+0.081 [+0.019, +0.144]).

## 3. Five more real X pools (PBMC3k, Isolet, MNIST, HAR, Bioresponse) -- `results/realx_summary.md`
Same injection, 6 replicates per dataset and shift. Pooled over all (dataset, replicate) pairs PermuCATE is below SGShift and the z-score on AUC (paired differences -0.03 to -0.07; CIs exclude 0 except PermuCATE vs SGShift at x0.25), and statistically indistinguishable from SGShift on AUPRC lift. AUPRC lift over chance, by dataset (shift x1 / x0.25, PermuCATE): HAR 3 / 2, Isolet 4 / 2, MNIST 4 / 2, Bioresponse 10 / 2, PBMC3k 79 / 27 (p = 8949, very sparse drift); the z-score is 3-16x / 2-5x on the first four and 108x / 50x on PBMC3k.
