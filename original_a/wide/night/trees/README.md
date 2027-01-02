# Forest size and variable screening

## Restore

This add-on uses FSDS_Covariate_Expanded.zip and FSDS_PN_Ablation_v001.zip. For a clean restore extract both bases, this tree add-on, and a single latest verified FSDS_Covariate_State_*.zip containing wide/night/trees/trees.sqlite. Verify SHA256SUMS, HARD_SHA256SUMS, TREES_SHA256SUMS and NIGHT_SHA256SUMS from the common root with sha256sum -c. The original and p/n workers keep their own locks. Do not overwrite live data. See wide/NIGHTLY.md and wide/night/hard/README.md. A fresh host needs bash bootstrap.sh from wide.

From wide/ use these commands. Only launch the long-running command if check.py says idle. The tree process holds its own exclusive lock and skips every committed paired seed.

    source env.sh
    python -B night/trees/check.py
    python -Bu night/trees/treegrid.py 3 >>night/trees/run.log 2>&1

To summarize, verify the original implementation on the first completed seeds, and back up all queues from wide/:

    source env.sh
    python -B night/trees/collect.py --seeds
    python -B night/trees/verify_prefix.py
    python -B night/hard/report.py
    python night/freeze.py /mnt/data/FSDS_Covariate_State_$(date -u +%Y%m%dT%H%M%SZ).zip

Before uploading a checkpoint verify its manifest, integrity of each SQLite backup, and presence of trees.sqlite. The online checkpoint stores committed records. The tree code is in this add-on. Small Python workers share a single queue across 3 processes and native libraries use 1 thread per process. Monitor RAM and storage before starting. The new workers wait below 65 MiB of free space. A failure is retried up to three times and logged in errors.log. If interrupted, rerun the launcher when its lock is free. SQLite primary keys prevent double-counting.

## Frozen comparisons

The original p/n design, matrix generator, shifted columns, domains, seeds 2451+7919×r, permutation draws, tie order, W1 ranking and random-subset order are unchanged. The p/n denominator is the sample count of one domain. The first configurations emphasize high p/n. Remaining cells are exactly the previous 15,435 designs, with 30 paired seed IDs apiece. The generator asserts the sets agree. A trial is committed only after every applicable screening strategy and tree count has finished. No results from other grids are pooled with these runs. A replay of 150 trees is paired with the other tree counts and does not add independent seeds to the previous ablation.

Each variable set has one forest with nested prefixes of 50, 150, 300 and 600 trees. The RF-OOB score is recomputed at each prefix with 10 common permutations and row-specific OOB Brier loss. prefix.py yields partial forests from the existing sklearn builder. The full set, W1 top 20% and 50%, plus uniform random subsets of identical widths share the same tree random seeds. As in the parent implementation mtry is floor(sqrt(width)), so changing width changes mtry. The same labeled sample is used to screen and rank. These are ranking-recovery measurements, not a claim of calibrated post-selection inference. Support is used solely for generation, evaluation and scheduling applicable screen sizes. At 40% density only top 50% is eligible. When width equals k the screening rule completely determines F1 regardless of the ranking.

## Interpreting the tables

- counts.csv includes every partially or fully committed cell. curves30.csv and paired30.csv require all 30 seed IDs. seeds.csv.gz includes input hash, seed, time and sufficient statistics at every prefix. t intervals describe paired Monte Carlo variation pointwise, without multiplicity adjustment. Comparisons use A minus B. Rows with screen_against_more_trees compare W1 screening at 150 trees against full 300 or 600, while screen_at_fixed_trees removes the tree-count change. both_against_baseline compares both changes with unfiltered 150. The W1 ranking alone is an additional comparator.
- coverage is the share of all planted coordinates used at least once in an actual internal split. It counts omitted planted coordinates as uncovered. coverage_given_retained divides total covered by total retained over 30 seeds. Each row reports mean discarded, mean retained without a split, then mean split without reaching top k. The latter two depend on forest size. Net hits equal k minus these three counts plus unsplit hits. An unused coordinate can enter top k when zero or negative scores are present. F1_fractional checks sensitivity to tied ranks and F1_without_unsplit_hits omits those unsplit hits. mean_split_nodes_per_true is the mean number of actual split nodes per planted coordinate, including repeats. The prior 150-tree ratio table used positive MDI, so compare with the consistently counted coverage here.
- cpu_sec is per-fit process time for selection, column materialization, cumulative training to that prefix and the permutation score at that prefix. Earlier prefix rescoring is excluded. It omits shared data generation, common draws, evaluation, job scheduling and I/O. Times are measured in a shared environment and do not estimate total wall time by summing model rows. W1 cost is included per screened fit comparison. Growth and CPU costs differ with mtry. The 600-tree and screened 150-tree arms are different compute budgets.
