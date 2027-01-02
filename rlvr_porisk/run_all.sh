#!/usr/bin/env bash
# Runs every (pair, arm, seed) cell; finished cells are skipped so the script can be resumed.
set -u
cd "$(dirname "$0")"
OUT=${OUT:-../results/rlvr}
SEEDS=${SEEDS:-"0 1"}
PAIRS=${PAIRS:-"arc_e2c csqa2arc mmlu_stem2hum swebench_loc"}
ARMS=${ARMS:-"uniform porisk cov_iw"}
mkdir -p "$OUT/logs"
for seed in $SEEDS; do
  for pair in $PAIRS; do
    for arm in $ARMS; do
      if [ -f "$OUT/$pair/${arm}_seed${seed}.json" ]; then
        echo "skip $pair $arm $seed"; continue
      fi
      echo "=== $pair $arm seed=$seed $(date -u +%H:%M:%S)"
      python3 run_rlvr.py --pair "$pair" --arm "$arm" --seed "$seed" --out "$OUT" "$@" \
        > "$OUT/logs/${pair}_${arm}_seed${seed}.log" 2>&1
      grep -E "^\[eval\]" "$OUT/logs/${pair}_${arm}_seed${seed}.log" | tail -1
    done
  done
done
echo ALL_DONE
