#!/usr/bin/env bash
# 速成: TinyStories 2M tokens → 小模型 500 iter → out/speedrun.pk
set -euo pipefail
cd "$(dirname "$0")"
python prepare_data.py --out data/mix --sources stories --token-budget "${TOKEN_BUDGET:-2000000}"
python train_bpe.py config/speedrun.py "$@"
ls -lh out/speedrun.pk out/speedrun/ckpt.pt
