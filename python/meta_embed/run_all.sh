#!/usr/bin/env bash
# Pipeline behind the report: fetch -> embed (cached in data/) -> meta-features -> heads -> CSV -> LaTeX tables.
set -e
cd "$(dirname "$0")"; mkdir -p results
python fetch_data.py emotion chronoberg

# ChronoBerg valence regression, block-grouped CV
python meta_embed.py data/chronoberg.parquet --reg --model leaf --heads linear --out results/chrono_leaf_linear.csv
python meta_embed.py data/chronoberg.parquet --reg --model leaf --heads nonlinear --out results/chrono_leaf_histgb.csv
python meta_embed.py data/chronoberg.parquet --reg --model leaf mpnet --heads rf xgb mlp --out results/chrono_pca_registry.csv      # PCA-30(Z)+M
python meta_embed.py data/chronoberg.parquet --reg --model minilm --heads linear rf_full xgb_full mlp_full --out results/chrono_minilm_full.csv   # full Z+M, no PCA
python meta_embed.py data/chronoberg.parquet --reg --model leaf --heads rf xgb mlp --t0 8 --out results/chrono_temporal_registry.csv   # forward in time

# emotion (binary), stratified CV
python meta_embed.py data/emotion.parquet --model minilm mpnet --heads rf xgb mlp --out results/emotion_pca_registry.csv
python meta_embed.py data/emotion.parquet --model minilm --heads linear rf_full xgb_full mlp_full --out results/emotion_minilm_full.csv

# meta-features as the response (MSE of M_j ~ Z); RF/XGB/MLP versions are slow
# python meta_embed.py data/chronoberg.parquet --model minilm --e1 --out results/e1_chrono_minilm.csv

python tables.py > heads_table.tex
