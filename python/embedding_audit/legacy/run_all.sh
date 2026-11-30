#!/usr/bin/env bash
# Frozen record of the original multi-script pipeline (reproduces results*/ and the report).
# For new work use ../meta_embed/ instead.
# Full pipeline. data/ holds downloaded text, meta-features and embeddings (not committed).
set -e
cd "$(dirname "$0")/.."   # run from embedding_audit/

# 1) public text tasks (rotten_tomatoes, emotion, CoLA) x 3 embeddings
python legacy/prepare.py --n 8000
python legacy/run_audit.py --jobs 3 && python legacy/sens_c.py && python legacy/summarize.py

# 2) ModaSense text modality
hf download ModaSense/emotion --repo-type dataset --include 'data/*.parquet' --local-dir data/modasense
python legacy/modasense_audit.py --jobs 3 && python legacy/summarize_modasense.py

# 3) ChronoBerg valence regression
python legacy/chronoberg_prepare.py
python legacy/chronoberg_audit.py --reps 6 && python legacy/chronoberg_screen.py && python legacy/summarize_chrono.py

# 4) figures + report
python legacy/make_figures.py
(cd report && pdflatex -interaction=nonstopmode report.tex >/dev/null && pdflatex -interaction=nonstopmode report.tex >/dev/null)
