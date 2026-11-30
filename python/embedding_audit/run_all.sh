#!/usr/bin/env bash
# Full pipeline. data/ holds downloaded text, meta-features and embeddings (not committed).
set -e
cd "$(dirname "$0")"

# 1) public text tasks (rotten_tomatoes, emotion, CoLA) x 3 embeddings
python prepare.py --n 8000
python run_audit.py --jobs 3 && python sens_c.py && python summarize.py

# 2) ModaSense text modality
hf download ModaSense/emotion --repo-type dataset --include 'data/*.parquet' --local-dir data/modasense
python modasense_audit.py --jobs 3 && python summarize_modasense.py

# 3) ChronoBerg valence regression
python chronoberg_prepare.py
python chronoberg_audit.py --reps 6 && python chronoberg_screen.py && python summarize_chrono.py

# 4) figures + report
python make_figures.py
(cd report && pdflatex -interaction=nonstopmode report.tex >/dev/null && pdflatex -interaction=nonstopmode report.tex >/dev/null)
