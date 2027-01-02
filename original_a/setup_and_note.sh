#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if ! python3.12 -m venv .venv; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq python3.12-venv g++
  python3.12 -m venv .venv
fi
.venv/bin/pip install -q -r requirements-core.txt
.venv/bin/pip install -q xgboost
g++ -std=c++17 -fPIC -shared -O3 -march=native -ffast-math wide/hs.cpp -o wide/hs.so
g++ -std=c++17 -fPIC -shared -O3 -march=native -ffast-math wide/baseline/path.cpp -o wide/baseline/path.so
g++ -std=c++17 -fPIC -shared -O3 -march=native -ffast-math wide/baseline/mmd.cpp -o wide/baseline/mmd_core.so
echo setup_ok
