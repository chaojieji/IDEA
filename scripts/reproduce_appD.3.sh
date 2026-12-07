#!/usr/bin/env bash
# App. D.3, optimization effectiveness of the distribution estimator on bitwise data (OR, AND, XOR) with known PID atoms.
# Prints R, U_x1, U_x2, S next to the ground truth (paper: OR / AND R = 0.31, S = 0.5 bits; XOR S = 1 bit).
# Needs no data and runs on the CPU (about 5 minutes on 32 cores). Run from any folder:
#   bash scripts/reproduce_appD.3.sh
# Environment variable: PYTHON (default python).
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}

CUDA_VISIBLE_DEVICES="" $PYTHON -m experiments.synthetic_bitwise --tasks OR AND XOR --num_samples 500 --steps 600 --seed 0
