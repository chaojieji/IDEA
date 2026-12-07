#!/usr/bin/env bash
# Sec. 4.1.1, classifier with compositional logic (CelebA-HQ smile, concept "mouth").
#   1. p(y_hat | V), p(y_hat | B), p(y_hat | V, B) of the smile classifier on the test images
#   2. U, R, S, W of "mouth" with seeds 0, 1, 2 (paper: U = 0.00, R = 0.00, S = 0.56, W = 0.56)
# Reads data/celeba_smiling (test images, mouth masks and the trained classifier, not included; layout in
# data/README.md). Run from any folder:
#   bash scripts/reproduce_sec4.1.1.sh
# Environment variables: PYTHON (default python), SEEDS (default "0 1 2"), OUT (default results/sec4.1.1).
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
SEEDS=${SEEDS:-"0 1 2"}
OUT=${OUT:-results/sec4.1.1}
[ -d data/celeba_smiling ] || { echo "data/celeba_smiling not found, see data/README.md" >&2; exit 1; }

echo "== Classifier on the test images"
$PYTHON -m experiments.celeba_smiling.evaluate_classifier --data data/celeba_smiling

for seed in $SEEDS; do
  echo "== IDEA, seed $seed"
  $PYTHON main.py --config configs/configs.py:celeba_smiling --config.data.data_root=data --config.seed="$seed" \
      --config.results_dir="$OUT/seed$seed"
done
