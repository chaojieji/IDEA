#!/usr/bin/env bash
# Sec. 4.1.2, classifiers with context biases (taxi / cucumber CNNs trained with 0-100% tagged images), Table 1.
#   1. error rates of the five CNNs on the bias-conflicting test set (paper: 0.03, 0.78, 0.89, 0.96, 1.00)
#   2. U, R, S, W of the concept "tag" for each CNN with seeds 0, 1, 2
# Reads data/tag_bias (test images, tag masks and the five trained CNNs, not included; layout in data/README.md).
# Run from any folder:
#   bash scripts/reproduce_sec4.1.2.sh
# Environment variables: PYTHON (default python), SEEDS (default "0 1 2"), RATES (default "0 25 50 75 100"),
# OUT (default results/sec4.1.2).
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
SEEDS=${SEEDS:-"0 1 2"}
RATES=${RATES:-"0 25 50 75 100"}
OUT=${OUT:-results/sec4.1.2}
[ -d data/tag_bias ] || { echo "data/tag_bias not found, see data/README.md" >&2; exit 1; }

echo "== Error rates on the bias-conflicting test set"
# shellcheck disable=SC2086
$PYTHON -m experiments.tag_bias.evaluate_bias_conflicting --root data/tag_bias --tag_rates $RATES

for rate in $RATES; do
  for seed in $SEEDS; do
    echo "== IDEA, tagging rate $rate%, seed $seed"
    $PYTHON main.py --config configs/configs.py:tag_bias --config.data.data_root=data --config.data.tag_rate="$rate" \
        --config.seed="$seed" --config.results_dir="$OUT/tag_$rate/seed$seed"
  done
done
