# IDEA: Unwrapping Visual Black-box Models by Interaction Decomposition

Code for **"IDEA: Unwrapping Visual Black-box Models by Interaction Decomposition"**.

Concept-based explanations usually give each concept one importance score. IDEA instead decomposes the information a
concept V carries about a black-box classifier's prediction, together with its visual context B, by Partial Information
Decomposition (PID):

- **Uniqueness U:** information only the concept provides.
- **Redundancy R:** information the concept shares with its context.
- **Synergy S:** information that only appears when the concept and its context occur together.

IDEA only queries the classifier's outputs and needs no concept annotations. It has two stages:

1. **Concept parser**: Tag2Text proposes concepts, Grounded-SAM localizes them, and CLIP filters out
   mislabelled concept–foreground pairs. This repository does not include it; IDEA reads the images and concept masks
   it produces from `data/`.
2. **Concept score decomposer** (`main.py`, `idea/`): a neural distribution estimator learns the distribution q* of
   concepts and contexts from which U, R and S follow.

## Repository structure

```
main.py                       run IDEA for a classifier, a class and its concepts
configs/
  configs.py                  experiment presets (celeba_smiling, tag_bias, imagenet)
  imagenet_concepts.py        ImageNet classes and their concepts
idea/                         the method
  classifiers.py              classifiers to explain, p(y=1|x) of the target class
  data.py                     images + concept masks, resampling of a batch to p(y)
  images.py                   concept (V) and context (B) images
  estimator.py                distribution estimator and PID atoms
  sinkhorn.py                 projection of q onto the marginal constraints
experiments/
  celeba_smiling/             p(y_hat | .) of the smile classifier
  tag_bias/                   error rates on the bias-conflicting test set
  synthetic_bitwise.py        bitwise data with known PID atoms
scripts/
  reproduce_sec4.1.1.sh       for celeba_smiling
  reproduce_sec4.1.2.sh       for tag_bias
  reproduce_appD.3.sh         for bitwise data, needs no data
data/                         layout of the images, masks and classifiers
```

## Installation

```bash
conda create -n idea python=3.9
conda activate idea
pip install -r requirements.txt
```

All commands are run from the repository root. A GPU is recommended; everything also runs on the CPU, only slower.

## Experiments

The scripts read the test images, concept masks and trained classifiers from `data/celeba_smiling/` and `data/tag_bias/`. Each
script runs IDEA with seeds 0, 1 and 2, prints the scores of every run and saves them in `results/sec4.1.1/` or
`results/sec4.1.2/` (one JSON per seed, see [Output](#output)).

The scripts call `main.py`, which takes an [ml_collections](https://github.com/google/ml_collections) config preset
from `configs/configs.py`; any field can be overridden on the command line, e.g. `--config.seed=1`.

### Sec. 4.1.1: classifier with compositional logic

```bash
bash scripts/reproduce_sec4.1.1.sh      
```

A ResNet-18 smile classifier is trained so that neither the mouth nor its context alone predicts the smile, only their
combination. The script first checks this on the test images, then decomposes the concept *mouth*.

### Sec. 4.1.2: classifiers with context biases

```bash
bash scripts/reproduce_sec4.1.2.sh       
```

Five CNNs separate taxis from cucumbers. They were trained with 0-100 % of the images carrying a class tag ("T" or "C").
The script prints their error rates on the bias-conflicting test set (tags swapped), then decomposes the concept *tag*
for each CNN.

## Output

Every concept gives `results/<dataset>/<class>/<concept>.json`:

| Field | Meaning |
|---|---|
| `U_concept`, `U_context` | uniqueness of the concept and of its context |
| `R`, `S` | redundancy and synergy |
| `W` | aggregate score `U_concept + R + S`, used to rank concepts |
| `best_record` | raw values (`unique_x`, `unique_z`, ...) at the iteration with the lowest loss |

## Reproducing the bitwise experiment (App. D.3)

On bitwise data the PID atoms are known exactly, so this checks the estimator without any data.

```bash
bash scripts/reproduce_appD.3.sh
```

## License

The code is released under the Apache License 2.0 (`LICENSE`). The images used in the experiments come from
CelebAMask-HQ and ImageNet and are subject to the terms of these datasets.
