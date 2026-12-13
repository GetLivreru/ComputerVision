#!/usr/bin/env bash
# Reproduces all HW2 experiments and regenerates every table/figure of the report.
# The dataset (~800 MB) is downloaded automatically into ./data on the first run.
set -euo pipefail
cd "$(dirname "$0")"
python src/train_nn.py --mode full        # approach 1: full fine-tuning
python src/train_nn.py --mode head        # approach 2: classifier-head training
python src/feature_classifier.py          # approach 3: frozen features + sklearn
python src/make_assets.py                 # tables, confusion matrices, examples, curves
