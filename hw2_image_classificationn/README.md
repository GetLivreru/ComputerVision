# HW2 - Image Classification with Transfer Learning

Computer Vision, Fall 2026. Oxford-IIIT Pet (37 breeds) + MobileNetV3-Small (ImageNet-1K).
Three strategies are compared with identical data, splits, preprocessing and metrics:

1. **Full fine-tuning** - last Linear replaced (1024 -> 37), the whole network is trained.
2. **Classifier-head training** - `model.features` frozen (also BatchNorm statistics, the
   feature extractor is kept in `eval()` mode); trainable: `classifier[0]` Linear(576->1024)
   and `classifier[3]` Linear(1024->37) only (Hardswish/Dropout have no parameters).
3. **Frozen features + scikit-learn** - 576-d vector after `features` + `avgpool`;
   `StandardScaler` (fitted on train only) + LogisticRegression / LinearSVC / RandomForest.

## Environment

Record your own versions in `results/*/metrics.json` (written automatically: Python, PyTorch,
TorchVision, scikit-learn, NumPy, device). Minimum: Python >= 3.10.

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Dataset

Oxford-IIIT Pet, Parkhi, Vedaldi, Zisserman, Jawahar, *Cats and Dogs*, CVPR 2012.
Homepage: https://www.robots.ox.ac.uk/~vgg/data/pets/ . License: Creative Commons
Attribution-ShareAlike 4.0 International; the copyright of the individual images remains with
their original owners. **The images are NOT redistributed in this repository**; they are
downloaded automatically by `torchvision.datasets.OxfordIIITPet(download=True)` into `./data`
(about 800 MB) the first time any script runs. Official partitions are used: `trainval`
(3680 images) and `test` (3669 images). Only `trainval` is split (80/20, stratified by breed,
seed 42) into train/val; the split indices are stored in `splits/split_seed42.json`
(created on first run, committed to the repository), per-breed counts in
`results/split_counts.csv`.

## Reproduce everything

    ./run_all.sh

or step by step:

    python src/train_nn.py --mode full
    python src/train_nn.py --mode head
    python src/feature_classifier.py
    python src/make_assets.py          # tables + figures (needs results of the three steps)
    python src/make_report.py          # report.pdf (set REPO_URL inside first)

Outputs: `results/full/`, `results/head/`, `results/features/` (metrics.json, history,
confusion matrices, test predictions, best checkpoint `best.pt`), `results/results_table.{csv,md}`,
`results/figures/`.

## Protocol / reproducibility

* Seeds: `random`, `numpy`, `torch` (+CUDA) all set to 42 in `common.set_seed`; DataLoader
  shuffling uses a seeded `torch.Generator`; workers are seeded via `worker_init_fn`;
  scikit-learn models use `random_state=42`.
* Deterministic mode: `torch.use_deterministic_algorithms(True, warn_only=True)`,
  `cudnn.deterministic=True`, `cudnn.benchmark=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
  Remaining sources of variation: GPU/CPU model and library versions (results are not
  guaranteed to be bit-identical across hardware), operations that only warn when no
  deterministic implementation exists, and wall-clock times.
* The test set is evaluated once per approach, after model selection on the validation set
  (best validation accuracy checkpoint / best validation accuracy configuration). It is
  never used for early stopping, hyper-parameter or classifier selection.
* Hyper-parameters (documented in each `metrics.json`): AdamW, cosine schedule,
  weight decay 1e-4, batch size 32, 10 epochs; lr 3e-4 (full) and 1e-3 (head); they were fixed
  a priori and were not tuned on the test set.
* `--smoke` runs the code on a tiny synthetic dataset with random weights (offline code test
  only; its numbers are meaningless).
