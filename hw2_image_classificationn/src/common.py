"""Shared utilities for HW2 (transfer learning on Oxford-IIIT Pet with MobileNetV3-Small).

Everything that must be identical across the three approaches lives here:
seeding, dataset + split protocol, preprocessing, model construction, evaluation.

--smoke mode (used only to test the code without internet): a tiny synthetic dataset and
randomly initialised weights. Smoke results are meaningless and must never be reported.
"""
import colorsys
import json
import os
import platform
import random
from pathlib import Path

# must be set before CUDA is initialised for deterministic cuBLAS
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import sklearn
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import models
from torchvision import transforms as T

SEED = 42
NUM_CLASSES = 37
VAL_FRACTION = 0.2
ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------- seeding
def set_seed(seed: int = SEED, deterministic: bool = True) -> dict:
    """Seed Python, NumPy and PyTorch; optionally request deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    # warn_only: an op without a deterministic implementation warns instead of crashing
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    return {"seed": seed, "deterministic_algorithms": deterministic,
            "cudnn_deterministic": deterministic, "cudnn_benchmark": False}


def worker_init_fn(worker_id: int):
    s = SEED + worker_id
    np.random.seed(s)
    random.seed(s)


def versions() -> dict:
    return {"python": platform.python_version(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "scikit_learn": sklearn.__version__,
            "numpy": np.__version__, "cuda_available": torch.cuda.is_available(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "platform": platform.platform()}


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------- dataset
class SyntheticPets(Dataset):
    """Tiny class-coloured random images, ONLY for smoke-testing the pipeline offline."""

    def __init__(self, split, transform=None):
        n = 12 if split == "trainval" else 6
        self._labels = [c for c in range(NUM_CLASSES) for _ in range(n)]
        self.classes = [f"class_{c:02d}" for c in range(NUM_CLASSES)]
        self.split, self.transform = split, transform

    def __len__(self):
        return len(self._labels)

    def __getitem__(self, i):
        c = self._labels[i]
        rng = np.random.default_rng(i + (100000 if self.split == "test" else 0))
        base = np.array(colorsys.hsv_to_rgb(c / NUM_CLASSES, 0.7, 0.8)) * 255
        img = np.clip(base + rng.normal(0, 40, (160, 160, 3)), 0, 255).astype(np.uint8)
        img = Image.fromarray(img)
        return (self.transform(img) if self.transform else img), c


def base_dataset(root, split, transform=None, smoke=False):
    """Official Oxford-IIIT Pet partition ('trainval' or 'test'), 37 breed labels."""
    if smoke:
        return SyntheticPets(split, transform)
    return torchvision.datasets.OxfordIIITPet(root=str(root), split=split,
                                              target_types="category", download=True,
                                              transform=transform)


# ------------------------------------------------------------------ transforms
def get_transforms(smoke=False):
    """Eval transform = the one shipped with the pre-trained weights
    (resize 256 bilinear, center-crop 224, ImageNet mean/std). The training transform adds
    augmentation (random resized crop, flip, mild colour jitter) and uses the SAME mean/std."""
    if smoke:
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        eval_tf = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BILINEAR),
                             T.CenterCrop(224), T.ToTensor(), T.Normalize(mean, std)])
    else:
        eval_tf = models.MobileNet_V3_Small_Weights.DEFAULT.transforms()
        mean, std = list(eval_tf.mean), list(eval_tf.std)
    train_tf = T.Compose([
        T.RandomResizedCrop(224, scale=(0.6, 1.0), interpolation=T.InterpolationMode.BILINEAR),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.2, 0.2, 0.2),
        T.ToTensor(), T.Normalize(mean, std)])
    return train_tf, eval_tf


# ---------------------------------------------------------------------- splits
def make_splits(root, smoke=False, path=None):
    """Stratified (by breed) 80/20 split of the OFFICIAL trainval partition.
    Saved to splits/ so that every script and every machine uses identical partitions."""
    path = Path(path or ROOT / "splits" / ("smoke_split.json" if smoke else "split_seed42.json"))
    if path.exists():
        return json.loads(path.read_text())
    ds = base_dataset(root, "trainval", None, smoke)
    labels = np.array(ds._labels)
    idx = np.arange(len(labels))
    tr, va = train_test_split(idx, test_size=VAL_FRACTION, stratify=labels, random_state=SEED)
    test_labels = np.array(base_dataset(root, "test", None, smoke)._labels)
    cls = ds.classes
    counts = {"class": cls,
              "train": np.bincount(labels[tr], minlength=NUM_CLASSES).tolist(),
              "val": np.bincount(labels[va], minlength=NUM_CLASSES).tolist(),
              "test": np.bincount(test_labels, minlength=NUM_CLASSES).tolist()}
    split = {"seed": SEED, "val_fraction": VAL_FRACTION, "n_trainval": int(len(idx)),
             "train_idx": sorted(tr.tolist()), "val_idx": sorted(va.tolist()),
             "counts_per_class": counts}
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(split))
    return split


def get_subsets(root, smoke=False):
    """Returns dict of datasets: train (augmented), train_eval (no aug, to measure the
    train/test gap and to extract features), val, test; plus class names."""
    train_tf, eval_tf = get_transforms(smoke)
    split = make_splits(root, smoke)
    ds_aug = base_dataset(root, "trainval", train_tf, smoke)
    ds_eval = base_dataset(root, "trainval", eval_tf, smoke)
    ds_test = base_dataset(root, "test", eval_tf, smoke)
    return {"train": Subset(ds_aug, split["train_idx"]),
            "train_eval": Subset(ds_eval, split["train_idx"]),
            "val": Subset(ds_eval, split["val_idx"]),
            "test": ds_test, "classes": ds_eval.classes, "split": split}


def make_loader(ds, batch_size, shuffle=False, num_workers=2, seed=SEED):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      worker_init_fn=worker_init_fn, generator=g,
                      pin_memory=torch.cuda.is_available())


# ----------------------------------------------------------------------- model
def build_model(smoke=False):
    """MobileNetV3-Small, ImageNet-1K weights, final Linear replaced by 37 outputs.
    classifier = [Linear(576->1024), Hardswish, Dropout(0.2), Linear(1024->37)]"""
    weights = None if smoke else models.MobileNet_V3_Small_Weights.DEFAULT
    m = models.mobilenet_v3_small(weights=weights)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, NUM_CLASSES)
    return m


def count_params(m):
    total = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return trainable, total


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps, loss_sum, n = [], [], 0.0, 0
    ce = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss_sum += ce(out, y).item()
        n += len(y)
        ys.append(y.cpu().numpy())
        ps.append(out.argmax(1).cpu().numpy())
    return loss_sum / n, np.concatenate(ys), np.concatenate(ps)


def metrics_from_preds(y, p):
    return {"accuracy": float(accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, average="macro")),
            "confusion_matrix": confusion_matrix(y, p, labels=list(range(NUM_CLASSES)))}
