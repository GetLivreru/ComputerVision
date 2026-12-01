#!/usr/bin/env python3
"""HW1 - Image Enhancement with classical methods (OpenCV + NumPy).

Pipeline (single command):  python run_experiment.py

For every image in data/originals/:
  1. build a synthetic degraded version (contrast reduction + Gaussian noise, fixed seed),
  2. apply the enhancement methods with FIXED parameters,
  3. compute PSNR / SSIM / MAE against the original,
  4. save processed images, side-by-side figures, and CSV tables.

No deep learning is used.
"""
import csv
import json
import platform
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import skimage
from skimage.metrics import structural_similarity

# ----------------------------------------------------------------- parameters
SEED = 42                # base seed; image i uses SEED + i (sorted file names)
CONTRAST_ALPHA = 0.4     # degraded = alpha * (img - PIVOT) + PIVOT
PIVOT = 128.0
NOISE_SIGMA = 5.0        # std of Gaussian noise in 8-bit intensity units
STRETCH_PCT = (1, 99)    # percentiles used for linear contrast stretching
NLM_H = 5                # non-local means filter strength (luminance and colour)
NLM_TEMPLATE, NLM_SEARCH = 7, 21

ROOT = Path(__file__).resolve().parent
ORIG_DIR = ROOT / "data" / "originals"
DEG_DIR = ROOT / "data" / "degraded"
OUT_IMG = ROOT / "results" / "images"
OUT_FIG = ROOT / "results" / "figures"

METHODS = ["baseline", "stretch_rgb", "stretch_L", "heq_L", "nlm_stretch_L"]
LABELS = {
    "baseline": "Degraded (baseline)",
    "stretch_rgb": "Stretch per RGB channel",
    "stretch_L": "Stretch on L (Lab)",
    "heq_L": "Hist. equalization on L (Lab)",
    "nlm_stretch_L": "NLM denoise + stretch on L",
}


# --------------------------------------------------------------- degradation
def degrade(img_bgr: np.ndarray, seed: int) -> np.ndarray:
    """Reduce contrast around mid-gray, then add Gaussian noise (clipped to uint8)."""
    rng = np.random.default_rng(seed)
    f = img_bgr.astype(np.float32)
    f = CONTRAST_ALPHA * (f - PIVOT) + PIVOT
    f += rng.normal(0.0, NOISE_SIGMA, f.shape).astype(np.float32)
    return np.clip(np.rint(f), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------- methods
def _stretch(x: np.ndarray) -> np.ndarray:
    """Linear stretch of a float array to [0, 255] using percentile clipping."""
    lo, hi = np.percentile(x, STRETCH_PCT)
    return np.clip((x.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255)


def stretch_rgb(img: np.ndarray) -> np.ndarray:
    """Per-channel stretch (each of B, G, R independently) -> may shift colours."""
    out = np.stack([_stretch(img[..., c]) for c in range(3)], axis=-1)
    return np.rint(out).astype(np.uint8)


def stretch_L(img: np.ndarray) -> np.ndarray:
    """Stretch only the luminance channel L of CIE-Lab; a, b (chroma) untouched."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = np.rint(_stretch(lab[..., 0])).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def heq_L(img: np.ndarray) -> np.ndarray:
    """Global histogram equalization of the L channel of CIE-Lab."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.equalizeHist(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def nlm_stretch_L(img: np.ndarray) -> np.ndarray:
    """Motivated combination: denoise first (so that stretching does not amplify
    the noise), then stretch luminance."""
    den = cv2.fastNlMeansDenoisingColored(img, None, NLM_H, NLM_H, NLM_TEMPLATE, NLM_SEARCH)
    return stretch_L(den)


APPLY = {
    "baseline": lambda im: im.copy(),
    "stretch_rgb": stretch_rgb,
    "stretch_L": stretch_L,
    "heq_L": heq_L,
    "nlm_stretch_L": nlm_stretch_L,
}


# ------------------------------------------------------------------- metrics
def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def l_std(img: np.ndarray) -> float:
    """Std of the L channel: a simple global-contrast descriptor (not a quality metric)."""
    return float(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].std())


def to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------- figures
def comparison_figure(name, orig, results, metrics, path):
    """Side-by-side: original, degraded, and every enhancement (same scale 0-255)."""
    panels = [("Original (reference)", orig, None)] + [
        (LABELS[m], results[m], metrics[m]) for m in METHODS
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.2), constrained_layout=True)
    for ax, (title, im, mt) in zip(axes.ravel(), panels):
        ax.imshow(to_rgb(im), vmin=0, vmax=255)
        t = title if mt is None else f"{title}\nPSNR {mt['psnr']:.2f} dB | SSIM {mt['ssim']:.3f}"
        ax.set_title(t, fontsize=9)
        ax.axis("off")
    fig.suptitle(name, fontsize=12)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def zoom_figure(name, orig, results, path, size=80):
    """Zoomed crop (same window for all methods) to inspect noise and details."""
    h, w = orig.shape[:2]
    y0, x0 = h // 2 - size // 2, w // 2 - size // 2
    items = [("Original", orig)] + [(LABELS[m], results[m]) for m in METHODS]
    fig, axes = plt.subplots(1, len(items), figsize=(2.6 * len(items), 3.2))
    for ax, (t, im) in zip(axes, items):
        ax.imshow(to_rgb(im[y0:y0 + size, x0:x0 + size]), vmin=0, vmax=255,
                  interpolation="nearest")
        ax.set_title(t, fontsize=7)
        ax.axis("off")
    fig.suptitle(f"{name}: centre crop {size}x{size}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def histogram_figure(names, store, path):
    """L-channel histograms for one image to explain stretching vs equalization."""
    name = names[0]
    orig, res = store[name]["orig"], store[name]["results"]
    items = [("Original", orig)] + [(LABELS[m], res[m]) for m in METHODS]
    fig, axes = plt.subplots(1, len(items), figsize=(2.6 * len(items), 2.4), sharey=True)
    for ax, (t, im) in zip(axes, items):
        L = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[..., 0]
        ax.hist(L.ravel(), bins=64, range=(0, 255), color="gray")
        ax.set_title(t, fontsize=7)
        ax.set_xlabel("L")
    fig.suptitle(f"{name}: histogram of L", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------- main
def main():
    for d in (DEG_DIR, OUT_IMG, OUT_FIG):
        d.mkdir(parents=True, exist_ok=True)
    files = sorted(ORIG_DIR.glob("*.png"))
    if not files:
        raise SystemExit(f"No images found in {ORIG_DIR}")

    rows, store = [], {}
    for i, f in enumerate(files):
        name = f.stem
        orig = cv2.imread(str(f), cv2.IMREAD_COLOR)
        deg = degrade(orig, SEED + i)
        cv2.imwrite(str(DEG_DIR / f"{name}_degraded.png"), deg)

        results, metrics = {}, {}
        (OUT_IMG / name).mkdir(exist_ok=True)
        for m in METHODS:
            out = APPLY[m](deg)
            results[m] = out
            cv2.imwrite(str(OUT_IMG / name / f"{m}.png"), out)
            metrics[m] = dict(psnr=psnr(orig, out), ssim=ssim(orig, out), mae=mae(orig, out))
            rows.append(dict(image=name, method=m, psnr_db=round(metrics[m]["psnr"], 3),
                             ssim=round(metrics[m]["ssim"], 4), mae=round(metrics[m]["mae"], 3),
                             L_std=round(l_std(out), 2)))
        rows.append(dict(image=name, method="original_reference", psnr_db="", ssim="",
                         mae="", L_std=round(l_std(orig), 2)))
        store[name] = dict(orig=orig, results=results)
        comparison_figure(name, orig, results, metrics, OUT_FIG / f"{name}_comparison.png")
        zoom_figure(name, orig, results, OUT_FIG / f"{name}_zoom.png")
        print(f"[done] {name}")

    histogram_figure(list(store), store, OUT_FIG / "histograms_L.png")

    # per-image metrics
    with open(ROOT / "results" / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # mean over images
    summary = []
    for m in METHODS:
        sel = [r for r in rows if r["method"] == m]
        summary.append(dict(method=m,
                            psnr_db=round(float(np.mean([r["psnr_db"] for r in sel])), 3),
                            ssim=round(float(np.mean([r["ssim"] for r in sel])), 4),
                            mae=round(float(np.mean([r["mae"] for r in sel])), 3)))
    with open(ROOT / "results" / "metrics_mean.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    params = dict(seed=SEED, contrast_alpha=CONTRAST_ALPHA, pivot=PIVOT, noise_sigma=NOISE_SIGMA,
                  stretch_percentiles=STRETCH_PCT, nlm_h=NLM_H, nlm_template=NLM_TEMPLATE,
                  nlm_search=NLM_SEARCH, python=platform.python_version(),
                  opencv=cv2.__version__, numpy=np.__version__, scikit_image=skimage.__version__,
                  matplotlib=matplotlib.__version__, images=[f.name for f in files])
    (ROOT / "results" / "params.json").write_text(json.dumps(params, indent=2))
    print("Mean metrics:")
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
