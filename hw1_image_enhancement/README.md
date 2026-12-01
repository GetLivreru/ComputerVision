# HW1 - Image Enhancement (classical methods)

Computer Vision, Fall 2026. OpenCV + NumPy only (no deep learning).

## Run

    pip install -r requirements.txt
    python run_experiment.py

The command reads `data/originals/*.png`, creates the degraded images, applies all
methods, computes metrics and writes figures. Runtime is under a minute on a CPU.

Tested with: Python 3.12.3, OpenCV 5.0.0.93, NumPy 2.5.4, scikit-image 0.26.0,
Matplotlib 3.11.2 (exact versions are also saved in `results/params.json`).

## Degradation (fixed, reproducible)

`degraded = clip(0.4 * (img - 128) + 128 + N(0, 5^2))`, rounded to uint8.
Noise seed for image *i* (files sorted by name) is `42 + i`.

## Methods

| Key | Description |
|---|---|
| baseline | degraded image, no processing |
| stretch_rgb | linear stretch of each B, G, R channel independently (1st-99th percentile -> 0-255) |
| stretch_L | linear stretch (same percentiles) of the L channel of CIE-Lab only, a/b untouched |
| heq_L | global histogram equalization of the L channel in CIE-Lab |
| nlm_stretch_L | combination: Non-Local Means (h=5, template 7, search 21) followed by stretch_L |

## Structure

    run_experiment.py        whole pipeline
    data/originals/          4 reference photographs (sources/licenses: data/SOURCES.md)
    data/degraded/           synthetic degraded versions
    results/images/<img>/    processed image for every method
    results/figures/         side-by-side comparisons, zoomed crops, L histograms
    results/metrics.csv      PSNR, SSIM, MAE (+ std of L) for every image and method
    results/metrics_mean.csv mean over the 4 images
    results/params.json      parameters and library versions
    report.pdf               report (rebuild: pip install reportlab pandas; python make_report.py)

## Notes

Original images are used as a reference only because the degradation is synthetic;
in real scenes a clean reference is normally not available.
