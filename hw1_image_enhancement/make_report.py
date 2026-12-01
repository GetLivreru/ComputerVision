#!/usr/bin/env python3
"""Builds report.pdf for HW1 from results/metrics*.csv and results/figures/*.png.
Run after run_experiment.py:  python make_report.py
(Requires: pip install reportlab pandas)"""
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

ROOT = Path(__file__).resolve().parent
REPO_URL = "https://github.com/GetLivreru/cv-hw1-image-enhancement"

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=13, spaceAfter=4, spaceBefore=6)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=10.5, spaceAfter=3, spaceBefore=6)
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9, leading=11.6, spaceAfter=3)
SM = ParagraphStyle("SM", parent=B, fontSize=7.6, leading=9.2)
CELL = ParagraphStyle("CELL", parent=B, fontSize=7.6, leading=9, spaceAfter=0, alignment=1)
CAP = ParagraphStyle("CAP", parent=B, fontSize=8, leading=9.5, textColor=colors.HexColor("#333333"))

LABELS = {"baseline": "Baseline (degraded)", "stretch_rgb": "Stretch per RGB channel",
          "stretch_L": "Stretch on L (Lab)", "heq_L": "Hist. equalization on L (Lab)",
          "nlm_stretch_L": "NLM denoise + stretch on L"}
METHODS = list(LABELS)
IMAGES = ["astronaut", "chelsea", "coffee", "rocket"]


def metrics_table(df, mean):
    head = [Paragraph("<b>Method</b>", CELL)] + [Paragraph(f"<b>{i}</b>", CELL) for i in IMAGES] \
        + [Paragraph("<b>mean</b>", CELL)]
    rows = [head]
    best = {}
    for i in IMAGES:
        sub = df[(df.image == i) & (df.method.isin(METHODS))]
        best[i] = (sub.loc[sub.psnr_db.idxmax(), "method"], sub.loc[sub.ssim.idxmax(), "method"])
    mb = (mean.loc[mean.psnr_db.idxmax(), "method"], mean.loc[mean.ssim.idxmax(), "method"])

    def cell(p, s, m, bp, bs):
        P = f"<b>{p:.2f}</b>" if bp else f"{p:.2f}"
        S = f"<b>{s:.3f}</b>" if bs else f"{s:.3f}"
        return Paragraph(f"{P} / {S} / {m:.1f}", CELL)

    for m in METHODS:
        row = [Paragraph(LABELS[m], CELL)]
        for i in IMAGES:
            r = df[(df.image == i) & (df.method == m)].iloc[0]
            row.append(cell(r.psnr_db, r.ssim, r.mae, best[i][0] == m, best[i][1] == m))
        r = mean[mean.method == m].iloc[0]
        row.append(cell(r.psnr_db, r.ssim, r.mae, mb[0] == m, mb[1] == m))
        rows.append(row)
    t = Table(rows, colWidths=[3.9 * cm] + [2.55 * cm] * 4 + [2.55 * cm], repeatRows=1)
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#f6f6f6")),
    ]))
    return t


def fig(path, width_cm):
    from PIL import Image as PI
    w, h = PI.open(path).size
    return Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)


def main():
    df = pd.read_csv(ROOT / "results" / "metrics.csv")
    df = df[df.method != "original_reference"].copy()
    df[["psnr_db", "ssim", "mae"]] = df[["psnr_db", "ssim", "mae"]].astype(float)
    mean = pd.read_csv(ROOT / "results" / "metrics_mean.csv")
    lstd = pd.read_csv(ROOT / "results" / "metrics.csv")

    doc = SimpleDocTemplate(str(ROOT / "report.pdf"), pagesize=A4, leftMargin=1.8 * cm,
                            rightMargin=1.8 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm,
                            title="HW1 - Image Enhancement", author="")
    S = []
    S.append(Paragraph("Homework 1: Image Enhancement with Classical Methods", ss["Title"]))
    S.append(Paragraph("Computer Vision, Fall 2026", ParagraphStyle("c", parent=B, alignment=1)))
    S.append(Paragraph(f"Code, images and results: <font color='#1a4fa0'>{REPO_URL}</font>", B))

    S.append(Paragraph("1. Objective and data", H1))
    S.append(Paragraph(
        "The goal is to compare simple, classical ways of enhancing low-contrast, noisy colour "
        "images and to discuss the trade-offs between visible detail, noise and natural "
        "appearance. Four real colour photographs bundled with scikit-image (0.26.0) are used: "
        "<i>astronaut</i> (NASA, public domain), <i>chelsea</i> (S. van der Walt, CC0), "
        "<i>coffee</i> (R. Michetti, CC0) and <i>rocket</i> (SpaceX, public domain; dusk scene "
        "with a dark, smooth sky). Sources and licenses are listed in <font face='Courier'>"
        "data/SOURCES.md</font>.", B))
    S.append(Paragraph(
        "<b>Synthetic degradation.</b> Each original is degraded as "
        "<font face='Courier'>clip(0.4*(I-128)+128 + N(0, 5^2))</font> (contrast reduced to 40% "
        "around mid-gray, Gaussian noise with sigma = 5 grey levels, uint8). The noise seed is "
        "42+i for image i in sorted file-name order. <b>The originals serve only as references "
        "for these synthetic degradations; in real-world scenarios a clean reference is "
        "generally not available</b>, so the metrics below cannot be computed there. Note that "
        "the degradation is global: it does not contain cast shadows or spatially varying "
        "illumination.", B))

    S.append(Paragraph("2. Methods (parameters fixed for all images)", H1))
    S.append(Paragraph(
        "<b>Baseline:</b> the degraded image. <b>Linear contrast stretching:</b> the 1st and "
        "99th percentiles are mapped to 0 and 255 with clipping; two variants are reported: "
        "<i>per RGB channel</i> (each channel independently; used to illustrate colour shifts) "
        "and <i>on luminance</i> (L of CIE-Lab only, chroma a, b untouched). "
        "<b>Histogram equalization:</b> <font face='Courier'>cv2.equalizeHist</font> applied to "
        "the L channel of CIE-Lab (global, not adaptive). <b>Fourth method (motivated "
        "combination):</b> Non-Local Means denoising "
        "(<font face='Courier'>fastNlMeansDenoisingColored</font>, h = hColor = 5, template 7, "
        "search 21) followed by the luminance stretch, because stretching multiplies the noise "
        "by roughly 1/0.4 = 2.5; denoising may also smooth genuine detail. Implementation: "
        "OpenCV 5.0.0.93 and NumPy 2.5.4 only (SSIM from scikit-image); no deep learning.", B))

    S.append(Paragraph("3. Quantitative results", H1))
    S.append(Paragraph(
        "Each cell shows PSNR (dB) / SSIM / MAE (grey levels) against the original; PSNR and SSIM "
        "are computed on the RGB images (SSIM with channel_axis, data_range 255). Bold marks "
        "the best PSNR and the best SSIM in each column; the last column is the mean over the "
        "four images.", B))
    S.append(metrics_table(df, mean))
    S.append(Spacer(1, 4))
    S.append(Paragraph(
        "<b>Table 1.</b> PSNR / SSIM / MAE. Per-image numbers are in results/metrics.csv. With "
        "only four images and a single noise realisation per image, differences of a few tenths "
        "of a dB should not be read as meaningful.", CAP))

    S.append(PageBreak())
    S.append(Paragraph("4. Visual comparison", H1))
    S.append(fig(ROOT / "results/figures/rocket_comparison.png", 15.5))
    S.append(Paragraph("<b>Figure 1.</b> rocket: original, degraded and all methods on the same "
                       "0-255 scale (PSNR / SSIM in the titles).", CAP))
    S.append(fig(ROOT / "results/figures/astronaut_comparison.png", 15.5))
    S.append(Paragraph("<b>Figure 2.</b> astronaut. Comparisons for chelsea and coffee, zoomed "
                       "crops and L histograms are in results/figures/.", CAP))

    S.append(PageBreak())
    S.append(Paragraph("5. Discussion", H1))
    S.append(Paragraph("5.1 Overall trends", H2))
    m = mean.set_index("method")
    S.append(Paragraph(
        f"On average every method except histogram equalization raises PSNR above the baseline "
        f"({m.loc['baseline','psnr_db']:.2f} dB): stretching per RGB channel gives the highest "
        f"mean PSNR ({m.loc['stretch_rgb','psnr_db']:.2f} dB), but its mean SSIM "
        f"({m.loc['stretch_rgb','ssim']:.3f}) is <i>below</i> the baseline "
        f"({m.loc['baseline','ssim']:.3f}), mainly because the noise is amplified. Histogram "
        f"equalization is the only method worse than the baseline on all three mean metrics "
        f"(PSNR {m.loc['heq_L','psnr_db']:.2f} dB, SSIM {m.loc['heq_L','ssim']:.3f}). "
        f"NLM + stretch has the best mean SSIM ({m.loc['nlm_stretch_L','ssim']:.3f}) and MAE "
        f"({m.loc['nlm_stretch_L','mae']:.1f}). Ranking by one metric alone would therefore "
        f"select different methods, which is why the choice below also relies on the images.",
        B))

    S.append(Paragraph("5.2 Case A: rocket (noise amplification, qualitative preference)", H2))
    S.append(Paragraph(
        "The dusk sky is large, smooth and dark. Histogram equalization spreads this narrow "
        "range over the full scale and turns the small noise into strong grain (PSNR 10.06 dB, "
        "SSIM 0.179, both far below the 15.40 dB / 0.585 baseline); the stretch on L shows the "
        "same effect in a milder form. The per-channel stretch restores the blue dusk tone of "
        "the original but also produces coloured speckle. NLM + stretch removes most of the "
        "noise and gives the best numbers on this image (22.34 dB, SSIM 0.789); the launch "
        "tower and the lamps remain visible. For this image I prefer NLM + stretch on L, "
        "accepting its drawbacks: smooth sky regions show slight banding, thin structures are "
        "softened, and the image looks grey rather than blue because the chroma channels were "
        "not modified.", B))

    S.append(Paragraph("5.3 Case B: astronaut (colour and detail trade-offs)", H2))
    S.append(Paragraph(
        "The best result in PSNR (23.37 dB) comes from the per-channel stretch, and visually it "
        "also recovers the orange suit and the flag colours best, with only mild grain in the "
        "background. Stretching only L (20.71 dB) keeps the colours washed out, because the a, "
        "b channels still have the low contrast of the degraded image. Equalization increases "
        "local texture and grain on the suit and face. NLM + stretch has the highest SSIM "
        "(0.764) but gives the face and the background a smooth, waxy look and removes fine "
        "fabric texture. For this image I prefer the per-channel stretch; the colour shift "
        "risk exists in principle (channels are scaled independently, so a colour cast "
        "appears whenever their histograms differ), but here the original colours are "
        "recovered rather than distorted.", B))

    S.append(Paragraph("5.4 When a better number is not a better picture", H2))
    S.append(Paragraph(
        "<b>(i) chelsea:</b> the unprocessed degraded image has a higher PSNR than every "
        "enhancement (19.52 dB vs at most 16.61 dB) and a higher SSIM than all except NLM "
        "(0.664), although the enhanced images show whiskers and fur much more clearly. The original photo is itself "
        "low-contrast (std of L = 32.7); the degradation reduces it to 13.5 and the stretches "
        "bring it to about 50-53, while equalization produces 73.7. The enhanced images thus "
        "exceed the contrast of the reference, which is penalised pixel-wise, and the noise "
        "is amplified. A reference-based metric rewards fidelity to the reference, not visual "
        "quality. <b>(ii) rocket, stretch on L vs per-channel stretch:</b> the L-only version has "
        "much higher PSNR (21.59 vs 16.68 dB) although the per-channel result is closer to the "
        "colour impression of the original dusk scene; the coloured noise is penalised more "
        "than the lost colour. <b>(iii) NLM:</b> highest SSIM on all images but with visible "
        "smoothing.", B))

    S.append(Paragraph("5.5 Limitations", H2))
    S.append(Paragraph(
        "Only four images, one degradation strength and one noise seed per image are used and "
        "none of the parameters (percentiles, NLM strength) were tuned, so the ranking may "
        "change with other settings. The degradation does not include shadows or non-uniform "
        "illumination, so methods designed for these cases (adaptive equalization, homomorphic "
        "filtering) were not evaluated, and the preferences stated above are my own subjective "
        "judgement. PSNR, SSIM and MAE are global measures and say little about local "
        "artifacts such as halos or banding.", B))
    doc.build(S)
    print("report.pdf written")


if __name__ == "__main__":
    main()
