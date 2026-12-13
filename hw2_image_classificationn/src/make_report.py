"""Builds report.pdf for HW2. Every number is read from the saved results (nothing typed by
hand), so run it AFTER run_all.sh. Interpretive sentences are generated from those numbers
with simple rules - read the Discussion and edit src/make_report.py if you want to add
your own interpretation once you have seen the real results.

    python src/make_report.py            # -> report.pdf
"""
import argparse
import csv
import json
import math

import numpy as np
from PIL import Image as PI
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from common import ROOT

REPO_URL = "https://github.com/GetLivreru/ComputerVision"
CAT_BREEDS = {"Abyssinian", "Bengal", "Birman", "Bombay", "British Shorthair", "Egyptian Mau",
              "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese", "Sphynx"}

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=12.5, spaceAfter=3, spaceBefore=6)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=10, spaceAfter=2, spaceBefore=4)
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=8.8, leading=11.2, spaceAfter=3)
CELL = ParagraphStyle("CELL", parent=B, fontSize=7, leading=8.4, spaceAfter=0)
CAP = ParagraphStyle("CAP", parent=B, fontSize=7.8, leading=9.4, textColor=colors.HexColor("#333"))


def load(p):
    return json.loads(p.read_text())


def fig(path, width_cm):
    w, h = PI.open(path).size
    return Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)


def tbl(data, widths, header=True, fs=7):
    rows = [[Paragraph(str(c), CELL) for c in r] for r in data]
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.35, colors.grey), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")))
    t.setStyle(TableStyle(st))
    return t


def species_acc(cm_, classes):
    cat = np.array([c in CAT_BREEDS for c in classes])
    tot = cm_.sum(1)
    ok = np.diag(cm_)
    return ok[cat].sum() / tot[cat].sum(), ok[~cat].sum() / tot[~cat].sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="")
    ap.add_argument("--out", default="report.pdf")
    a = ap.parse_args()
    res = ROOT / "results"
    sfx = a.suffix
    figs = res / f"figures{sfx}"
    classes = load(res / f"full{sfx}" / "classes.json")

    A = {}
    for key in ("full", "head"):
        d = res / f"{key}{sfx}"
        A[key] = dict(m=load(d / "metrics.json"), cm=np.load(d / "confusion_matrix.npy"))
    feats = {}
    for ck in ("logreg", "linear_svm", "random_forest"):
        d = res / f"features{sfx}"
        feats[ck] = dict(m=load(d / f"metrics_{ck}.json"),
                         cm=np.load(d / f"confusion_matrix_{ck}.npy"))
        A[f"features_{ck}"] = feats[ck]
    best_ck = max(feats, key=lambda k: feats[k]["m"]["val_accuracy"])
    pf = f"features_{best_ck}"
    split = load(ROOT / "splits" / ("smoke_split.json" if sfx else "split_seed42.json"))
    cnt = split["counts_per_class"]
    n_tr, n_va, n_te = sum(cnt["train"]), sum(cnt["val"]), sum(cnt["test"])
    smoke = any(v["m"].get("smoke_test_only") for v in A.values())
    V = A["full"]["m"]["versions"]

    doc = SimpleDocTemplate(str(ROOT / a.out), pagesize=A4, leftMargin=1.7 * cm,
                            rightMargin=1.7 * cm, topMargin=1.4 * cm, bottomMargin=1.4 * cm,
                            title="HW2 - Image Classification")
    S = [Paragraph("Homework 2: Transfer Learning for Pet Breed Classification", ss["Title"]),
         Paragraph("Computer Vision, Fall 2026 &nbsp;|&nbsp; Code, splits and results: "
                   f"<font color='#1a4fa0'>{REPO_URL}</font>", B)]
    if smoke:
        S.append(Paragraph("<font color='red'><b>SMOKE-TEST DATA: numbers below are NOT real "
                           "results (synthetic data, random weights).</b></font>", B))

    # ------------------------------------------------------------------ 1 dataset
    S.append(Paragraph("1. Dataset and split protocol", H1))
    allc = [cnt["train"][i] + cnt["val"][i] + cnt["test"][i] for i in range(len(classes))]
    S.append(Paragraph(
        "<b>Oxford-IIIT Pet</b> (Parkhi, Vedaldi, Zisserman, Jawahar, <i>Cats and Dogs</i>, CVPR "
        "2012; https://www.robots.ox.ac.uk/~vgg/data/pets/): 37 breeds (12 cat, 25 dog), "
        f"{sum(allc)} images in total, {min(allc)}-{max(allc)} per breed. License: Creative "
        "Commons Attribution-ShareAlike 4.0 International; copyright of the individual images "
        "remains with their owners. The images are not redistributed in the repository; "
        "<font face='Courier'>torchvision.datasets.OxfordIIITPet(download=True)</font> fetches "
        f"them. The official <b>test</b> partition ({n_te} images) is kept apart from training "
        "and model selection. The official <b>trainval</b> partition "
        f"({split['n_trainval']} images) is split 80/20, stratified by breed (seed "
        f"{split['seed']}), into <b>train</b> ({n_tr}) and <b>val</b> ({n_va}); the indices are "
        "stored in <font face='Courier'>splits/split_seed42.json</font>. Images per breed in each "
        "split (train/val/test):", B))
    half = (len(classes) + 1) // 2
    rows = [["Breed", "tr", "val", "test"] * 2]
    for i in range(half):
        r = []
        for j in (i, i + half):
            if j < len(classes):
                r += [classes[j], cnt["train"][j], cnt["val"][j], cnt["test"][j]]
            else:
                r += ["", "", "", ""]
        rows.append(r)
    S.append(tbl(rows, [3.6 * cm, 1.0 * cm, 1.0 * cm, 1.0 * cm] * 2, fs=6))
    imb = (f"per-breed test counts range from {min(cnt['test'])} to {max(cnt['test'])}, "
           f"train counts from {min(cnt['train'])} to {max(cnt['train'])}")
    S.append(Paragraph(f"<b>Table 1.</b> Class counts. Class balance: {imb}; no class "
                       "balancing (weights/resampling) was applied, so accuracy and macro-F1 "
                       "are reported together.", CAP))

    # -------------------------------------------------------------- 2 setup
    S.append(Paragraph("2. Model, preprocessing and training setup", H1))
    S.append(Paragraph(
        "<b>Network:</b> <font face='Courier'>torchvision.models.mobilenet_v3_small</font> with "
        "<font face='Courier'>MobileNet_V3_Small_Weights.DEFAULT</font> (= IMAGENET1K_V1; "
        "ImageNet-1K top-1 67.668%, 2,542,856 parameters with the 1000-class head, per the "
        "torchvision documentation). The final Linear (1024 outputs -> 1000) is replaced by "
        "Linear(1024 -> 37). The classifier is Linear(576->1024), Hardswish, Dropout(0.2), "
        f"Linear(1024->37); the network has {A['full']['m']['total_params']:,} parameters in "
        "total. <b>Preprocessing:</b> the transform shipped with the weights (resize 256, "
        "bilinear, center-crop 224, ImageNet mean/std) for validation, test and feature "
        "extraction. <b>Augmentation (training set only, approaches 1-2):</b> RandomResizedCrop"
        "(224, scale 0.6-1), horizontal flip, ColorJitter(0.2, 0.2, 0.2), then the same "
        "normalisation. <b>Versions:</b> "
        f"Python {V['python']}, PyTorch {V['torch']}, TorchVision {V['torchvision']}, "
        f"scikit-learn {V['scikit_learn']}, NumPy {V['numpy']}; device: {V['device_name']}. "
        f"<b>Reproducibility:</b> seed {A['full']['m']['seed']} for Python/NumPy/PyTorch; "
        "deterministic algorithms enabled (warn-only), cuDNN deterministic, benchmark off; "
        "remaining variation: hardware/library versions, ops without deterministic kernels, "
        "wall-clock times.", B))

    hf, hh = A["full"]["m"]["hyperparameters"], A["head"]["m"]["hyperparameters"]
    fm = feats[best_ck]["m"]
    S.append(Paragraph("3. The three strategies", H1))
    srows = [["", "1. Full fine-tuning", "2. Classifier-head training",
              "3. Frozen features + sklearn"],
             ["Trainable parameters",
              "all: " + f"{A['full']['m']['trainable_params']:,}",
              f"{A['head']['m']['trainable_params']:,}: classifier[0] Linear(576->1024) and "
              "classifier[3] Linear(1024->37); model.features frozen (BN in eval mode)",
              "0 in the CNN (frozen); scikit-learn model on the 576-d vector after "
              "features+avgpool"],
             ["Loss / optimizer", f"{hf['loss']} / {hf['optimizer']}",
              f"{hh['loss']} / {hh['optimizer']}",
              "LogReg: cross-entropy (L2); LinearSVC: squared hinge (one-vs-rest); "
              "RandomForest: Gini"],
             ["Learning rate / weight decay", f"{hf['lr']} / {hf['weight_decay']}",
              f"{hh['lr']} / {hh['weight_decay']}", "n/a (regularisation C by validation)"],
             ["Batch size / epochs", f"{hf['batch_size']} / {hf['epochs']}",
              f"{hh['batch_size']} / {hh['epochs']}", "full-batch fit"],
             ["Scheduler", hf["scheduler"], hh["scheduler"], "none"],
             ["Model selection", hf["selection_rule"] + "; selected epoch "
              f"{A['full']['m']['best_epoch']}", hh["selection_rule"] + "; selected epoch "
              f"{A['head']['m']['best_epoch']}",
              "StandardScaler fitted on train features only, no PCA; grid: LogReg C in "
              f"{[g['param'] for g in feats['logreg']['m']['grid']]}, LinearSVC C in "
              f"{[g['param'] for g in feats['linear_svm']['m']['grid']]}, RandomForest "
              "300 trees; best val accuracy kept. Selected: "
              f"LogReg C={feats['logreg']['m']['selected_param']}, LinearSVC "
              f"C={feats['linear_svm']['m']['selected_param']}"]]
    S.append(tbl(srows, [2.8 * cm, 4.2 * cm, 4.9 * cm, 5.7 * cm]))
    S.append(Paragraph("<b>Table 2.</b> Experimental setup. The test set is evaluated once per "
                       "approach with the selected model.", CAP))

    # ---------------------------------------------------------------- 4 results
    S.append(Paragraph("4. Results", H1))
    names = {"full": "1. Full fine-tuning", "head": "2. Classifier-head training",
             "features_logreg": "3a. Features + LogReg", "features_linear_svm":
             "3b. Features + LinearSVC", "features_random_forest": "3c. Features + RandomForest"}
    rrows = [["Approach", "Trainable params", "Train acc", "Val acc", "Test acc", "Test macro-F1",
              "Time (s)"]]
    for key, v in A.items():
        m = v["m"]
        feat_like = key.startswith("features")
        tp = "0 (CNN frozen)" if feat_like else f"{m['trainable_params']:,}"
        t = m["total_time_s"] if feat_like else m["train_time_s"]
        star = " *" if key == pf else ""
        rrows.append([names[key] + star, tp, f"{m['train_accuracy']:.4f}",
                      f"{m['val_accuracy']:.4f}", f"<b>{m['test_accuracy']:.4f}</b>",
                      f"{m['test_macro_f1']:.4f}", f"{t:.0f}"])
    S.append(tbl(rrows, [4.6 * cm, 3.0 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 2.4 * cm, 1.8 * cm]))
    S.append(Paragraph(
        "<b>Table 3.</b> Results (train accuracy is measured without augmentation). * = "
        "classifier of approach 3 chosen by validation accuracy. Time: whole training loop "
        "including per-epoch validation for approaches 1-2; feature extraction for train+val+"
        f"test ({feats[best_ck]['m']['feature_extraction_time_s']:.0f} s) plus the fit of the "
        f"selected classifier for approach 3 (grid-search time: logreg "
        f"{feats['logreg']['m']['grid_search_time_s']:.0f} s, linear SVM "
        f"{feats['linear_svm']['m']['grid_search_time_s']:.0f} s, random forest "
        f"{feats['random_forest']['m']['grid_search_time_s']:.0f} s). Times were measured on "
        f"{V['device_name']} and are only comparable within this table.", CAP))
    S.append(fig(figs / "training_curves.png", 12.5))
    S.append(Paragraph("<b>Figure 1.</b> Training/validation loss and validation accuracy of "
                       "the two neural approaches.", CAP))
    for key in ("full", "head", pf):
        S.append(fig(figs / f"examples_{key}.png", 16.5))
    S.append(Paragraph("<b>Figure 2.</b> Representative test predictions (3 random correct, "
                       "then errors taken from the most frequent confusions) for approaches 1, "
                       "2 and the primary approach-3 classifier.", CAP))
    for key in ("full", "head", pf):
        S.append(KeepTogether([fig(figs / f"confusion_{key}.png", 13.2),
                               Paragraph(f"<b>Figure 3.</b> Confusion matrix on the test set - "
                                         f"{names[key]} (row-normalised; counts in "
                                         "results/*/confusion_matrix*.npy).", CAP)]))

    # ---------------------------------------------------------------- 5 discussion
    S.append(Paragraph("5. Discussion", H1))
    order = sorted(A, key=lambda k: -A[k]["m"]["test_accuracy"])
    best = order[0]
    p = A[best]["m"]["test_accuracy"]
    half_w = 1.96 * math.sqrt(p * (1 - p) / n_te) * 100
    S.append(Paragraph(
        "<b>Performance.</b> Ranked by test accuracy: " + "; ".join(
            f"{names[k]} {A[k]['m']['test_accuracy']:.3f}" for k in order) + ". With "
        f"{n_te} test images, the 95% binomial half-width of a single accuracy near "
        f"{p:.2f} is about {half_w:.1f} percentage points, and each result comes from a single "
        "seed and a single split, so differences of about this size or smaller should not be "
        "interpreted as real. Macro-F1 gives "
        + ("the same ranking as accuracy." if sorted(A, key=lambda k: -A[k]['m']['test_macro_f1'])
           == order else "a slightly different ranking from accuracy (see Table 3)."), B))
    # ---- comparing the strategies (numbers computed from the results)
    d_hf = A["head"]["m"]["test_accuracy"] - A["full"]["m"]["test_accuracy"]
    d_lf = A[pf]["m"]["test_accuracy"] - A["full"]["m"]["test_accuracy"]
    d_hl = A["head"]["m"]["test_accuracy"] - A[pf]["m"]["test_accuracy"]
    hw = lambda x: 1.96 * math.sqrt(x * (1 - x) / n_te) * 100
    cmp_txt = (
        f"<b>Comparing the strategies.</b> Classifier-head training is {d_hf * 100:+.1f} points "
        f"relative to full fine-tuning on the test set (95% half-width of a single accuracy "
        f"about {hw(A['head']['m']['test_accuracy']):.1f} points), and the best frozen-feature "
        f"classifier ({names[pf]}) is {d_lf * 100:+.1f} points relative to full fine-tuning and "
        f"{-d_hl * 100:+.1f} points relative to head training. On the validation set the "
        f"two neural approaches are nearly equal ({A['full']['m']['val_accuracy']:.3f} vs "
        f"{A['head']['m']['val_accuracy']:.3f}); validation has only {n_va} images (half-width "
        f"about {hw(A['head']['m']['val_accuracy']) * math.sqrt(n_te / n_va):.1f} points), so "
        "this does not contradict the test difference. ")
    if d_hf > 0:
        cmp_txt += (
            "Full fine-tuning did not beat the cheaper strategies here and has the largest "
            "train-test gap. A plausible explanation, which I did not test, is that updating all "
            f"weights on only {n_tr} training images moves the pre-trained features towards the "
            "training set (more overfitting), while the frozen extractor keeps features that "
            "already transfer well; a smaller learning rate for the convolutional layers, "
            "stronger augmentation or fewer epochs could change this, but the hyper-parameters "
            "were deliberately not tuned on the test set. ")
    cmp_txt += ("Logistic regression on frozen features gets close to the neural approaches at a "
                "fraction of the time, which makes it a strong baseline for this dataset size.")
    S.append(Paragraph(cmp_txt, B))
    cost = []
    for k in ("full", "head", pf):
        m = A[k]["m"]
        tcost = m.get("total_time_s", m.get("train_time_s"))
        cost.append(f"{names[k]}: {0 if k.startswith('features') else m['trainable_params']:,} "
                    f"trainable CNN parameters, {tcost:.0f} s")
    S.append(Paragraph("<b>Computational cost.</b> " + "; ".join(cost) + ". Approach 3 needs one "
                       "forward pass per image and no back-propagation, approach 2 back-"
                       "propagates only through the two Linear layers, approach 1 through the "
                       "whole network. ", B))
    et = {k: np.mean([r["epoch_time_s"] for r in load(res / f"{k}{sfx}" / "history.json")])
          for k in ("full", "head")}
    S.append(Paragraph(
        f"Nevertheless the measured time per epoch is almost the same for approach 1 "
        f"({et['full']:.1f} s) and approach 2 ({et['head']:.1f} s). Most likely the epoch time "
        "is dominated by image decoding and augmentation on the CPU rather than by the "
        "network (I did not profile it), so the wall-clock time is a poor indicator of the "
        "savings of freezing; the number of trainable parameters and the backward-pass cost "
        "are better indicators, and approach 3 is clearly cheaper because it has no "
        "augmentation, no epochs and no backward pass.", B))
    gaps = []
    for k in ("full", "head", pf):
        m = A[k]["m"]
        g = m["train_accuracy"] - m["test_accuracy"]
        kind = ("large (overfitting-like)" if g >= 0.10 else "small" if g < 0.03
                else "moderate")
        gaps.append(f"{names[k]}: train {m['train_accuracy']:.3f} vs test "
                    f"{m['test_accuracy']:.3f} (gap {g * 100:.1f} points, {kind})")
    S.append(Paragraph(
        "<b>Train-test gap and overfitting.</b> " + "; ".join(gaps) + ". The training set has "
        f"only {n_tr} images (about {n_tr // 37} per breed) while the network has "
        f"{A['full']['m']['total_params']:,} parameters; all models fit the training set "
        "almost perfectly (RandomForest exactly: "
        f"{A['features_random_forest']['m']['train_accuracy']:.3f}), so the gap mainly reflects "
        "the small dataset size and the capacity of the models, and only the test column "
        "indicates generalisation. Train accuracy is measured without augmentation, which "
        "makes the gap larger than the augmented training accuracy shown in the curves.", B))
    ct = A[best]["cm"]
    pairs = []
    off = ct.copy()
    np.fill_diagonal(off, 0)
    top = np.dstack(np.unravel_index(np.argsort(-off, axis=None), off.shape))[0][:10]
    same_sp = sum((classes[t] in CAT_BREEDS) == (classes[q] in CAT_BREEDS) for t, q in top)
    for t, q in top[:4]:
        pairs.append(f"{classes[t]} -> {classes[q]} ({int(off[t, q])} of {int(ct[t].sum())})")
    sp = {k: species_acc(A[k]["cm"], classes) for k in ("full", "head", pf)}
    S.append(Paragraph(
        f"<b>Most confused classes</b> (best approach, {names[best]}): " + "; ".join(pairs)
        + f". Of its 10 most frequent confusions, {same_sp} are between breeds of the same "
        "species (cat/cat or dog/dog); the full list for every approach is in "
        "results/top_confusions_*.csv. Accuracy by species (cats / dogs): "
        + "; ".join(f"{names[k]} {sp[k][0]:.3f} / {sp[k][1]:.3f}" for k in sp) + ".", B))
    S.append(Paragraph(
        "<b>Domain similarity.</b> ImageNet-1K contains well over a hundred dog-breed classes "
        "but only a handful of domestic-cat classes, so the pre-training domain is close to the "
        "target domain, particularly for dogs; this is one plausible reason why even frozen "
        "features give a strong classifier. The per-species accuracies above show whether the "
        "data support a cat/dog difference for these models; this report does not test the "
        "explanation any further (e.g. with a per-class analysis against ImageNet classes).", B))
    S.append(Paragraph(
        "<b>Limitations.</b> One seed and one train/val split per approach (no confidence "
        "intervals over runs); hyper-parameters of the neural approaches were fixed a priori "
        "and not searched, only the sklearn classifiers were tuned (small grids, on val); "
        "model size and 10 epochs were chosen for cost, so an optimised schedule could change "
        "the ranking of the neural approaches; centre-crop at 224 px can remove parts of the "
        "animal; the dataset images come from a limited set of sources; timings depend on the "
        "hardware and data loading and are only indicative.", B))
    doc.build(S)
    print("written", ROOT / a.out)


if __name__ == "__main__":
    main()
