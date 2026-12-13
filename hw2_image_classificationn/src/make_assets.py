"""Builds every table / figure used in the report from the saved results (no training here).

Outputs (results/ and results/figures/):
  results_table.csv / results_table.md   main comparison (all approaches, all classifiers)
  split_counts.csv                       images per breed in train / val / test
  confusion_<approach>.png               confusion matrix with class names (row-normalised)
  top_confusions_<approach>.csv          most frequent (true -> predicted) errors
  examples_<approach>.png                correct and incorrect test predictions
  training_curves.png                    loss / val accuracy of the two neural approaches
"""
import argparse
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT, base_dataset, make_splits


def load(p):
    return json.loads(p.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data"))
    ap.add_argument("--suffix", default="", help="'_smoke' to process smoke-test results")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    res = ROOT / "results"
    figs = res / f"figures{a.suffix}"
    figs.mkdir(parents=True, exist_ok=True)

    d_full, d_head, d_feat = (res / f"{n}{a.suffix}" for n in ("full", "head", "features"))
    classes = load(d_full / "classes.json")
    approaches = {}  # key -> dict(metrics, cm, preds)
    for key, d in (("full", d_full), ("head", d_head)):
        m = load(d / "metrics.json")
        approaches[key] = dict(m=m, cm=np.load(d / "confusion_matrix.npy"),
                               pred=np.loadtxt(d / "test_predictions.csv", delimiter=",",
                                               skiprows=1, dtype=int))
    feat = {}
    for ck in ("logreg", "linear_svm", "random_forest"):
        m = load(d_feat / f"metrics_{ck}.json")
        feat[ck] = dict(m=m, cm=np.load(d_feat / f"confusion_matrix_{ck}.npy"),
                        pred=np.loadtxt(d_feat / f"test_predictions_{ck}.csv", delimiter=",",
                                        skiprows=1, dtype=int))
    best_ck = max(feat, key=lambda k: feat[k]["m"]["val_accuracy"])  # chosen on VAL, not test
    for ck, v in feat.items():
        approaches[f"features_{ck}"] = v

    # ------------------------------------------------------------- results table
    rows = []
    for key, v in approaches.items():
        m = v["m"]
        is_feat = key.startswith("features_")
        time_s = m["total_time_s"] if is_feat else m["train_time_s"]
        rows.append({
            "approach": m["approach"] + (" [primary]" if key == f"features_{best_ck}" else ""),
            "trainable_params": "0 (CNN frozen; sklearn classifier on 576-d features)"
            if is_feat else f"{m['trainable_params']:,} of {m['total_params']:,}",
            "train_acc": round(m["train_accuracy"], 4), "val_acc": round(m["val_accuracy"], 4),
            "test_acc": round(m["test_accuracy"], 4), "test_macro_f1": round(m["test_macro_f1"], 4),
            "time_s": round(time_s, 1),
            "time_definition": ("feature extraction (train+val+test) + fit of selected classifier"
                                if is_feat else "whole training loop incl. per-epoch validation"),
        })
    with open(res / f"results_table{a.suffix}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(res / f"results_table{a.suffix}.md", "w") as fh:
        hdr = list(rows[0].keys())
        fh.write("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n")
        for r in rows:
            fh.write("| " + " | ".join(str(r[h]) for h in hdr) + " |\n")

    # --------------------------------------------------------------- split counts
    split = make_splits(a.root, a.smoke)
    c = split["counts_per_class"]
    with open(res / f"split_counts{a.suffix}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["breed", "train", "val", "test", "total"])
        for i, n in enumerate(c["class"]):
            w.writerow([n, c["train"][i], c["val"][i], c["test"][i],
                        c["train"][i] + c["val"][i] + c["test"][i]])
        w.writerow(["TOTAL", sum(c["train"]), sum(c["val"]), sum(c["test"]),
                    sum(c["train"]) + sum(c["val"]) + sum(c["test"])])

    # ------------------------------------------- confusion matrices & top errors
    test_ds = base_dataset(a.root, "test", None, a.smoke)
    rng = np.random.default_rng(0)
    for key, v in approaches.items():
        cm = v["cm"].astype(float)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(11, 10))
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=90, fontsize=6)
        ax.set_yticklabels(classes, fontsize=6)
        ax.set_xlabel("predicted breed")
        ax.set_ylabel("true breed")
        ax.set_title(f"{v['m']['approach']} - test confusion matrix (row-normalised)")
        fig.colorbar(im, fraction=0.035)
        fig.tight_layout()
        fig.savefig(figs / f"confusion_{key}.png", dpi=150)
        plt.close(fig)

        off = cm.copy()
        np.fill_diagonal(off, 0)
        order = np.dstack(np.unravel_index(np.argsort(-off, axis=None), off.shape))[0][:10]
        with open(res / f"top_confusions_{key}{a.suffix}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["true", "predicted", "count", "n_true_class"])
            for t, p in order:
                w.writerow([classes[t], classes[p], int(off[t, p]), int(cm[t].sum())])

        # examples: 3 random correct + errors taken from the 3 most frequent confusions
        pred = v["pred"]
        correct = np.where(pred[:, 1] == pred[:, 2])[0]
        pick_ok = rng.choice(correct, size=min(3, len(correct)), replace=False)
        pick_bad = []
        for t, p in order[:3]:
            hit = np.where((pred[:, 1] == t) & (pred[:, 2] == p))[0]
            if len(hit):
                pick_bad.append(hit[0])
        items = [(i, True) for i in pick_ok] + [(i, False) for i in pick_bad]
        fig, axes = plt.subplots(1, len(items), figsize=(2.6 * len(items), 3.1))
        for ax, (i, ok) in zip(np.atleast_1d(axes), items):
            ax.imshow(test_ds[int(pred[i, 0])][0])
            ax.set_title(f"{'OK' if ok else 'ERR'}\ntrue: {classes[pred[i, 1]]}\n"
                         f"pred: {classes[pred[i, 2]]}", fontsize=7,
                         color="green" if ok else "red")
            ax.axis("off")
        fig.suptitle(v["m"]["approach"], fontsize=9)
        fig.tight_layout()
        fig.savefig(figs / f"examples_{key}.png", dpi=130)
        plt.close(fig)

    # --------------------------------------------------------- training curves
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for key, label in (("full", "full fine-tuning"), ("head", "head only")):
        h = load((d_full if key == "full" else d_head) / "history.json")
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["train_loss"] for r in h], label=f"{label} (train)")
        axes[0].plot(ep, [r["val_loss"] for r in h], "--", label=f"{label} (val)")
        axes[1].plot(ep, [r["val_acc"] for r in h], label=label)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy")
    axes[0].legend(fontsize=6)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("validation accuracy")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figs / "training_curves.png", dpi=130)
    plt.close(fig)
    print("assets written; primary feature classifier (by val):", best_ck)


if __name__ == "__main__":
    main()
