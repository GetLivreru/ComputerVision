"""Approach 3: frozen MobileNetV3-Small features + traditional scikit-learn classifiers.

Features = output of model.features followed by the network's global average pooling
(model.avgpool) and flattening -> 576-d vector, i.e. the input of the classifier. No
augmentation is used (eval transform only).

StandardScaler is fitted on the TRAINING features only (inside a Pipeline). For each
classifier family a small grid is evaluated on the VALIDATION set; the best configuration
(by val accuracy) is kept, and only that one is evaluated on the test set (once).
Final models are trained on the train split only, as in the neural approaches.
"""
import argparse
import json
import time

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from common import (ROOT, SEED, build_model, get_device, get_subsets, make_loader,
                    metrics_from_preds, set_seed, versions)

GRIDS = {
    "logreg": ("LogisticRegression (multinomial, L2)", lambda C: LogisticRegression(
        C=C, max_iter=3000, random_state=SEED), [0.01, 0.1, 1.0, 10.0]),
    "linear_svm": ("LinearSVC", lambda C: LinearSVC(
        C=C, max_iter=10000, random_state=SEED), [0.0005, 0.005, 0.05, 0.5]),
    "random_forest": ("RandomForest (300 trees)", lambda n: RandomForestClassifier(
        n_estimators=n, n_jobs=-1, random_state=SEED), [300]),
}


@torch.no_grad()
def extract(model, loader, device):
    model.eval()
    feats, ys = [], []
    for x, y in loader:
        f = model.avgpool(model.features(x.to(device))).flatten(1)  # (B, 576)
        feats.append(f.cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(feats), np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--no-deterministic", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out = ROOT / (a.out or "results/features" + ("_smoke" if a.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)

    det = set_seed(SEED, not a.no_deterministic)
    device = get_device()
    data = get_subsets(a.root, a.smoke)
    model = build_model(a.smoke).to(device)
    for p in model.parameters():
        p.requires_grad = False  # frozen pre-trained network (only features+avgpool are used)

    # ---- feature extraction (timed together for all three splits)
    t0 = time.perf_counter()
    F = {}
    for k in ("train_eval", "val", "test"):
        F[k] = extract(model, make_loader(data[k], a.batch_size, False, a.num_workers), device)
    extract_time = time.perf_counter() - t0
    Xtr, ytr = F["train_eval"]
    Xva, yva = F["val"]
    Xte, yte = F["test"]
    print("feature shapes", Xtr.shape, Xva.shape, Xte.shape, f"extract {extract_time:.1f}s")
    np.savez_compressed(out / "features.npz", Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, yte=yte)

    summary = {}
    for key, (name, ctor, grid) in GRIDS.items():
        trials, best = [], None
        t_tune0 = time.perf_counter()
        for h in grid:
            clf = make_pipeline(StandardScaler(), ctor(h))  # scaler fitted on train only
            t0 = time.perf_counter()
            clf.fit(Xtr, ytr)
            fit_t = time.perf_counter() - t0
            va = float((clf.predict(Xva) == yva).mean())
            trials.append(dict(param=h, val_acc=va, fit_time_s=fit_t))
            print(key, trials[-1])
            if best is None or va > best["val_acc"]:
                best = dict(param=h, val_acc=va, fit_time_s=fit_t, model=clf)
        tune_time = time.perf_counter() - t_tune0
        clf = best["model"]
        # ---- test evaluated ONCE for the selected configuration
        pt = clf.predict(Xte)
        mt = metrics_from_preds(yte, pt)
        train_acc = float((clf.predict(Xtr) == ytr).mean())
        res = {"approach": f"Features + {name}", "classifier_key": key,
               "smoke_test_only": a.smoke,
               "selected_param": best["param"], "grid": trials,
               "test_accuracy": mt["accuracy"], "test_macro_f1": mt["macro_f1"],
               "train_accuracy": train_acc, "val_accuracy": best["val_acc"],
               "trainable_params": 0, "cnn_trainable_params": 0,
               "feature_dim": int(Xtr.shape[1]),
               "feature_extraction_time_s": extract_time,
               "classifier_fit_time_s": best["fit_time_s"],
               "total_time_s": extract_time + best["fit_time_s"],
               "grid_search_time_s": tune_time,
               "preprocessing": "StandardScaler fitted on train features only; no PCA",
               "selection_rule": "best val accuracy over the grid",
               "seed": SEED, "determinism": det, "versions": versions()}
        (out / f"metrics_{key}.json").write_text(json.dumps(res, indent=2))
        np.save(out / f"confusion_matrix_{key}.npy", mt["confusion_matrix"])
        np.savetxt(out / f"test_predictions_{key}.csv", np.stack([np.arange(len(yte)), yte, pt], 1),
                   fmt="%d", delimiter=",", header="test_index,true,pred", comments="")
        summary[key] = {k: res[k] for k in ("selected_param", "val_accuracy", "test_accuracy",
                                            "test_macro_f1", "train_accuracy", "total_time_s")}
        print(key, summary[key])
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "classes.json").write_text(json.dumps(data["classes"]))


if __name__ == "__main__":
    main()
