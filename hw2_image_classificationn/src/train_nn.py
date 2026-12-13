"""Approaches 1 and 2.

  --mode full : replace the last Linear, train the WHOLE network (features + classifier)
  --mode head : replace the last Linear, freeze the convolutional feature extractor
                (model.features, BatchNorm statistics frozen as well) and train ONLY the two
                Linear layers of the classifier: classifier[0] (576->1024) and
                classifier[3] (1024->37). Hardswish/Dropout have no parameters.

Model selection: the epoch with the best VALIDATION accuracy (ties -> lower val loss) is
kept. The test set is evaluated exactly once, after training, with that checkpoint.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn

from common import (ROOT, SEED, build_model, count_params, get_device, get_subsets, make_loader,
                    metrics_from_preds, predict, set_seed, versions)

DEFAULTS = {  # documented hyper-parameters (chosen a priori, not tuned on test)
    "full": dict(lr=3e-4, epochs=10),
    "head": dict(lr=1e-3, epochs=10),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "head"], required=True)
    ap.add_argument("--root", default=str(ROOT / "data"))
    ap.add_argument("--out", default=None, help="default: results/<mode>")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--no-deterministic", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="offline code test; results invalid")
    a = ap.parse_args()
    epochs = a.epochs or DEFAULTS[a.mode]["epochs"]
    lr = a.lr or DEFAULTS[a.mode]["lr"]
    out = ROOT / (a.out or f"results/{a.mode}" + ("_smoke" if a.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)

    det = set_seed(SEED, not a.no_deterministic)
    device = get_device()
    data = get_subsets(a.root, a.smoke)
    classes = data["classes"]
    train_loader = make_loader(data["train"], a.batch_size, True, a.num_workers)
    eval_loaders = {k: make_loader(data[k], 128, False, a.num_workers)
                    for k in ("train_eval", "val", "test")}

    model = build_model(a.smoke).to(device)
    if a.mode == "head":
        for p in model.features.parameters():
            p.requires_grad = False
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    n_train, n_total = count_params(model)
    print(f"mode={a.mode} trainable={n_train:,}/{n_total:,}")
    print("trainable tensors:", trainable_names if a.mode == "head" else "all")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()

    history, best, best_state = [], None, None
    t_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        if a.mode == "head":
            model.features.eval()  # keep BatchNorm running statistics frozen
        run_loss = run_correct = seen = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(y)
            run_correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        sched.step()
        val_loss, yv, pv = predict(model, eval_loaders["val"], device)
        val_acc = float((yv == pv).mean())
        rec = dict(epoch=ep, train_loss=run_loss / seen, train_acc_aug=run_correct / seen,
                   val_loss=val_loss, val_acc=val_acc, epoch_time_s=time.perf_counter() - t0)
        history.append(rec)
        print(rec)
        # model-selection rule: best val accuracy, ties broken by lower val loss
        if best is None or (val_acc, -val_loss) > (best["val_acc"], -best["val_loss"]):
            best = rec
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_time = time.perf_counter() - t_start

    torch.save(best_state, out / "best.pt")
    model.load_state_dict(best_state)

    # ---- final evaluation (test used ONCE, with the selected checkpoint)
    _, ytr, ptr = predict(model, eval_loaders["train_eval"], device)
    _, yv, pv = predict(model, eval_loaders["val"], device)
    _, yt, pt = predict(model, eval_loaders["test"], device)
    mt = metrics_from_preds(yt, pt)
    result = {
        "approach": {"full": "Full fine-tuning", "head": "Classifier-head training"}[a.mode],
        "smoke_test_only": a.smoke,
        "test_accuracy": mt["accuracy"], "test_macro_f1": mt["macro_f1"],
        "train_accuracy": float((ytr == ptr).mean()), "val_accuracy": float((yv == pv).mean()),
        "trainable_params": n_train, "total_params": n_total,
        "trainable_tensors": "all" if a.mode == "full" else trainable_names,
        "train_time_s": train_time, "best_epoch": best["epoch"],
        "hyperparameters": dict(loss="CrossEntropyLoss", optimizer="AdamW", lr=lr,
                                weight_decay=a.weight_decay, batch_size=a.batch_size,
                                epochs=epochs, scheduler="CosineAnnealingLR(T_max=epochs)",
                                selection_rule="best val accuracy (tie: lower val loss)"),
        "seed": SEED, "determinism": det, "versions": versions(),
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    np.save(out / "confusion_matrix.npy", mt["confusion_matrix"])
    np.savetxt(out / "test_predictions.csv", np.stack([np.arange(len(yt)), yt, pt], 1),
               fmt="%d", delimiter=",", header="test_index,true,pred", comments="")
    (out / "history.json").write_text(json.dumps(history, indent=2))
    (out / "classes.json").write_text(json.dumps(classes))
    print(json.dumps({k: result[k] for k in ("test_accuracy", "test_macro_f1", "train_accuracy",
                                              "val_accuracy", "train_time_s", "best_epoch")}))


if __name__ == "__main__":
    main()
