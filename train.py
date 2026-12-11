"""Train the digit classifier.

Tries several learning rates; for each one keeps the epoch with the lowest
validation loss (the checkpoint), then picks the learning rate whose best
validation loss is lowest. The held-out test set is only used once, at the end.

Usage:  python train.py
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import DigitNet, SEED, make_splits, normalise

LEARNING_RATES = [1e-3, 3e-3, 1e-2, 3e-2]


def to_tensors(data, idx):
    x = torch.from_numpy(normalise(data.data[idx]))
    y = torch.from_numpy(data.target[idx]).long()
    return x, y


@torch.no_grad()
def evaluate(model, x, y, loss_fn):
    model.eval()
    logits = model(x)
    return loss_fn(logits, y).item(), logits


def fit(lr, train_xy, val_xy, epochs, patience, seed=SEED, batch_size=64):
    """Train one model; return the best-validation-loss checkpoint."""
    torch.manual_seed(seed)
    model = DigitNet()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(*train_xy), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    best = {"val_loss": float("inf"), "state": None, "epoch": 0}
    history, stale = [], 0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        val_loss, _ = evaluate(model, *val_xy, loss_fn)
        history.append({"epoch": epoch, "train_loss": total / len(train_xy[0]), "val_loss": val_loss})
        if val_loss < best["val_loss"]:
            best = {"val_loss": val_loss, "state": copy.deepcopy(model.state_dict()), "epoch": epoch}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    best["history"] = history
    return best


def train(out_dir="artifacts", epochs=200, patience=25, lrs=None):
    lrs = lrs or LEARNING_RATES
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    data, tr, va, te = make_splits()
    train_xy, val_xy, test_xy = to_tensors(data, tr), to_tensors(data, va), to_tensors(data, te)
    print(f"Split sizes  train={len(tr)}  val={len(va)}  test={len(te)}")

    results = {}
    for lr in lrs:
        r = fit(lr, train_xy, val_xy, epochs, patience)
        results[lr] = r
        print(f"lr={lr:<7} best val loss={r['val_loss']:.4f} at epoch {r['epoch']}")

    best_lr = min(results, key=lambda k: results[k]["val_loss"])
    best = results[best_lr]
    print(f"Selected lr={best_lr} (epoch {best['epoch']})")

    model = DigitNet()
    model.load_state_dict(best["state"])
    loss_fn = nn.CrossEntropyLoss()
    test_loss, logits = evaluate(model, *test_xy, loss_fn)
    pred = logits.argmax(1).numpy()
    y_true = test_xy[1].numpy()
    acc = accuracy_score(y_true, pred)
    print(f"Held-out test  loss={test_loss:.4f}  accuracy={acc:.4f}")
    print(classification_report(y_true, pred, digits=3))

    torch.save({
        "state_dict": best["state"],
        "lr": best_lr,
        "epoch": best["epoch"],
        "val_loss": best["val_loss"],
        "test_indices": [int(i) for i in te],
    }, out / "model.pt")

    metrics = {
        "selected_lr": best_lr,
        "checkpoint_epoch": best["epoch"],
        "val_loss": best["val_loss"],
        "test_loss": test_loss,
        "test_accuracy": acc,
        "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)},
        "lr_search": {str(k): {"best_val_loss": v["val_loss"], "epoch": v["epoch"]}
                      for k, v in results.items()},
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
        "classification_report": classification_report(y_true, pred, output_dict=True),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved {out/'model.pt'} and {out/'metrics.json'}")
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--out", default="artifacts")
    a = p.parse_args()
    train(a.out, a.epochs, a.patience)
