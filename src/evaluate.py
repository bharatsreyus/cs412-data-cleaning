"""Evaluation helpers: accuracy, loss, predictions."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    """Return {'acc', 'loss', 'preds', 'labels'} for a DataLoader. preds/labels are numpy arrays."""
    model.eval()
    preds, labels = [], []
    loss_sum, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss_sum += F.cross_entropy(logits.float(), y, reduction="sum").item()
        preds.append(logits.argmax(1).cpu())
        labels.append(y.cpu())
        n += len(y)
    preds = torch.cat(preds).numpy()
    labels = torch.cat(labels).numpy()
    return {"acc": float((preds == labels).mean()), "loss": loss_sum / max(n, 1), "preds": preds, "labels": labels}


def per_class_accuracy(preds, labels, num_classes: int = 10) -> list[float]:
    preds, labels = np.asarray(preds), np.asarray(labels)
    out = []
    for c in range(num_classes):
        m = labels == c
        out.append(float((preds[m] == c).mean()) if m.any() else float("nan"))
    return out
