"""Training loop. One function, config-driven, identical on laptop / Colab / cluster."""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import build_datasets
from .evaluate import evaluate, per_class_accuracy
from .models import build_model, count_params
from .utils import get_device, save_json, set_seed


def make_optimizer(cfg: dict, model):
    name = str(cfg.get("optimizer", "sgd")).lower()
    lr = float(cfg["lr"])
    wd = float(cfg.get("weight_decay", 0.0))
    if name == "sgd":
        momentum = float(cfg.get("momentum", 0.9))
        nesterov = bool(cfg.get("nesterov", False)) and momentum > 0
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, nesterov=nesterov, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    raise ValueError(f"unknown optimizer {name!r}; use sgd or adamw")


def make_scheduler(cfg: dict, optimizer, total_steps: int):
    name = str(cfg.get("schedule", "cosine")).lower()
    if name == "none":
        return None
    if name == "cosine":  # per-step cosine decay from lr to 0 over the whole run
        total = max(int(total_steps), 1)
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: 0.5 * (1.0 + math.cos(math.pi * min(step, total) / total))
        )
    raise ValueError(f"unknown schedule {name!r}; use cosine or none")


def run(cfg: dict, run_dir, log=print) -> dict:
    """Train with a fixed budget from cfg, evaluate on valid + test, write outputs to run_dir."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 0))
    set_seed(seed)
    device = get_device(cfg.get("device", "auto"))
    use_amp = bool(cfg.get("amp", False)) and device.type == "cuda"

    datasets, info = build_datasets(cfg)
    nw = int(cfg.get("num_workers", 0))
    pin = device.type == "cuda"
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(datasets["train"], batch_size=int(cfg["batch_size"]), shuffle=True,
                              num_workers=nw, pin_memory=pin, generator=gen, persistent_workers=nw > 0)
    valid_loader = DataLoader(datasets["valid"], batch_size=256, shuffle=False, num_workers=nw, pin_memory=pin)
    test_loader = DataLoader(datasets["test"], batch_size=256, shuffle=False, num_workers=nw, pin_memory=pin)

    model = build_model(cfg["model"], num_classes=int(cfg.get("num_classes", 10))).to(device)
    n_params = count_params(model)
    log(f"model={cfg['model']} params={n_params:,} device={device} amp={use_amp} seed={seed}")
    log(f"train={info['train_size']} (of {info['train_size_full']}) valid={info['valid_size']} "
        f"test={info['test_size']} train_dir={info['train_dir']} corrupted_in_train={info['n_corrupted_in_train']}")

    epochs = int(cfg["epochs"])
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    optimizer = make_optimizer(cfg, model)
    scheduler = make_scheduler(cfg, optimizer, epochs * len(train_loader))
    grad_scaler_cls = getattr(torch.amp, "GradScaler", None) or torch.cuda.amp.GradScaler  # torch < 2.3 fallback
    scaler = grad_scaler_cls(enabled=use_amp)

    history, best_val, best_epoch = [], -1.0, -1
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, correct, seen, t_epoch = 0.0, 0, 0, time.time()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        val = evaluate(model, valid_loader, device)
        rec = {"epoch": epoch, "train_loss": loss_sum / max(seen, 1), "train_acc": correct / max(seen, 1),
               "val_loss": val["loss"], "val_acc": val["acc"], "lr": optimizer.param_groups[0]["lr"],
               "epoch_time_s": round(time.time() - t_epoch, 1)}
        history.append(rec)
        if val["acc"] > best_val:
            best_val, best_epoch = val["acc"], epoch
        log(f"epoch {epoch:3d}/{epochs}  train_loss={rec['train_loss']:.4f}  train_acc={rec['train_acc']:.4f}  "
            f"val_acc={val['acc']:.4f}  lr={rec['lr']:.5f}  ({rec['epoch_time_s']}s)")

    # Final-epoch model is THE model of the run (fixed budget, no early stopping on test).
    # skip_test=True (hyper-parameter tuning) never touches the test set at all.
    skip_test = bool(cfg.get("skip_test", False))
    test = None if skip_test else evaluate(model, test_loader, device)
    runtime = time.time() - t0
    if test is not None:
        np.save(run_dir / "test_preds.npy", test["preds"])
    save_json(history, run_dir / "history.json")
    if cfg.get("save_checkpoint"):
        torch.save(model.state_dict(), run_dir / "model.pt")

    metrics = {
        "model": cfg["model"], "n_params": n_params, "seed": seed, "device": str(device), "amp": use_amp,
        "epochs": epochs, "train_dir": info["train_dir"], "train_size": info["train_size"],
        "train_size_full": info["train_size_full"], "valid_size": info["valid_size"], "test_size": info["test_size"],
        "n_corrupted_in_train": info["n_corrupted_in_train"], "dataset_metadata": info["metadata"],
        "val_acc_final": history[-1]["val_acc"], "val_acc_best": best_val, "best_epoch": best_epoch,
        "test_acc": None if test is None else test["acc"], "test_loss": None if test is None else test["loss"],
        "test_per_class_acc": None if test is None else per_class_accuracy(test["preds"], test["labels"]),
        "skip_test": skip_test, "runtime_s": round(runtime, 1),
        "hparams": {k: cfg.get(k) for k in ("lr", "weight_decay", "momentum", "nesterov", "optimizer",
                                            "schedule", "batch_size", "augment")},
    }
    save_json(metrics, run_dir / "metrics.json")
    test_txt = "test_acc=skipped" if test is None else f"test_acc={test['acc']:.4f}"
    log(f"DONE  val_acc_final={metrics['val_acc_final']:.4f}  val_acc_best={best_val:.4f} (epoch {best_epoch})  "
        f"{test_txt}  runtime={runtime:.0f}s")
    return metrics
