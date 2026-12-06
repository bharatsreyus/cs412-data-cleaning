"""PyTorch datasets built from the team's batch files (see src/batches.py for the file format)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .batches import ground_truth_mask, load_batch, read_metadata, resolve_train_dir, subset_indices, summarize_metadata

CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)


class CifarArrayDataset(Dataset):
    """In-memory CIFAR images. augment=True adds random crop (pad 4) + horizontal flip."""

    def __init__(self, x_uint8, y, augment: bool = False):
        self.x = torch.from_numpy(np.ascontiguousarray(x_uint8))   # (N, 3, 32, 32) uint8
        self.y = torch.from_numpy(np.asarray(y, dtype=np.int64))
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = self.x[i].float().div_(255.0)                        # new tensor, self.x untouched
        if self.augment:
            img = F.pad(img, (4, 4, 4, 4))
            top, left = torch.randint(0, 9, (2,)).tolist()
            img = img[:, top:top + 32, left:left + 32]
            if torch.rand(()) < 0.5:
                img = img.flip(-1)
        img = (img - CIFAR_MEAN) / CIFAR_STD
        return img, self.y[i]


def build_datasets(cfg: dict):
    """Load train/valid/test for a config. Returns (datasets dict, info dict for the results log)."""
    root = Path(cfg["data_root"])
    split_dir = root / cfg["split_dir"]
    train_dir = resolve_train_dir(root, cfg["train_dir"])
    seed = int(cfg.get("seed", 0))

    x_tr, y_tr, _ = load_batch(train_dir / "train_batch")
    x_va, y_va, _ = load_batch(split_dir / "valid_batch")
    x_te, y_te, _ = load_batch(split_dir / "test_batch")

    # Ground truth about label corruption, computed on the FULL training set, evaluation only.
    mask = ground_truth_mask(y_tr, train_dir, split_dir)
    info = {
        "train_dir": str(cfg["train_dir"]),
        "train_size_full": int(len(y_tr)),
        "n_corrupted_in_train": None if mask is None else int(mask.sum()),
        "metadata": summarize_metadata(read_metadata(train_dir)),
    }

    i_tr = subset_indices(len(y_tr), cfg.get("train_subset"), seed)
    i_va = subset_indices(len(y_va), cfg.get("valid_subset"), seed)
    i_te = subset_indices(len(y_te), cfg.get("test_subset"), seed)
    datasets = {
        "train": CifarArrayDataset(x_tr[i_tr], y_tr[i_tr], augment=bool(cfg.get("augment", True))),
        "valid": CifarArrayDataset(x_va[i_va], y_va[i_va]),
        "test": CifarArrayDataset(x_te[i_te], y_te[i_te]),
    }
    info.update(train_size=len(i_tr), valid_size=len(i_va), test_size=len(i_te))
    return datasets, info
