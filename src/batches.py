"""Pure-numpy helpers for the team's CIFAR-10-style pickle files.

No torch here on purpose: scripts/inspect_batch.py works even on a machine
without PyTorch.

File format (every train_batch / valid_batch / test_batch on Drive):
    a pickled dict with  data   -> uint8 array (N, 3072)  [R plane, G plane, B plane]
                         labels -> list/array of N ints in 0..9
    keys may be bytes (original CIFAR-10) or str (files re-pickled in Python 3).
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

# ---- Tracker vocabulary -> Drive folder layout -------------------------------------------
# Tracker S1/S2/S3 are the lead's seed_0/seed_1/seed_2. Cleaning + random removal used seed 4120123.
_LN_ROOT = "CIFAR-10-Label_Noise-ALL"
_CLEAN_SEED_DIR = "clean_seed_4120123"
VARIANTS = ("corrupted", "cleaned", "random")


def tracker_path(dataset_id: str, variant: str) -> str:
    """Map a tracker dataset ID ('LN-10-S1') + variant to the folder under data_root.

    >>> tracker_path("LN-10-S1", "corrupted")
    'CIFAR-10-Label_Noise-ALL/Corrupted Datasets/noise_10/seed_0'
    """
    try:
        family, rate, seed_tag = dataset_id.upper().split("-")
        seed = int(seed_tag.lstrip("S")) - 1
    except ValueError as e:  # pragma: no cover - message is the point
        raise ValueError(f"bad dataset id {dataset_id!r}; expected e.g. LN-10-S1") from e
    if family != "LN":
        raise ValueError(f"{dataset_id}: only LN-* datasets exist on Drive so far (SVHN-* are not prepared yet)")
    if variant == "corrupted":
        return f"{_LN_ROOT}/Corrupted Datasets/noise_{rate}/seed_{seed}"
    if variant in ("cleaned", "random"):
        sub = "cleanlab" if variant == "cleaned" else "random"
        return f"{_LN_ROOT}/Cleaned Datasets/noise_{rate}/seed_{seed}/{_CLEAN_SEED_DIR}/{sub}"
    raise ValueError(f"unknown variant {variant!r}; use one of {VARIANTS}")


# ---- Reading the pickles -------------------------------------------------------------------
def load_batch(path):
    """Return (x uint8 [N,3,32,32], y int64 [N], extras dict) from a batch file or its folder."""
    path = Path(path)
    if path.is_dir():
        path = path / "train_batch"
    with open(path, "rb") as f:
        raw = pickle.load(f, encoding="bytes")
    d = {(k.decode() if isinstance(k, bytes) else k): v for k, v in raw.items()}
    label_key = "labels" if "labels" in d else "fine_labels"
    arr = np.asarray(d["data"])
    if arr.ndim == 2:                      # (N, 3072) CIFAR layout
        x = arr.reshape(-1, 3, 32, 32)
    elif arr.ndim == 4 and arr.shape[-1] == 3:  # (N, 32, 32, 3) just in case
        x = arr.transpose(0, 3, 1, 2)
    elif arr.ndim == 4 and arr.shape[1] == 3:   # (N, 3, 32, 32)
        x = arr
    else:
        raise ValueError(f"{path}: unexpected data shape {arr.shape}")
    x = np.ascontiguousarray(x, dtype=np.uint8)
    y = np.asarray(d[label_key], dtype=np.int64).reshape(-1)
    if len(x) != len(y):
        raise ValueError(f"{path}: {len(x)} images but {len(y)} labels")
    extras = {k: v for k, v in d.items() if k not in ("data", label_key)}
    return x, y, extras


def read_metadata(folder) -> dict | None:
    """metadata.json written by the corruption / cleaning scripts, if present."""
    p = Path(folder) / "metadata.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def summarize_metadata(meta: dict | None) -> dict | None:
    """Same dict without long lists (removed_indices has thousands of entries)."""
    if meta is None:
        return None
    return {k: v for k, v in meta.items() if not (isinstance(v, list) and len(v) > 20)}


def ground_truth_mask(y_train, train_dir, split_dir):
    """Which rows of a training set carry a WRONG label (True = corrupted).

    Works because every corrupted/cleaned train_batch keeps the row order of the clean
    split train_batch; cleaned sets just drop the rows listed in metadata.json.
    Returns None when it cannot be determined. Evaluation-only: never feed this to training.
    """
    train_dir, split_dir = Path(train_dir), Path(split_dir)
    clean_path = split_dir / "train_batch"
    if not clean_path.exists():
        return None
    if train_dir.resolve() == split_dir.resolve():
        return np.zeros(len(y_train), dtype=bool)
    _, y_clean, _ = load_batch(clean_path)
    y_train = np.asarray(y_train)
    if len(y_train) == len(y_clean):
        return y_train != y_clean
    meta = read_metadata(train_dir)
    removed = None if meta is None else meta.get("removed_indices")
    if removed is not None:
        kept = np.delete(np.arange(len(y_clean)), np.asarray(removed, dtype=np.int64))
        if len(kept) == len(y_train):
            return y_train != y_clean[kept]
    return None


def subset_indices(n: int, k, seed: int):
    """Deterministic random subset of range(n) (sorted). k=None/0/>=n means all rows."""
    if not k or int(k) >= n:
        return np.arange(n)
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(n, size=int(k), replace=False))
