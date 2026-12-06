"""Pure-numpy helpers for the team's CIFAR-10-style pickle files.

No torch here on purpose: scripts/inspect_batch.py works even on a machine
without PyTorch.

File format (every train_batch / valid_batch / test_batch on Drive):
    a pickled dict with  data   -> uint8 array (N, 3072)  [R plane, G plane, B plane]
                         labels -> list/array of N ints in 0..9
    keys may be bytes (original CIFAR-10) or str (files re-pickled in Python 3).

Two dataset families live on Drive with different folder conventions (see tracker_path):
    LN-*   (wrong labels, cleaned with Cleanlab)        made by Junbo
    SVHN-* (SVHN images injected, cleaned with IF)      made by Hengrui
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

# ---- Tracker vocabulary -> Drive folder layout -------------------------------------------
# Tracker S1/S2/S3 are seed_0/seed_1/seed_2 in both families; the second batch of datasets (final report,
# Dec 2026) is S4/S5/S6 = seed_3/seed_4/seed_5. Cleaning + random removal used seed 4120123 for the first batch;
# resolve_train_dir() tolerates a different clean_seed_* folder name for the new ones.
LN_ROOT = "CIFAR-10-Corrupted-ALL"            # both families live under this Drive folder (renamed 2026-11-25)
LN_CORRUPTED_DIR = "Corrupted Datasets - CleanLab"
LN_CLEANED_DIR = "Cleaned Datasets - CleanLab"
_CLEAN_SEED_DIR = "clean_seed_4120123"
# names used before 2026-11-25 (old local copies of the data, old results.csv rows); resolve_train_dir tries them too
LEGACY_NAMES = {LN_ROOT: "CIFAR-10-Label_Noise-ALL", LN_CORRUPTED_DIR: "Corrupted Datasets", LN_CLEANED_DIR: "Cleaned Datasets"}
VARIANTS = ("corrupted", "cleaned", "random")
FAMILIES = ("LN", "SVHN")
RATES = ("10", "30")
SEED_TAGS = ("S1", "S2", "S3")                # the tracker's original three seeds
EXTRA_SEED_TAGS = ("S4", "S5", "S6")          # second batch (Drive seed_3..seed_5)
ALL_SEED_TAGS = SEED_TAGS + EXTRA_SEED_TAGS
MAX_SEED = len(ALL_SEED_TAGS)
DATASET_IDS = [f"{fam}-{rate}-{s}" for fam in FAMILIES for rate in RATES for s in SEED_TAGS]        # tracker order
EXTRA_DATASET_IDS = [f"{fam}-{rate}-{s}" for fam in FAMILIES for rate in RATES for s in EXTRA_SEED_TAGS]
ALL_DATASET_IDS = DATASET_IDS + EXTRA_DATASET_IDS


def parse_dataset_id(dataset_id: str):
    """'LN-10-S1' -> ('LN', '10', 1). Raises ValueError with a helpful message."""
    try:
        family, rate, seed_tag = dataset_id.upper().split("-")
        seed_no = int(seed_tag.lstrip("S"))
    except ValueError as e:
        raise ValueError(f"bad dataset id {dataset_id!r}; expected e.g. LN-10-S1 or SVHN-30-S6") from e
    if family not in FAMILIES or rate not in RATES or not 1 <= seed_no <= MAX_SEED:
        raise ValueError(f"bad dataset id {dataset_id!r}; family in {FAMILIES}, rate in {RATES}, seed S1..S{MAX_SEED}")
    return family, rate, seed_no


def tracker_path(dataset_id: str, variant: str) -> str:
    """Map a tracker dataset ID + variant ('corrupted'|'cleaned'|'random') to the folder under data_root.

    >>> tracker_path("LN-10-S1", "corrupted")
    'CIFAR-10-Corrupted-ALL/Corrupted Datasets - CleanLab/noise_10/seed_0'
    >>> tracker_path("SVHN-30-S2", "random")
    'CIFAR-10-Corrupted-ALL/Cleaned Datasets - SVHN/random_removal/seed1_rate0.3'
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; use one of {VARIANTS}")
    family, rate, seed_no = parse_dataset_id(dataset_id)
    seed = seed_no - 1
    if family == "LN":
        if variant == "corrupted":
            return f"{LN_ROOT}/{LN_CORRUPTED_DIR}/noise_{rate}/seed_{seed}"
        sub = "cleanlab" if variant == "cleaned" else "random"
        return f"{LN_ROOT}/{LN_CLEANED_DIR}/noise_{rate}/seed_{seed}/{_CLEAN_SEED_DIR}/{sub}"
    leaf = f"seed{seed}_rate0.{rate[0]}"          # 10 -> rate0.1, 30 -> rate0.3
    if variant == "corrupted":
        return f"{LN_ROOT}/Corrupted Datasets - SVHN/{leaf}"
    if variant == "cleaned":
        return f"{LN_ROOT}/Cleaned Datasets - SVHN/{leaf}"
    return f"{LN_ROOT}/Cleaned Datasets - SVHN/random_removal/{leaf}"


def resolve_train_dir(data_root, rel_dir) -> Path:
    """data_root / rel_dir, tolerating the pre-2026-11-25 folder names and a different clean_seed_<n> folder.

    Tries, in order: the exact path; the same path with the legacy folder names (an old local copy of the data);
    for cleaned LN sets, a unique clean_seed_* sibling (a later batch cleaned with another seed). When nothing
    matches, the unresolved path is returned so callers report it as missing.
    """
    root = Path(data_root)
    exact = root / rel_dir
    if exact.exists():
        return exact
    parts = list(Path(rel_dir).parts)
    legacy = [LEGACY_NAMES.get(x, x) for x in parts]
    if legacy != parts and root.joinpath(*legacy).exists():
        return root.joinpath(*legacy)
    if _CLEAN_SEED_DIR in parts:
        for variant in (parts, legacy):
            i = variant.index(_CLEAN_SEED_DIR)
            parent = root.joinpath(*variant[:i])
            matches = sorted(parent.glob("clean_seed_*")) if parent.exists() else []
            if len(matches) == 1:
                return matches[0].joinpath(*variant[i + 1:])
    return exact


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


# ---- Sidecar files written by the corruption / cleaning scripts -----------------------------
METADATA_FILES = ("metadata.json", "report.json", "corruption_metadata.json")


def read_metadata(folder) -> dict | None:
    """First of metadata.json (LN), report.json (SVHN cleaned/random), corruption_metadata.json (SVHN corrupted)."""
    folder = Path(folder)
    for name in METADATA_FILES:
        p = folder / name
        if p.exists():
            with open(p, encoding="utf-8") as f:
                meta = json.load(f)
            meta["_file"] = name
            return meta
    return None


def summarize_metadata(meta: dict | None) -> dict | None:
    """Same dict without long lists (removed_indices has thousands of entries)."""
    if meta is None:
        return None
    return {k: v for k, v in meta.items() if not (isinstance(v, list) and len(v) > 20)}


def removed_indices(folder):
    """Rows dropped from the full-size set by a cleaner: LN metadata.json -> removed_indices,
    SVHN -> removed_idx.npy. None when the folder is not a cleaned/random set."""
    folder = Path(folder)
    npy = folder / "removed_idx.npy"
    if npy.exists():
        return np.asarray(np.load(npy), dtype=np.int64).reshape(-1)
    meta = read_metadata(folder)
    if meta is not None and meta.get("removed_indices") is not None:
        return np.asarray(meta["removed_indices"], dtype=np.int64)
    return None


def svhn_corrupted_positions(train_dir):
    """Positions (in the full 40k set) whose image was replaced by an SVHN digit, from corruption_info.npz.

    The npz lives in the corrupted folder; for a cleaned/random SVHN folder we look for the
    corrupted sibling with the same leaf name (seedX_rateY) under 'Corrupted Datasets - SVHN'.
    Returns None for label-noise sets or when the file is not available locally.
    """
    train_dir = Path(train_dir)
    candidates = [train_dir / "corruption_info.npz"]
    for parent in train_dir.parents:
        if parent.name in (LN_ROOT, LEGACY_NAMES[LN_ROOT]):
            candidates.append(parent / "Corrupted Datasets - SVHN" / train_dir.name / "corruption_info.npz")
            break
    for p in candidates:
        if p.exists():
            with np.load(p) as z:
                return np.asarray(z["cifar_idx"], dtype=np.int64).reshape(-1)
    return None


def ground_truth_mask(y_train, train_dir, split_dir):
    """Which rows of a training set are corrupted (True = wrong label or injected SVHN image).

    Works because every corrupted/cleaned train_batch keeps the row order of the clean split;
    cleaned sets just drop the rows listed by the cleaner. Evaluation only: never feed this to training.
      LN sets   : compare labels with the clean split train_batch (needs that file).
      SVHN sets : positions from corruption_info.npz (labels are unchanged, so no label diff).
    Returns None when it cannot be determined.
    """
    train_dir, split_dir = Path(train_dir), Path(split_dir)
    y_train = np.asarray(y_train)
    n_train = len(y_train)
    if train_dir.resolve() == split_dir.resolve():
        return np.zeros(n_train, dtype=bool)

    svhn_idx = svhn_corrupted_positions(train_dir)
    if svhn_idx is not None:
        removed = removed_indices(train_dir)
        n_full = n_train + (0 if removed is None else len(removed))
        full = np.zeros(n_full, dtype=bool)
        full[svhn_idx] = True
        if removed is None:
            return full
        kept = np.delete(np.arange(n_full), removed)
        return full[kept] if len(kept) == n_train else None

    clean_path = split_dir / "train_batch"
    if not clean_path.exists():
        return None
    _, y_clean, _ = load_batch(clean_path)
    if n_train == len(y_clean):
        return y_train != y_clean
    removed = removed_indices(train_dir)
    if removed is not None:
        kept = np.delete(np.arange(len(y_clean)), removed)
        if len(kept) == n_train:
            return y_train != y_clean[kept]
    return None


def expected_corrupted_remaining(meta: dict | None, n_rows: int):
    """What the cleaner's own report says should still be corrupted (for cross-checking the mask)."""
    if meta is None:
        return None
    if meta.get("svhn_remaining") is not None:                       # SVHN random_removal report
        return int(meta["svhn_remaining"])
    det = meta.get("detection") or {}
    if det.get("true_corrupted") is not None and det.get("removed_corrupted") is not None:  # SVHN cleaned
        return int(det["true_corrupted"]) - int(det["removed_corrupted"])
    dq = meta.get("detection_quality") or {}
    if dq.get("noise_rate_after") is not None:                       # LN cleaned / random
        return int(round(float(dq["noise_rate_after"]) * n_rows))
    if meta.get("num_corrupted") is not None:                        # corrupted sets (LN and SVHN)
        return int(meta["num_corrupted"])
    return None


def subset_indices(n: int, k, seed: int):
    """Deterministic random subset of range(n) (sorted). k=None/0/>=n means all rows."""
    if not k or int(k) >= n:
        return np.arange(n)
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(n, size=int(k), replace=False))
