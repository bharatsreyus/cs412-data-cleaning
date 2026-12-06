#!/usr/bin/env python
"""Look inside one of the team's batch files. Needs only numpy (no torch).

  python scripts/inspect_batch.py "data/CIFAR-10-Train-Valid-Split (also has original test_batch)/train_batch"
  python scripts/inspect_batch.py --dataset_id LN-10-S1 --variant cleaned
  python scripts/inspect_batch.py --dataset_id SVHN-10-S1 --variant random
  python scripts/inspect_batch.py "data/CIFAR-10-Corrupted-ALL/Corrupted Datasets - CleanLab/noise_10/seed_0"

Prints keys, shapes, label histogram and the sidecar metadata summary. For a corrupted / cleaned /
random set it also counts how many corrupted rows are still in the set (ground truth: label diff
against the clean split for LN, corruption_info.npz for SVHN) and compares with what the cleaner's
own report implies. Matching numbers confirm the row-order assumption the training metrics rely on.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.batches import (CLASSES, VARIANTS, expected_corrupted_remaining, ground_truth_mask,  # noqa: E402
                         load_batch, read_metadata, removed_indices, summarize_metadata, tracker_path)

DEFAULT_SPLIT = "CIFAR-10-Train-Valid-Split (also has original test_batch)"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("path", nargs="?", help="batch file or the folder containing train_batch")
    p.add_argument("--dataset_id", help="tracker id, e.g. LN-10-S1 or SVHN-30-S2 (with --variant, instead of path)")
    p.add_argument("--variant", choices=VARIANTS)
    p.add_argument("--data_root", default="data")
    p.add_argument("--split_dir", help=f"folder with the clean split (default: <data_root>/{DEFAULT_SPLIT})")
    p.add_argument("--against", help="(legacy) path to the clean split train_batch; same as --split_dir <its folder>")
    args = p.parse_args(argv)

    if args.path:
        path = Path(args.path)
    elif args.dataset_id and args.variant:
        path = Path(args.data_root) / tracker_path(args.dataset_id, args.variant)
    else:
        p.error("give a path, or --dataset_id with --variant")
    folder = path if path.is_dir() else path.parent
    if args.against:
        split_dir = Path(args.against).parent
    else:
        split_dir = Path(args.split_dir) if args.split_dir else Path(args.data_root) / DEFAULT_SPLIT

    x, y, extras = load_batch(path)
    print(f"file     : {path if path.is_file() else path / 'train_batch'}")
    print(f"images   : {x.shape} {x.dtype}   labels: {y.shape} {y.dtype}  min={y.min()} max={y.max()}")
    print(f"extra keys: {list(extras)}")
    for k, v in extras.items():
        shape = getattr(v, "shape", None) or (len(v) if hasattr(v, "__len__") else "")
        print(f"   {k}: {type(v).__name__} {shape}")
    counts = np.bincount(y, minlength=10)
    print("labels   : " + ", ".join(f"{CLASSES[i]}={counts[i]}" for i in range(10)))

    meta = read_metadata(folder)
    if meta is not None:
        print(f"{meta['_file']}: {summarize_metadata(meta)}")
    removed = removed_indices(folder)
    if removed is not None:
        print(f"removed rows: {len(removed)} (first {removed[:5].tolist()})")

    if folder.resolve() != split_dir.resolve():
        mask = ground_truth_mask(y, folder, split_dir)
        if mask is None:
            print("corrupted rows still in this set: cannot determine (need the clean split train_batch for LN sets, "
                  "or corruption_info.npz from the corrupted SVHN folder)")
        else:
            n_bad = int(mask.sum())
            expected = expected_corrupted_remaining(meta, len(y))
            exp_txt = f"; the cleaner's report implies {expected}" if expected is not None else ""
            print(f"corrupted rows still in this set: {n_bad} of {len(y)} ({n_bad / len(y):.2%}){exp_txt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
