#!/usr/bin/env python
"""Look inside one of the team's batch files. Needs only numpy (no torch).

  python scripts/inspect_batch.py "data/CIFAR-10-Train-Valid-Split (also has original test_batch)/train_batch"
  python scripts/inspect_batch.py "data/CIFAR-10-Label_Noise-ALL/Corrupted Datasets/noise_10/seed_0" \
      --against "data/CIFAR-10-Train-Valid-Split (also has original test_batch)/train_batch"
  python scripts/inspect_batch.py --dataset_id LN-10-S1 --variant cleaned --against "data/CIFAR-10-Train-Valid-Split (also has original test_batch)/train_batch"

Prints keys, shapes, label histogram and the metadata.json summary. With --against <clean train_batch>
it also counts how many labels differ from the clean split (= corrupted labels still in the set), which
checks the assumption that row order is preserved and gives the ground truth for the cleaning metrics.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.batches import CLASSES, VARIANTS, load_batch, read_metadata, summarize_metadata, tracker_path  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("path", nargs="?", help="batch file or the folder containing train_batch")
    p.add_argument("--dataset_id", help="tracker id, e.g. LN-10-S1 (with --variant, instead of path)")
    p.add_argument("--variant", choices=VARIANTS)
    p.add_argument("--data_root", default="data")
    p.add_argument("--against", help="clean split train_batch to compare labels with")
    args = p.parse_args(argv)

    if args.path:
        path = Path(args.path)
    elif args.dataset_id and args.variant:
        path = Path(args.data_root) / tracker_path(args.dataset_id, args.variant)
    else:
        p.error("give a path, or --dataset_id with --variant")
    folder = path if path.is_dir() else path.parent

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
        print("metadata.json:", summarize_metadata(meta))
        removed = meta.get("removed_indices")
        if removed is not None:
            print(f"   removed_indices: {len(removed)} entries, first {removed[:5]}")

    if args.against:
        _, y_clean, _ = load_batch(args.against)
        if len(y) == len(y_clean):
            diff = int((y != y_clean).sum())
            print(f"vs clean : same length ({len(y)}); labels that differ = {diff}  ({diff / len(y):.2%})")
        elif meta is not None and meta.get("removed_indices") is not None:
            kept = np.delete(np.arange(len(y_clean)), np.asarray(meta["removed_indices"], dtype=np.int64))
            if len(kept) == len(y):
                diff = int((y != y_clean[kept]).sum())
                expected = meta.get("detection_quality", {}).get("noise_rate_after")
                exp_txt = f", metadata implies ~{expected * len(y):.0f}" if expected is not None else ""
                print(f"vs clean : {len(y_clean)} -> {len(y)} rows after removing {len(meta['removed_indices'])}; "
                      f"labels still wrong = {diff}{exp_txt}")
            else:
                print(f"vs clean : cannot align ({len(y_clean)} clean rows minus {len(meta['removed_indices'])} "
                      f"removed != {len(y)})")
        else:
            print(f"vs clean : different length ({len(y)} vs {len(y_clean)}) and no removed_indices to align with")
    return 0


if __name__ == "__main__":
    sys.exit(main())
