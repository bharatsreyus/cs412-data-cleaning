#!/usr/bin/env python
"""The ONE entry point for every training run (laptop, Colab, cluster).

Examples (run from the repo root):
  python scripts/run_experiment.py --config configs/debug.yaml --run_id DEBUG
  python scripts/run_experiment.py --config configs/custom_cnn.yaml --run_id RUN-01 --seed 1
  python scripts/run_experiment.py --config configs/resnet18.yaml --run_id RUN-40 --seed 1 \
      --dataset_id LN-10-S1 --variant cleaned --label "ResNet-18 | LN-10-S1 - Cleaned"

Outputs: results/<run_id>/{config.yaml, log.txt, history.json, metrics.json, test_preds.npy}
         and one row appended to results/results.csv (mirror the folder to Drive afterwards).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.batches import VARIANTS, tracker_path  # noqa: E402
from src.utils import (Logger, append_csv_row, env_info, git_info, load_config, now_iso,  # noqa: E402
                       save_yaml)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="YAML config, e.g. configs/custom_cnn.yaml")
    p.add_argument("--run_id", required=True, help="tracker run id, e.g. RUN-01 (or DEBUG)")
    p.add_argument("--dataset_id", help="tracker dataset id, e.g. LN-10-S1 (needs --variant)")
    p.add_argument("--variant", choices=VARIANTS, help="corrupted | cleaned | random (with --dataset_id)")
    p.add_argument("--dataset", help="train_dir override: folder under data_root containing train_batch")
    p.add_argument("--seed", type=int, help="training seed override (use the dataset seed)")
    p.add_argument("--epochs", type=int, help="override epochs (quick tests only; never for real runs)")
    p.add_argument("--data_root", help="override data_root (e.g. the mounted Drive folder on Colab)")
    p.add_argument("--results_dir", default="results", help="where run folders + results.csv go")
    p.add_argument("--label", default="", help="free text copied to results.csv, e.g. 'Custom CNN | LN-10-S1 - Cleaned'")
    p.add_argument("--notes", default="", help="free text copied to results.csv")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="config overrides, e.g. --set lr=0.05 weight_decay=0.001 (tuning only; real runs use the frozen yaml)")
    p.add_argument("--skip_test", action="store_true", help="never evaluate on the test set (use for hyper-parameter tuning)")
    p.add_argument("--overwrite", action="store_true", help="allow re-running an existing run_id")
    return p.parse_args(argv)


def parse_overrides(pairs):
    """['lr=0.05', 'augment=false'] -> {'lr': 0.05, 'augment': False} (values parsed as YAML scalars)."""
    out = {}
    for item in pairs or []:
        if "=" not in item:
            raise SystemExit(f"--set expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        out[key.strip()] = yaml.safe_load(value)
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)

    # ---- apply CLI overrides to the config (the resolved config is saved with the run) ----
    if args.dataset_id or args.variant:
        if not (args.dataset_id and args.variant):
            raise SystemExit("--dataset_id and --variant must be given together")
        cfg["train_dir"] = tracker_path(args.dataset_id, args.variant)
    if args.dataset:
        cfg["train_dir"] = args.dataset
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.data_root:
        cfg["data_root"] = args.data_root
    cfg.update(parse_overrides(args.set))
    if args.skip_test:
        cfg["skip_test"] = True

    results_dir = Path(args.results_dir)
    run_dir = results_dir / args.run_id
    if run_dir.exists() and any(run_dir.iterdir()):
        if not args.overwrite:
            raise SystemExit(f"{run_dir} already exists; pick another --run_id or pass --overwrite")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    log = Logger(run_dir / "log.txt")
    git, env = git_info(), env_info()
    save_yaml(cfg, run_dir / "config.yaml")
    log(f"run_id={args.run_id} config={args.config} git={git['commit']} ({git['branch']}, dirty={git['dirty']})")
    log(f"env={env}")
    if git["dirty"]:
        log("WARNING: uncommitted changes in the repo. Fine for DEBUG; commit before a real run.")

    from src.train import run  # imported here so --help works without torch installed

    metrics = run(cfg, run_dir, log)

    row = {
        "run_id": args.run_id, "label": args.label, "model": cfg["model"], "train_dir": cfg["train_dir"],
        "train_seed": cfg.get("seed"), "git_commit": git["commit"], "git_dirty": git["dirty"],
        "config": args.config, "train_size": metrics["train_size"], "valid_size": metrics["valid_size"],
        "test_size": metrics["test_size"], "epochs": metrics["epochs"],
        "val_acc_final": round(metrics["val_acc_final"], 4), "val_acc_best": round(metrics["val_acc_best"], 4),
        "best_epoch": metrics["best_epoch"],
        "test_acc": None if metrics["test_acc"] is None else round(metrics["test_acc"], 4),
        "n_corrupted_in_train": metrics["n_corrupted_in_train"], "runtime_s": metrics["runtime_s"],
        "device": metrics["device"], "torch": env.get("torch"), "timestamp": now_iso(),
        "notes": " ".join(filter(None, [args.notes, " ".join(args.set) if args.set else ""])),
    }
    append_csv_row(results_dir / "results.csv", row)
    log(f"appended to {results_dir / 'results.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
