#!/usr/bin/env python
"""Hyper-parameter grid on the CLEAN split, scored on the VALIDATION set only (test is never evaluated).

  python scripts/tune.py --config configs/custom_cnn.yaml
  python scripts/tune.py --config configs/resnet18.yaml --lrs 0.05 0.1 --wds 0.0005 0.001
  python scripts/tune.py --config configs/custom_cnn.yaml --dry_run          # just list the runs

Each (lr, weight_decay) pair is one run_experiment.py call with --skip_test, written to
results_tuning/TUNE-<model>-lr<lr>-wd<wd>/. Completed runs are skipped, so you can re-run the
command after an interruption. At the end a ranked table is printed and saved to
results_tuning/summary_<model>.csv. Put the winner into configs/<model>.yaml and commit.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.utils import load_config  # noqa: E402

RUN_SCRIPT = REPO_ROOT / "scripts" / "run_experiment.py"


def fmt(v):
    return f"{v:g}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="configs/custom_cnn.yaml or configs/resnet18.yaml")
    p.add_argument("--lrs", type=float, nargs="+", default=[0.02, 0.05, 0.1])
    p.add_argument("--wds", type=float, nargs="+", default=[0.0005, 0.001])
    p.add_argument("--epochs", type=int, help="override the config's epochs for the whole grid")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--data_root")
    p.add_argument("--results_dir", default="results_tuning")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="extra overrides applied to every run")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    model = cfg["model"]
    results_dir = Path(args.results_dir)
    grid = [(lr, wd) for lr in args.lrs for wd in args.wds]
    print(f"model={model}  grid={len(grid)} runs  epochs={args.epochs or cfg['epochs']}  seed={args.seed}  "
          f"results -> {results_dir}/")

    for i, (lr, wd) in enumerate(grid, 1):
        run_id = f"TUNE-{model}-lr{fmt(lr)}-wd{fmt(wd)}" + (f"-ep{args.epochs}" if args.epochs else "")
        if (results_dir / run_id / "metrics.json").exists():
            print(f"[{i}/{len(grid)}] {run_id}: done, skipping")
            continue
        cmd = [sys.executable, str(RUN_SCRIPT), "--config", args.config, "--run_id", run_id, "--seed", str(args.seed),
               "--results_dir", str(results_dir), "--skip_test", "--overwrite",
               "--label", f"TUNE {model} lr={fmt(lr)} wd={fmt(wd)}",
               "--set", f"lr={fmt(lr)}", f"weight_decay={fmt(wd)}", *args.set]
        if args.epochs:
            cmd += ["--epochs", str(args.epochs)]
        if args.data_root:
            cmd += ["--data_root", args.data_root]
        print(f"[{i}/{len(grid)}] {run_id}: " + ("would run" if args.dry_run else "running"))
        if args.dry_run:
            continue
        t0 = time.time()
        rc = subprocess.call(cmd, cwd=REPO_ROOT)
        print(f"    -> exit {rc} in {(time.time() - t0) / 60:.1f} min")

    # ---- ranked table ----
    rows = []
    for lr, wd in grid:
        run_id = f"TUNE-{model}-lr{fmt(lr)}-wd{fmt(wd)}" + (f"-ep{args.epochs}" if args.epochs else "")
        mpath = results_dir / run_id / "metrics.json"
        if not mpath.exists():
            continue
        m = json.loads(mpath.read_text(encoding="utf-8"))
        hist = json.loads((results_dir / run_id / "history.json").read_text(encoding="utf-8"))
        tail = [h["val_acc"] for h in hist[-5:]]
        rows.append({"run_id": run_id, "lr": lr, "weight_decay": wd, "epochs": m["epochs"],
                     "val_acc_final": m["val_acc_final"], "val_acc_best": m["val_acc_best"],
                     "best_epoch": m["best_epoch"], "runtime_min": round(m["runtime_s"] / 60, 1),
                     "val_acc_last5": " ".join(f"{v:.4f}" for v in tail)})
    if not rows:
        print("no finished runs yet")
        return 0
    rows.sort(key=lambda r: r["val_acc_final"], reverse=True)
    out = results_dir / f"summary_{model}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{'rank':<5}{'lr':<8}{'wd':<9}{'val_final':<11}{'val_best':<10}{'best_ep':<9}{'min':<7}last 5 epochs (val_acc)")
    for k, r in enumerate(rows, 1):
        print(f"{k:<5}{fmt(r['lr']):<8}{fmt(r['weight_decay']):<9}{r['val_acc_final']:<11.4f}{r['val_acc_best']:<10.4f}"
              f"{r['best_epoch']:<9}{r['runtime_min']:<7}{r['val_acc_last5']}")
    best = rows[0]
    print(f"\nWinner by final-epoch validation accuracy: lr={fmt(best['lr'])}  weight_decay={fmt(best['weight_decay'])}"
          f"  (val_acc_final={best['val_acc_final']:.4f}).  Saved {out}.")
    print(f"Next: set lr/weight_decay in {args.config}, commit ('Freeze {model} budget: ...'), never change them again.")
    if best["best_epoch"] >= best["epochs"] - 1:
        print("Note: the winner was still improving in the last epochs; consider one extra run with --epochs 40.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
