#!/usr/bin/env python
"""Resumable queue over the whole run table (RUN-01..RUN-146 + extra baseline seeds; 156 runs, see src/runs.py).

  python scripts/run_all.py --dry_run                              # list everything, nothing runs
  python scripts/run_all.py --seeds 1                              # the complete seed-1 grid (26 + 2 baselines)
  python scripts/run_all.py --seeds 1 --models custom_cnn          # laptop takes the CNN half ...
  python scripts/run_all.py --seeds 1 --models resnet18 --data_root "/content/drive/MyDrive/CS412 Project Datasets" \
         --results_dir "/content/drive/MyDrive/cs412-results"      # ... Colab takes the ResNet half
  python scripts/run_all.py --families LN --seeds 1 2 3            # only label-noise datasets
  python scripts/run_all.py --seeds 4 5 6                          # the second batch of datasets (final report)

Rules the queue follows:
  * a run whose <results_dir>/<run_id>/metrics.json exists is DONE and skipped -> re-running the command
    after a crash / Colab disconnect simply continues (a half-finished run folder is redone);
  * a run whose dataset folder is not under data_root is skipped as MISSING (download it, re-run);
  * order is seed-major: the whole seed-1 grid before anything at seed 2, LN before SVHN, baselines first;
  * every outcome is appended to <results_dir>/queue_status.csv, and an ETA is printed from this session's runs.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.batches import FAMILIES, VARIANTS  # noqa: E402
from src.batches import resolve_train_dir  # noqa: E402
from src.runs import BASELINE_SEEDS, MODELS, all_runs, seed_major, select_runs  # noqa: E402
from src.utils import load_config, now_iso  # noqa: E402

RUN_SCRIPT = REPO_ROOT / "scripts" / "run_experiment.py"
STATUS_COLUMNS = ["timestamp", "run_id", "model", "dataset_id", "variant", "seed", "status", "seconds", "detail"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", choices=[m[0] for m in MODELS])
    p.add_argument("--seeds", nargs="+", type=int, choices=list(BASELINE_SEEDS))
    p.add_argument("--families", nargs="+", choices=list(FAMILIES) + ["CLEAN"], help="LN, SVHN and/or CLEAN (baselines)")
    p.add_argument("--variants", nargs="+", choices=list(VARIANTS) + ["clean"])
    p.add_argument("--only", nargs="+", metavar="RUN-ID", help="explicit run ids, e.g. RUN-01 RUN-40")
    p.add_argument("--baseline_seeds", nargs="+", type=int, default=list(BASELINE_SEEDS),
                   help="training seeds for the clean baselines (RUN-01, RUN-01-S2, ...). Default 1..6")
    p.add_argument("--data_root", help="override data_root for every run (e.g. the Drive mount on Colab)")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--max_runs", type=int, help="stop after this many runs were executed (not counting skips)")
    p.add_argument("--order", choices=["seed", "tracker"], default="seed")
    p.add_argument("--stop_on_error", action="store_true", help="abort the queue when a run fails (default: continue)")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args(argv)

    runs = select_runs(all_runs(tuple(args.baseline_seeds)), models=args.models, seeds=args.seeds,
                       families=args.families, variants=args.variants, run_ids=args.only)
    if args.order == "seed":
        runs = seed_major(runs)
    results_dir = Path(args.results_dir)
    data_roots = {m[0]: Path(args.data_root or load_config(REPO_ROOT / m[2])["data_root"]) for m in MODELS}

    todo, done, missing = [], [], []
    for r in runs:
        if (results_dir / r.run_id / "metrics.json").exists():
            done.append(r)
        elif not (resolve_train_dir(data_roots[r.model], r.train_dir) / "train_batch").exists():
            missing.append(r)
        else:
            todo.append(r)
    print(f"selected {len(runs)} runs: {len(done)} done, {len(missing)} missing data, {len(todo)} to run  "
          f"(results -> {results_dir}/)")
    for r in missing:
        print(f"  MISSING {r.run_id:<10} {r.label:<40} needs data_root/{r.train_dir}")
    if args.dry_run:
        for r in todo:
            print(f"  TODO    {r.run_id:<10} seed={r.seed} {r.label}")
        return 0

    results_dir.mkdir(parents=True, exist_ok=True)
    status_path = results_dir / "queue_status.csv"

    def record(r, status, seconds, detail=""):
        new = not status_path.exists()
        with open(status_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=STATUS_COLUMNS)
            if new:
                w.writeheader()
            w.writerow({"timestamp": now_iso(), "run_id": r.run_id, "model": r.model, "dataset_id": r.dataset_id or "",
                        "variant": r.variant or "clean", "seed": r.seed, "status": status,
                        "seconds": round(seconds), "detail": detail})

    for r in missing:
        record(r, "missing", 0, f"no {r.train_dir}/train_batch under data_root")

    durations = {m[0]: [] for m in MODELS}
    executed, failed = 0, 0
    try:
        for i, r in enumerate(todo, 1):
            if args.max_runs is not None and executed >= args.max_runs:
                print(f"--max_runs {args.max_runs} reached, stopping")
                break
            remaining = todo[i - 1:]
            eta_s = sum((sum(durations[x.model]) / len(durations[x.model])) if durations[x.model] else 0 for x in remaining)
            eta_txt = f"~{eta_s / 3600:.1f} h left" if eta_s else "ETA after the first run of each model"
            print(f"\n=== [{i}/{len(todo)}] {r.run_id}  {r.label}  seed={r.seed}  ({eta_txt}) ===", flush=True)
            cmd = [sys.executable, str(RUN_SCRIPT), "--config", r.config, "--run_id", r.run_id, "--seed", str(r.seed),
                   "--results_dir", str(results_dir), "--label", r.label, "--overwrite"]
            if r.dataset_id:
                cmd += ["--dataset_id", r.dataset_id, "--variant", r.variant]
            if args.data_root:
                cmd += ["--data_root", args.data_root]
            t0 = time.time()
            rc = subprocess.call(cmd, cwd=REPO_ROOT)
            secs = time.time() - t0
            executed += 1
            if rc == 0 and (results_dir / r.run_id / "metrics.json").exists():
                durations[r.model].append(secs)
                record(r, "done", secs)
                print(f"=== {r.run_id} done in {secs / 60:.1f} min")
            else:
                failed += 1
                record(r, "failed", secs, f"exit code {rc}")
                print(f"=== {r.run_id} FAILED (exit {rc}); see {results_dir / r.run_id / 'log.txt'}")
                if args.stop_on_error:
                    break
    except KeyboardInterrupt:
        print("\ninterrupted; re-run the same command to continue where it stopped")
        return 130
    print(f"\nqueue finished: {executed} executed ({failed} failed), {len(done)} were already done, "
          f"{len(missing)} missing data. Status log: {status_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
