#!/usr/bin/env python
"""Figures for the hyper-parameter tuning section of the report.

  python scripts/plot_tuning.py                                   # reads results_tuning/, writes results_tuning/figures/
  python scripts/plot_tuning.py --results_dir /content/drive/MyDrive/cs412-results/tuning --out figures

Inputs (written by scripts/tune.py):
  <results_dir>/summary_<model>.csv            ranked grid, one row per (lr, weight_decay)
  <results_dir>/<run_id>/history.json          per-epoch curves (only needed for the convergence figure)

Outputs (PNG at 200 dpi + PDF, ready to drop into the report):
  fig_tuning_grid.*          lr x weight-decay heat-map per model, chosen cell outlined
  fig_tuning_ranked.*        all runs ranked by final-epoch validation accuracy
  fig_tuning_convergence.*   train / validation curves of the chosen configuration per model

The "chosen" configuration is simply the top row of each summary (highest final-epoch validation
accuracy). Nothing here looks at the test set.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

MODELS = {  # key -> label used in the figures
    "custom_cnn": "Custom CNN (1.15M params)",
    "resnet18": "ResNet-18 (11.2M params)",
}

# colours: light surface, dark ink, one blue ramp for magnitude, orange only for "the chosen one"
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
BLUE, ORANGE = "#2a78d6", "#eb6834"


def read_summary(path: Path) -> list[dict]:
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            r["lr"] = float(r["lr"])
            r["weight_decay"] = float(r["weight_decay"])
            r["val_acc_final"] = float(r["val_acc_final"])
            r["val_acc_best"] = float(r["val_acc_best"])
            r["best_epoch"] = int(r["best_epoch"])
            rows.append(r)
    rows.sort(key=lambda r: r["val_acc_final"], reverse=True)
    return rows


def read_history(results_dir: Path, run_id: str) -> list[dict] | None:
    p = results_dir / run_id / "history.json"
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.edgecolor": "#d8d7d2", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    })
    return plt


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.15)
    print(f"wrote {out / name}.png / .pdf")


def fig_grid(plt, summaries: dict, out: Path, fixed: str):
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
    fig, axes = plt.subplots(1, len(summaries), figsize=(5 * len(summaries), 3.9), layout="constrained", squeeze=False)
    for ax, (key, rows) in zip(axes[0], summaries.items()):
        lrs = sorted({r["lr"] for r in rows})
        wds = sorted({r["weight_decay"] for r in rows})
        M = np.full((len(wds), len(lrs)), np.nan)
        for r in rows:
            M[wds.index(r["weight_decay"]), lrs.index(r["lr"])] = r["val_acc_final"] * 100
        vmin, vmax = np.nanmin(M) - 0.3, np.nanmax(M) + 0.3
        ax.imshow(M, cmap=cmap, norm=Normalize(vmin, vmax), aspect="auto")
        best = np.unravel_index(np.nanargmax(M), M.shape)
        for i in range(len(wds)):
            for j in range(len(lrs)):
                v = M[i, j]
                if np.isnan(v):
                    continue
                dark = (v - vmin) / (vmax - vmin) > 0.55
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=12,
                        fontweight="bold" if (i, j) == best else "normal", color="#ffffff" if dark else INK)
        ax.set_xticks(np.arange(-0.5, len(lrs), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(wds), 1), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=3)
        ax.tick_params(which="minor", length=0)
        ax.add_patch(plt.Rectangle((best[1] - 0.45, best[0] - 0.45), 0.9, 0.9, fill=False, edgecolor=ORANGE, lw=2.5, zorder=5))
        ax.set_xticks(range(len(lrs)), [f"{v:g}" for v in lrs])
        ax.set_yticks(range(len(wds)), [f"{v:g}" for v in wds])
        ax.set_xlabel("learning rate")
        ax.set_ylabel("weight decay")
        top = rows[0]
        ax.set_title(f"{MODELS.get(key, key)}\nchosen: lr = {top['lr']:g}, weight decay = {top['weight_decay']:g}"
                     f"  ({top['val_acc_final'] * 100:.2f}%)", fontsize=10.5, color=INK, loc="left", pad=8)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("Hyper-parameter grid search: final-epoch validation accuracy (%) on the clean CIFAR-10 split\n"
                 f"fixed: {fixed}; test set never evaluated", fontsize=10, color=INK, x=0.01, ha="left")
    save(fig, out, "fig_tuning_grid")


def fig_ranked(plt, summaries: dict, out: Path):
    n_runs = sum(len(r) for r in summaries.values())
    fig, axes = plt.subplots(1, len(summaries), figsize=(5 * len(summaries), 3.5), layout="constrained", squeeze=False)
    for ax, (key, rows) in zip(axes[0], summaries.items()):
        labels = [f"lr {r['lr']:g} / wd {r['weight_decay']:g}" for r in rows]
        vals = [r["val_acc_final"] * 100 for r in rows]
        bests = [r["val_acc_best"] * 100 for r in rows]
        y = np.arange(len(rows))
        ax.barh(y, vals, color=[ORANGE if i == 0 else BLUE for i in range(len(rows))], height=0.62)
        ax.scatter(bests, y, marker="|", s=140, color=INK, zorder=3)
        ax.set_xlim(min(vals) - 1.0, max(bests) + 0.9)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        for yi, v, b in zip(y, vals, bests):
            ax.text(max(v, b) + 0.06, yi, f"{v:.2f}", va="center", fontsize=9, color=INK)
        ax.set_xlabel("validation accuracy (%), final epoch")
        ax.set_title(MODELS.get(key, key), fontsize=11, loc="left", color=INK, pad=8)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle(f"All {n_runs} tuning runs ranked by final-epoch validation accuracy\n"
                 "orange = frozen configuration; black tick = best validation accuracy reached during the run",
                 fontsize=10, color=INK, x=0.01, ha="left")
    save(fig, out, "fig_tuning_ranked")


def fig_convergence(plt, summaries: dict, histories: dict, out: Path):
    keys = [k for k in summaries if histories.get(k)]
    if not keys:
        print("no history.json found for the chosen runs; skipping fig_tuning_convergence")
        return
    fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 3.5), sharey=True, layout="constrained", squeeze=False)
    for ax, key in zip(axes[0], keys):
        h, top = histories[key], summaries[key][0]
        ep = [x["epoch"] for x in h]
        ax.plot(ep, [x["train_acc"] * 100 for x in h], color=MUTED, lw=2, label="train accuracy")
        ax.plot(ep, [x["val_acc"] * 100 for x in h], color=BLUE, lw=2.2, label="validation accuracy")
        last, vb = h[-1], max(h, key=lambda x: x["val_acc"])
        ax.scatter([last["epoch"]], [last["val_acc"] * 100], s=50, color=BLUE, zorder=3, clip_on=False)
        ax.annotate(f"epoch {last['epoch']}: {last['val_acc'] * 100:.2f}%\n(best {vb['val_acc'] * 100:.2f}% @ epoch {vb['epoch']})",
                    (last["epoch"], last["val_acc"] * 100), xytext=(-8, -36), textcoords="offset points",
                    ha="right", fontsize=9, color=INK2)
        ax.set_title(f"{MODELS.get(key, key).split(' (')[0]}  -  lr {top['lr']:g}, wd {top['weight_decay']:g}",
                     fontsize=11, loc="left", color=INK, pad=8)
        ax.set_xlabel("epoch")
        ax.set_xlim(1, last["epoch"])
        ax.set_ylim(40, 101)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0][0].set_ylabel("accuracy (%)")
    axes[0][0].legend(loc="lower right", frameon=False, fontsize=9)
    n_ep = histories[keys[0]][-1]["epoch"]
    fig.suptitle(f"Training curves of the chosen configurations under the fixed {n_ep}-epoch cosine budget (clean split, seed 1)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    save(fig, out, "fig_tuning_convergence")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default=str(REPO_ROOT / "results_tuning"), help="folder with summary_<model>.csv")
    p.add_argument("--out", help="output folder (default: <results_dir>/figures)")
    p.add_argument("--models", nargs="+", default=list(MODELS), help="which summary files to use")
    p.add_argument("--fixed", default="SGD + Nesterov momentum 0.9, cosine LR schedule, batch 128, crop/flip augmentation, 30 epochs, seed 1",
                   help="text describing what was held fixed (printed in the grid figure subtitle)")
    a = p.parse_args(argv)

    results_dir = Path(a.results_dir)
    out = Path(a.out) if a.out else results_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)

    summaries = {}
    for m in a.models:
        f = results_dir / f"summary_{m}.csv"
        if not f.exists():
            print(f"missing {f} - skipping {m}")
            continue
        summaries[m] = read_summary(f)
    if not summaries:
        print("no summary files found; run scripts/tune.py first")
        return 1

    for m, rows in summaries.items():
        top = rows[0]
        print(f"{m}: chosen lr={top['lr']:g} weight_decay={top['weight_decay']:g} "
              f"val_acc_final={top['val_acc_final']:.4f} (best {top['val_acc_best']:.4f} @ epoch {top['best_epoch']})")

    plt = setup_matplotlib()
    fig_grid(plt, summaries, out, a.fixed)
    fig_ranked(plt, summaries, out)
    histories = {m: read_history(results_dir, rows[0]["run_id"]) for m, rows in summaries.items()}
    fig_convergence(plt, summaries, histories, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
