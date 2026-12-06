#!/usr/bin/env python
"""Summaries and figures from results/results.csv (the Analyze step).

  python scripts/analyze_results.py                                  # reads results/results.csv
  python scripts/analyze_results.py --results_csv /content/drive/MyDrive/cs412-results/results.csv
  python scripts/analyze_results.py --seeds 1                        # restrict to some seeds

Every run ID is mapped back to (model, dataset, variant, seed) through src/runs.py, so nothing here is typed
by hand. With several seeds per cell the tables and error bars show mean +- std over seeds.

Writes next to the CSV (or to --out):
  summary_by_condition.csv   per model x corruption: test accuracy of corrupted / cleaned / random, deltas
  summary_cleaners.csv       per dataset: rows removed, corrupted rows removed, precision, recall of the cleaner
  figures/fig_results_test_acc.*          grouped bars, clean baseline as dashed line
  figures/fig_results_cleaning_effect.*   cleaned - corrupted and cleaned - random, per condition
  figures/fig_results_cleaner_quality.*   precision / recall of Cleanlab and Isolation Forest
and prints the two tables as markdown (paste into the report).
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.batches import parse_dataset_id  # noqa: E402
from src.runs import MODELS, all_runs  # noqa: E402

CONDITIONS = ["LN-10", "LN-30", "SVHN-10", "SVHN-30"]
CONDITION_LABEL = {"LN-10": "label noise 10%", "LN-30": "label noise 30%",
                   "SVHN-10": "SVHN images 10%", "SVHN-30": "SVHN images 30%"}
TICK_LABEL = {"LN-10": "label noise\n10%", "LN-30": "label noise\n30%",
              "SVHN-10": "SVHN images\n10%", "SVHN-30": "SVHN images\n30%"}
VARIANTS = ["corrupted", "cleaned", "random"]
VARIANT_LABEL = {"corrupted": "corrupted (no cleaning)", "cleaned": "cleaned", "random": "random removal (control)"}
CLEANER = {"LN": "Cleanlab", "SVHN": "Isolation Forest"}
MODEL_LABEL = {m[0]: m[1] for m in MODELS}

# colours (same system as plot_tuning.py): grey = untreated, blue = cleaned, orange = random control
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
COLOR = {"corrupted": "#8a8984", "cleaned": "#2a78d6", "random": "#eb6834"}


# ---- loading ---------------------------------------------------------------------------------
def load_rows(results_csv: Path, seeds=None) -> list[dict]:
    specs = {r.run_id: r for r in all_runs()}
    rows, skipped = [], []
    with open(results_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            spec = specs.get(r["run_id"])
            if spec is None or r.get("test_acc") in (None, "", "None"):
                skipped.append(r["run_id"])
                continue
            seed = int(r["train_seed"])
            if seeds and seed not in seeds:
                continue
            fam, rate = ("clean", None) if spec.dataset_id is None else parse_dataset_id(spec.dataset_id)[:2]
            rows.append({
                "run_id": r["run_id"], "model": spec.model, "dataset_id": spec.dataset_id,
                "condition": "clean" if spec.dataset_id is None else f"{fam}-{rate}",
                "family": fam, "variant": spec.variant or "clean", "seed": seed,
                "train_size": int(r["train_size"]), "n_corrupted": int(r["n_corrupted_in_train"]),
                "val_acc": float(r["val_acc_final"]), "val_best": float(r["val_acc_best"]),
                "best_epoch": int(r["best_epoch"]), "test_acc": float(r["test_acc"]),
            })
    if skipped:
        print(f"skipped {len(skipped)} rows without a tracker run ID or test accuracy: {', '.join(skipped[:8])}"
              + (" ..." if len(skipped) > 8 else ""))
    return rows


# two-sided 97.5 % quantile of Student's t, by degrees of freedom (n - 1); enough for up to 10 seeds
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def agg(values):
    """mean, sample std over seeds (what the tables show as ±; ddof = 1, same as Excel's STDEV) and a 95 %
    t-interval half-width of the mean (ci95 = t_{0.975, n-1} * std / sqrt(n)); ci95 is None with one value."""
    values = list(values)
    if not values:
        return None
    n = len(values)
    out = {"mean": mean(values), "std": stdev(values) if n > 1 else 0.0, "n": n, "ci95": None}
    if n > 1:
        out["ci95"] = T975.get(n - 1, 1.96) * out["std"] / n ** 0.5
    return out


def fmt_ci(a, pct=True):
    """'+2.78 ± 0.31 [CI95 +2.01, +3.55]' for a paired difference; falls back to fmt() without a CI."""
    if a is None:
        return "-"
    k = 100 if pct else 1
    s = f"{a['mean'] * k:+.2f}"
    if a["n"] > 1:
        s += f" ± {a['std'] * k:.2f}"
    if a.get("ci95") is not None:
        lo, hi = (a["mean"] - a["ci95"]) * k, (a["mean"] + a["ci95"]) * k
        s += f" [{lo:+.2f}, {hi:+.2f}]"
    return s


def fmt(a, pct=True, show_n=False):
    if a is None:
        return "-"
    s = f"{a['mean'] * 100:.2f}" if pct else f"{a['mean']:.2f}"
    if a["n"] > 1:
        s += f" ± {a['std'] * 100:.2f}" if pct else f" ± {a['std']:.2f}"
    if show_n:
        s += f" (n={a['n']})"
    return s


# ---- tables ------------------------------------------------------------------------------------
def condition_table(rows):
    """One record per (model, condition) with aggregated test accuracy per variant and the deltas."""
    cells = defaultdict(list)
    for r in rows:
        cells[(r["model"], r["condition"], r["variant"])].append(r)
    out = []
    for model, model_label, _, _ in MODELS:
        clean = agg(r["test_acc"] for r in cells.get((model, "clean", "clean"), []))
        for cond in CONDITIONS:
            v = {var: agg(r["test_acc"] for r in cells.get((model, cond, var), [])) for var in VARIANTS}
            if all(x is None for x in v.values()):
                continue
            # paired deltas per seed (cleaned - corrupted, cleaned - random), then aggregated
            by_seed = defaultdict(dict)
            for var in VARIANTS:
                for r in cells.get((model, cond, var), []):
                    by_seed[r["seed"]][var] = r["test_acc"]
            d_clean = agg(s["cleaned"] - s["corrupted"] for s in by_seed.values() if "cleaned" in s and "corrupted" in s)
            d_rand = agg(s["cleaned"] - s["random"] for s in by_seed.values() if "cleaned" in s and "random" in s)
            damage = None
            if clean and v["corrupted"]:
                damage = {"mean": v["corrupted"]["mean"] - clean["mean"], "std": 0.0, "n": 1}
            # fraction of the lost accuracy recovered, per seed (paired with that seed's clean baseline), then averaged;
            # negative = cleaning hurt
            clean_by_seed = {r["seed"]: r["test_acc"] for r in cells.get((model, "clean", "clean"), [])}
            fracs = [(s["cleaned"] - s["corrupted"]) / (clean_by_seed[k] - s["corrupted"])
                     for k, s in by_seed.items()
                     if "cleaned" in s and "corrupted" in s and k in clean_by_seed and clean_by_seed[k] > s["corrupted"]]
            recovered = mean(fracs) if fracs else None
            out.append({"model": model, "model_label": model_label, "condition": cond, "clean": clean,
                        "corrupted": v["corrupted"], "cleaned": v["cleaned"], "random": v["random"],
                        "damage": damage, "d_clean": d_clean, "d_rand": d_rand, "recovered": recovered})
    return out


def cleaner_table(rows):
    """Per dataset (seed-specific), how good was the cleaner: rows removed, corrupted removed, precision, recall.
    Taken from the first model that has the three variants; the data is the same for both models."""
    by = defaultdict(dict)
    for r in rows:
        if r["dataset_id"]:
            by[(r["dataset_id"], r["model"])][r["variant"]] = r
    out, seen = [], set()
    for (dataset_id, model), v in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        if dataset_id in seen or not {"corrupted", "cleaned"} <= set(v):
            continue
        seen.add(dataset_id)
        c, k = v["corrupted"], v["cleaned"]
        removed = c["train_size"] - k["train_size"]
        corrupted_removed = c["n_corrupted"] - k["n_corrupted"]
        rec = {"dataset_id": dataset_id, "cleaner": CLEANER[parse_dataset_id(dataset_id)[0]],
               "train_size": c["train_size"], "n_corrupted": c["n_corrupted"], "removed": removed,
               "corrupted_removed": corrupted_removed, "clean_removed": removed - corrupted_removed,
               "precision": corrupted_removed / removed if removed else float("nan"),
               "recall": corrupted_removed / c["n_corrupted"] if c["n_corrupted"] else float("nan"),
               "corrupted_left": k["n_corrupted"],
               "corrupted_left_random": v["random"]["n_corrupted"] if "random" in v else None}
        out.append(rec)
    return out


def print_markdown(cond_rows, cleaner_rows, n_seeds_txt):
    print(f"\n### Test accuracy (%) of the final-epoch model, {n_seeds_txt}\n")
    for model, model_label, _, _ in MODELS:
        rs = [r for r in cond_rows if r["model"] == model]
        if not rs:
            continue
        clean = rs[0]["clean"]
        print(f"**{model_label}** — clean baseline {fmt(clean)}\n")
        print("| corruption | corrupted | cleaned | random removal | corrupted − clean | cleaned − corrupted [95% CI] | cleaned − random [95% CI] | damage recovered |")
        print("|---|---|---|---|---|---|---|---|")
        for r in rs:
            rec = "-" if r["recovered"] is None else f"{r['recovered'] * 100:+.0f}%"
            print(f"| {CONDITION_LABEL[r['condition']]} | {fmt(r['corrupted'])} | {fmt(r['cleaned'])} | {fmt(r['random'])} | "
                  f"{fmt(r['damage']):>6} | {fmt_ci(r['d_clean'])} | {fmt_ci(r['d_rand'])} | {rec} |")
        print()
    print("Paired differences are per seed (same dataset seed), ± = sample std over seeds, [..] = 95 % t-interval of the mean. "
          "A positive cleaned − random only shows the cleaner picked better rows than chance; cleaning helped only if "
          "cleaned − corrupted is positive. Negative 'damage recovered' = cleaning made things worse.\n")
    print("### Cleaner quality (what the cleaner removed from the corrupted training set)\n")
    print("| dataset | cleaner | corrupted rows | rows removed | corrupted removed | clean removed | precision | recall | corrupted left (cleaned / random) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in cleaner_rows:
        print(f"| {r['dataset_id']} | {r['cleaner']} | {r['n_corrupted']:,} / {r['train_size']:,} | {r['removed']:,} | "
              f"{r['corrupted_removed']:,} | {r['clean_removed']:,} | {r['precision'] * 100:.1f}% | {r['recall'] * 100:.1f}% | "
              f"{r['corrupted_left']:,} / {r['corrupted_left_random'] if r['corrupted_left_random'] is not None else '-'} |")
    print()


def write_csvs(cond_rows, cleaner_rows, out_dir: Path):
    with open(out_dir / "summary_by_condition.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "condition", "n_seeds", "clean_mean", "clean_std", "corrupted_mean", "corrupted_std",
                    "cleaned_mean", "cleaned_std", "random_mean", "random_std", "corrupted_minus_clean",
                    "cleaned_minus_corrupted_mean", "cleaned_minus_corrupted_std", "cleaned_minus_corrupted_ci95",
                    "cleaned_minus_random_mean", "cleaned_minus_random_std", "cleaned_minus_random_ci95",
                    "damage_recovered_frac"])
        for r in cond_rows:
            g = lambda a, k: "" if a is None or a.get(k) is None else f"{a[k]:.4f}"  # noqa: E731
            w.writerow([r["model"], r["condition"], r["cleaned"]["n"] if r["cleaned"] else 0,
                        g(r["clean"], "mean"), g(r["clean"], "std"), g(r["corrupted"], "mean"), g(r["corrupted"], "std"),
                        g(r["cleaned"], "mean"), g(r["cleaned"], "std"), g(r["random"], "mean"), g(r["random"], "std"),
                        g(r["damage"], "mean"), g(r["d_clean"], "mean"), g(r["d_clean"], "std"), g(r["d_clean"], "ci95"),
                        g(r["d_rand"], "mean"), g(r["d_rand"], "std"), g(r["d_rand"], "ci95"),
                        "" if r["recovered"] is None else f"{r['recovered']:.4f}"])
    with open(out_dir / "summary_cleaners.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cleaner_rows[0].keys()) if cleaner_rows else ["dataset_id"])
        w.writeheader()
        for r in cleaner_rows:
            w.writerow(r)


# ---- figures -----------------------------------------------------------------------------------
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


def fig_test_acc(plt, cond_rows, out, subtitle):
    models = [m for m in MODELS if any(r["model"] == m[0] for r in cond_rows)]
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 3.8), sharey=True, layout="constrained", squeeze=False)
    width = 0.26
    lo, hi = 100.0, 0.0        # shared y-range over both panels
    for ax, (model, model_label, _, _) in zip(axes[0], models):
        rs = {r["condition"]: r for r in cond_rows if r["model"] == model}
        conds = [c for c in CONDITIONS if c in rs]
        x = np.arange(len(conds))
        for j, var in enumerate(VARIANTS):
            vals = [rs[c][var]["mean"] * 100 if rs[c][var] else np.nan for c in conds]
            errs = [rs[c][var]["std"] * 100 if rs[c][var] and rs[c][var]["n"] > 1 else 0 for c in conds]
            pos = x + (j - 1) * width
            ax.bar(pos, vals, width - 0.03, color=COLOR[var], label=VARIANT_LABEL[var],
                   yerr=errs if any(errs) else None, error_kw={"ecolor": INK, "capsize": 2, "lw": 1})
            for p, v, e in zip(pos, vals, errs):
                if not np.isnan(v):
                    ax.text(p, v + e + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK,
                            bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.8}, zorder=4)
                    lo, hi = min(lo, v - e), max(hi, v + e)
        clean = rs[conds[0]]["clean"] if conds else None
        if clean:
            ax.axhline(clean["mean"] * 100, color=INK, lw=1.2, ls=(0, (4, 3)), zorder=3)
            ax.text(-0.45, clean["mean"] * 100 + 0.15, f"clean baseline {clean['mean'] * 100:.2f}",
                    ha="left", va="bottom", fontsize=8.5, color=INK)
            hi = max(hi, clean["mean"] * 100)
        ax.set_xticks(x, [TICK_LABEL[c] for c in conds], fontsize=9)
        ax.set_title(model_label, fontsize=11, loc="left", color=INK, pad=8)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
    axes[0][0].set_ylim(np.floor(lo) - 1, np.ceil(hi) + 1.2)
    axes[0][0].set_ylabel("test accuracy (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Test accuracy after training on corrupted, cleaned and randomly-thinned data\n" + subtitle,
                 fontsize=10, color=INK, x=0.01, ha="left")
    save(fig, out, "fig_results_test_acc")


def fig_cleaning_effect(plt, cond_rows, out, subtitle):
    models = [m for m in MODELS if any(r["model"] == m[0] for r in cond_rows)]
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 3.4), sharey=True, layout="constrained", squeeze=False)
    width = 0.34
    for ax, (model, model_label, _, _) in zip(axes[0], models):
        rs = {r["condition"]: r for r in cond_rows if r["model"] == model}
        conds = [c for c in CONDITIONS if c in rs]
        x = np.arange(len(conds))
        for j, (key, label, color) in enumerate([("d_clean", "cleaned − corrupted", COLOR["cleaned"]),
                                                 ("d_rand", "cleaned − random removal", COLOR["random"])]):
            vals = [rs[c][key]["mean"] * 100 if rs[c][key] else np.nan for c in conds]
            errs = [rs[c][key]["ci95"] * 100 if rs[c][key] and rs[c][key].get("ci95") else 0 for c in conds]
            pos = x + (j - 0.5) * width
            ax.bar(pos, vals, width - 0.04, color=color, label=label,
                   yerr=errs if any(errs) else None, error_kw={"ecolor": INK, "capsize": 2, "lw": 1})
            for p, v, e in zip(pos, vals, errs):
                if not np.isnan(v):
                    v1 = round(v, 1) + 0.0
                    ax.text(p, v + (e + 0.12 if v >= 0 else -(e + 0.12)), f"{v1:+.1f}" if v1 else "0.0", ha="center",
                            va="bottom" if v >= 0 else "top", fontsize=8, color=INK)
        ax.axhline(0, color=INK, lw=1)
        ax.set_xticks(x, [TICK_LABEL[c] for c in conds], fontsize=9)
        ax.set_title(model_label, fontsize=11, loc="left", color=INK, pad=8)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
        ax.margins(y=0.25)
    axes[0][0].set_ylabel("Δ test accuracy (points)")
    axes[0][0].legend(loc="upper right", frameon=False, fontsize=8.5)
    fig.suptitle("Effect of cleaning, paired per seed; error bars = 95 % t-interval of the mean. "
                 "Cleaning helped only where the left bar is above zero\n" + subtitle, fontsize=10, color=INK, x=0.01, ha="left")
    save(fig, out, "fig_results_cleaning_effect")


def fig_cleaner_quality(plt, cleaner_rows, out):
    if not cleaner_rows:
        return
    # average over seeds per condition
    by = defaultdict(list)
    for r in cleaner_rows:
        fam, rate, _ = parse_dataset_id(r["dataset_id"])
        by[f"{fam}-{rate}"].append(r)
    conds = [c for c in CONDITIONS if c in by]
    prec = [mean(r["precision"] for r in by[c]) * 100 for c in conds]
    rec = [mean(r["recall"] for r in by[c]) * 100 for c in conds]
    fig, ax = plt.subplots(figsize=(6.2, 3.2), layout="constrained")
    x = np.arange(len(conds))
    w = 0.34
    ax.bar(x - w / 2, prec, w - 0.04, color="#2a78d6", label="precision (removed rows that were corrupted)")
    ax.bar(x + w / 2, rec, w - 0.04, color="#9ec5f4", label="recall (corrupted rows that were removed)")
    for p, v in zip(list(x - w / 2) + list(x + w / 2), prec + rec):
        ax.text(p, v + 1, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x, [f"{TICK_LABEL[c]}\n({CLEANER[c.split('-')[0]]})" for c in conds], fontsize=9)
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("% of rows")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.set_title("How well each cleaner found the corrupted training rows\n"
                 "ground truth = corruption metadata; Isolation Forest removes exactly the contamination fraction, so precision = recall",
                 fontsize=10, loc="left", color=INK, pad=8)
    save(fig, out, "fig_results_cleaner_quality")


# ---- main --------------------------------------------------------------------------------------
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_csv", default=str(REPO_ROOT / "results" / "results.csv"))
    p.add_argument("--out", help="folder for the summaries (figures go to <out>/figures); default: next to the CSV")
    p.add_argument("--seeds", type=int, nargs="+", help="restrict to these training seeds")
    p.add_argument("--no_figures", action="store_true")
    a = p.parse_args(argv)

    results_csv = Path(a.results_csv)
    out_dir = Path(a.out) if a.out else results_csv.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(results_csv, set(a.seeds) if a.seeds else None)
    if not rows:
        print("no usable rows")
        return 1
    seeds = sorted({r["seed"] for r in rows})
    n_seeds_txt = f"seed {seeds[0]}" if len(seeds) == 1 else f"mean ± std over {len(seeds)} seeds"
    print(f"{len(rows)} runs, seeds {seeds}, models {sorted({r['model'] for r in rows})}")

    cond_rows = condition_table(rows)
    cleaner_rows = cleaner_table(rows)
    print_markdown(cond_rows, cleaner_rows, n_seeds_txt)
    write_csvs(cond_rows, cleaner_rows, out_dir)
    print(f"wrote {out_dir / 'summary_by_condition.csv'} and {out_dir / 'summary_cleaners.csv'}")

    if not a.no_figures:
        plt = setup_matplotlib()
        fig_dir = out_dir / "figures"
        fig_dir.mkdir(exist_ok=True)
        subtitle = (f"final-epoch model, fixed budget per model, {n_seeds_txt}; cleaned = Cleanlab (label noise) / "
                    "Isolation Forest (SVHN);\nrandom removal = the same number of rows removed at random (control)")
        fig_test_acc(plt, cond_rows, fig_dir, subtitle)
        fig_cleaning_effect(plt, cond_rows, fig_dir, subtitle)
        fig_cleaner_quality(plt, cleaner_rows, fig_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
