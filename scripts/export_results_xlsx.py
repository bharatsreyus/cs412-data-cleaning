#!/usr/bin/env python
"""Export results/results.csv as a spreadsheet for the team (raw runs + live summary formulas).

  python scripts/export_results_xlsx.py                               # results/results.csv -> results/results_summary.xlsx
  python scripts/export_results_xlsx.py --results_csv /content/drive/MyDrive/cs412-results/results.csv --out runs.xlsx

Sheets
  README    what is where, run-ID scheme, seed mapping
  runs      one row per run, measured values only (test accuracy etc. are fractions formatted as %)
  paired    one row per (model, corruption, seed): clean / corrupted / cleaned / random test accuracy looked up
            from `runs`, and the paired differences  -- all formulas, so they update if `runs` is edited
  summary   per (model, corruption): n seeds, mean, sample std and 95 % t-interval of every column of `paired`
  cleaners  per dataset: rows removed, corrupted rows removed, precision, recall of the cleaner (formulas)

Only `runs` holds numbers; everything else is computed in the workbook (Excel / Google Sheets / LibreOffice).
"""
from __future__ import annotations

import argparse
import csv
import sys
from datetime import date
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.batches import ALL_DATASET_IDS, ALL_SEED_TAGS, parse_dataset_id  # noqa: E402
from src.runs import EXTRA_BASE, MODELS, all_runs  # noqa: E402

FONT = "Arial"
CONDITIONS = ["LN-10", "LN-30", "SVHN-10", "SVHN-30"]
CONDITION_LABEL = {"LN-10": "label noise 10%", "LN-30": "label noise 30%",
                   "SVHN-10": "SVHN images 10%", "SVHN-30": "SVHN images 30%"}
CLEANER = {"LN": "Cleanlab", "SVHN": "Isolation Forest"}
PCT = "0.00%"

RUN_COLUMNS = [  # (header, key or callable, number format)
    ("run_id", "run_id", None), ("model", "model", None), ("model_label", "model_label", None),
    ("family", "family", None), ("condition", "condition", None), ("variant", "variant", None),
    ("dataset_id", "dataset_id", None), ("seed", "seed", "0"), ("drive_seed", "drive_seed", "0"),
    ("train_size", "train_size", "#,##0"), ("n_corrupted_in_train", "n_corrupted", "#,##0"),
    ("val_acc_final", "val_acc", PCT), ("val_acc_best", "val_best", PCT), ("best_epoch", "best_epoch", "0"),
    ("test_acc", "test_acc", PCT), ("runtime_min", "runtime_min", "0.0"), ("git_commit", "git_commit", None),
    ("device", "device", None), ("timestamp", "timestamp", None), ("train_dir", "train_dir", None),
]


def load_rows(results_csv: Path):
    specs = {r.run_id: r for r in all_runs()}
    labels = {m[0]: m[1] for m in MODELS}
    rows, skipped = [], []
    with open(results_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            spec = specs.get(r["run_id"])
            if spec is None or r.get("test_acc") in (None, "", "None"):
                skipped.append(r["run_id"])
                continue
            if spec.dataset_id is None:
                fam, cond, drive_seed = "clean", "clean", None
            else:
                fam, rate, _ = parse_dataset_id(spec.dataset_id)
                cond, drive_seed = f"{fam}-{rate}", int(r["train_seed"]) - 1
            rows.append({
                "run_id": r["run_id"], "model": spec.model, "model_label": labels[spec.model], "family": fam,
                "condition": cond, "variant": spec.variant or "clean", "dataset_id": spec.dataset_id or "",
                "seed": int(r["train_seed"]), "drive_seed": drive_seed, "train_size": int(r["train_size"]),
                "n_corrupted": int(r["n_corrupted_in_train"]), "val_acc": float(r["val_acc_final"]),
                "val_best": float(r["val_acc_best"]), "best_epoch": int(r["best_epoch"]),
                "test_acc": float(r["test_acc"]), "runtime_min": round(float(r["runtime_s"]) / 60, 2),
                "git_commit": r["git_commit"], "device": r.get("device", ""), "timestamp": r["timestamp"],
                "train_dir": r["train_dir"],
            })
    if skipped:
        print(f"skipped {len(skipped)} rows without a run ID in src/runs.py or without test accuracy: {skipped[:6]}")
    rows.sort(key=lambda x: (x["model"], CONDITIONS.index(x["condition"]) if x["condition"] in CONDITIONS else -1,
                             x["seed"], x["variant"]))
    return rows


def style_header(ws, row=1):
    for c in ws[row]:
        c.font = Font(name=FONT, bold=True)
        c.fill = PatternFill("solid", fgColor="DDE6F2")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def autosize(ws, min_w=8, max_w=48):
    widths = {}
    for row in ws.iter_rows():
        for c in row:
            if c.value is None:
                continue
            n = len(str(c.value)) if not str(c.value).startswith("=") else 10
            widths[c.column_letter] = max(widths.get(c.column_letter, 0), n)
    for col, w in widths.items():
        ws.column_dimensions[col].width = max(min_w, min(max_w, w + 2))


def set_font(ws):
    for row in ws.iter_rows():
        for c in row:
            if c.font is None or not c.font.bold:
                c.font = Font(name=FONT, bold=False)


# ---- sheets ------------------------------------------------------------------------------------
def write_runs(wb, rows):
    ws = wb.active
    ws.title = "runs"
    ws.append([h for h, _, _ in RUN_COLUMNS])
    for r in rows:
        ws.append([r[k] for _, k, _ in RUN_COLUMNS])
    for j, (_, _, fmt) in enumerate(RUN_COLUMNS, start=1):
        if fmt:
            for i in range(2, len(rows) + 2):
                ws.cell(i, j).number_format = fmt
    ref = f"A1:{get_column_letter(len(RUN_COLUMNS))}{len(rows) + 1}"
    t = Table(displayName="runs", ref=ref)
    t.tableStyleInfo = TableStyleInfo(name="TableStyleLight9", showRowStripes=True)
    ws.add_table(t)
    style_header(ws)
    ws.freeze_panes = "B2"
    return ws, len(rows) + 1


def lookup(col, model, variant, seed, extra=""):
    """SUMIFS over runs!<col> for one run; blank when the run is absent (COUNTIFS != 1), never 0."""
    crit = f'runs!$B:$B,{model},runs!$F:$F,"{variant}",runs!$H:$H,{seed}{extra}'
    return f'IF(COUNTIFS({crit})=1,SUMIFS(runs!${col}:${col},{crit}),"")'


def write_paired(wb, rows):
    ws = wb.create_sheet("paired")
    headers = ["model", "model_label", "condition", "seed", "clean", "corrupted", "cleaned", "random",
               "corrupted_minus_clean", "cleaned_minus_corrupted", "cleaned_minus_random", "damage_recovered_frac"]
    ws.append(headers)
    seeds = sorted({r["seed"] for r in rows})
    labels = {m[0]: m[1] for m in MODELS}
    blocks = {}   # (model, condition) -> (first_row, last_row)
    i = 2
    for model, _, _, _ in MODELS:
        for cond in CONDITIONS:
            first = i
            for seed in seeds:
                cond_crit = f',runs!$E:$E,"{cond}"'
                ws.cell(i, 1, model); ws.cell(i, 2, labels[model]); ws.cell(i, 3, cond); ws.cell(i, 4, seed)
                ws.cell(i, 5, "=" + lookup("O", f"$A{i}", "clean", f"$D{i}"))
                ws.cell(i, 6, "=" + lookup("O", f"$A{i}", "corrupted", f"$D{i}", cond_crit))
                ws.cell(i, 7, "=" + lookup("O", f"$A{i}", "cleaned", f"$D{i}", cond_crit))
                ws.cell(i, 8, "=" + lookup("O", f"$A{i}", "random", f"$D{i}", cond_crit))
                ws.cell(i, 9, f'=IF(OR(E{i}="",F{i}=""),"",F{i}-E{i})')
                ws.cell(i, 10, f'=IF(OR(F{i}="",G{i}=""),"",G{i}-F{i})')
                ws.cell(i, 11, f'=IF(OR(G{i}="",H{i}=""),"",G{i}-H{i})')
                ws.cell(i, 12, f'=IF(OR(I{i}="",J{i}=""),"",IF(I{i}<0,J{i}/(-I{i}),""))')
                for j in range(5, 12):
                    ws.cell(i, j).number_format = PCT
                ws.cell(i, 12).number_format = "0%"
                i += 1
            blocks[(model, cond)] = (first, i - 1)
    style_header(ws)
    ws.freeze_panes = "E2"
    ws.cell(i + 1, 1, "All cells are formulas over the `runs` sheet: SUMIFS on (model, variant, condition, seed); "
                      "blank = that run is not in `runs` yet. Paired = same dataset seed and training seed.").font = Font(name=FONT, italic=True)
    return ws, blocks


def write_summary(wb, blocks):
    ws = wb.create_sheet("summary")
    stats = [("clean", "E"), ("corrupted", "F"), ("cleaned", "G"), ("random", "H"), ("corrupted_minus_clean", "I"),
             ("cleaned_minus_corrupted", "J"), ("cleaned_minus_random", "K")]
    headers = ["model", "condition", "n_seeds"]
    for name, _ in stats:
        headers += [f"{name}_mean", f"{name}_std", f"{name}_ci95"]
    headers += ["damage_recovered_frac_mean"]
    ws.append(headers)
    labels = {m[0]: m[1] for m in MODELS}
    i = 2
    for (model, cond), (a, b) in blocks.items():
        ws.cell(i, 1, labels[model]); ws.cell(i, 2, CONDITION_LABEL[cond])
        ws.cell(i, 3, f"=COUNT(paired!J{a}:J{b})")
        j = 4
        for _, col in stats:
            rng = f"paired!{col}{a}:{col}{b}"
            ws.cell(i, j, f'=IF(COUNT({rng})=0,"",AVERAGE({rng}))')
            ws.cell(i, j + 1, f'=IF(COUNT({rng})<2,"",STDEV({rng}))')
            ws.cell(i, j + 2, f'=IF(COUNT({rng})<2,"",TINV(0.05,COUNT({rng})-1)*STDEV({rng})/SQRT(COUNT({rng})))')
            for k in (j, j + 1, j + 2):
                ws.cell(i, k).number_format = PCT
            j += 3
        rng = f"paired!L{a}:L{b}"
        ws.cell(i, j, f'=IF(COUNT({rng})=0,"",AVERAGE({rng}))')
        ws.cell(i, j).number_format = "0%"
        i += 1
    style_header(ws)
    ws.freeze_panes = "C2"
    notes = [
        "mean / std / ci95 over the seeds present in `paired` (std = sample standard deviation, ci95 = TINV(0.05, n-1) * std / SQRT(n), "
        "the half-width of the 95 % t-interval of the mean).",
        "cleaned_minus_corrupted > 0 means cleaning helped; cleaned_minus_random > 0 only means the cleaner removed better rows "
        "than chance (it can be positive while cleaning still hurts). damage_recovered_frac = (cleaned - corrupted) / (clean - corrupted); "
        "negative = cleaning lowered accuracy below the corrupted set.",
    ]
    for k, n in enumerate(notes):
        ws.cell(i + 1 + k, 1, n).font = Font(name=FONT, italic=True)
    return ws


def write_cleaners(wb, rows):
    ws = wb.create_sheet("cleaners")
    headers = ["dataset_id", "cleaner", "drive_seed", "train_size", "corrupted_rows", "rows_removed", "corrupted_removed",
               "clean_removed", "precision", "recall", "corrupted_left_cleaned", "corrupted_left_random", "retained_frac"]
    ws.append(headers)
    present = {r["dataset_id"] for r in rows if r["dataset_id"]}
    i = 2
    for d in ALL_DATASET_IDS:
        if d not in present:
            continue
        fam, _, seed_no = parse_dataset_id(d)
        ws.cell(i, 1, d); ws.cell(i, 2, CLEANER[fam]); ws.cell(i, 3, seed_no - 1)
        # take the Custom CNN rows (the data is identical for both models)
        base = f'runs!$B:$B,"custom_cnn",runs!$G:$G,$A{i}'

        def pick(col, variant):
            crit = f'{base},runs!$F:$F,"{variant}"'
            return f'IF(COUNTIFS({crit})=1,SUMIFS(runs!${col}:${col},{crit}),"")'

        ws.cell(i, 4, "=" + pick("J", "corrupted"))
        ws.cell(i, 5, "=" + pick("K", "corrupted"))
        ws.cell(i, 6, f'=IF(OR(D{i}="",{pick("J", "cleaned")}=""),"",D{i}-{pick("J", "cleaned")})')
        ws.cell(i, 7, f'=IF(OR(E{i}="",{pick("K", "cleaned")}=""),"",E{i}-{pick("K", "cleaned")})')
        ws.cell(i, 8, f'=IF(OR(F{i}="",G{i}=""),"",F{i}-G{i})')
        ws.cell(i, 9, f'=IF(OR(F{i}="",G{i}=""),"",G{i}/F{i})')
        ws.cell(i, 10, f'=IF(OR(E{i}="",G{i}=""),"",G{i}/E{i})')
        ws.cell(i, 11, "=" + pick("K", "cleaned"))
        ws.cell(i, 12, "=" + pick("K", "random"))
        ws.cell(i, 13, f'=IF(OR(D{i}="",F{i}=""),"",(D{i}-F{i})/D{i})')
        for j in (4, 5, 6, 7, 8, 11, 12):
            ws.cell(i, j).number_format = "#,##0"
        for j in (9, 10, 13):
            ws.cell(i, j).number_format = "0.0%"
        i += 1
    style_header(ws)
    ws.cell(i + 1, 1, "Ground truth from the corruption metadata (n_corrupted_in_train in `runs`): precision = corrupted rows removed / rows removed, "
                      "recall = corrupted rows removed / corrupted rows. Isolation Forest removes exactly the contamination fraction, so precision = recall.").font = Font(name=FONT, italic=True)
    return ws


def write_readme(wb, rows, results_csv):
    ws = wb.create_sheet("README", 0)
    seeds = sorted({r["seed"] for r in rows})
    commits = sorted({r["git_commit"] for r in rows})
    lines = [
        ("CS412 G0 — downstream training results", True),
        (f"Generated {date.today().isoformat()} by scripts/export_results_xlsx.py from {results_csv.name} "
         f"({len(rows)} runs, training seeds {seeds}, code commits {', '.join(commits)}).", False),
        ("", False),
        ("Sheets", True),
        ("runs      one row per training run; measured values only. Accuracies are fractions shown as %.", False),
        ("paired    per model x corruption x seed: clean / corrupted / cleaned / random test accuracy and the paired differences (formulas over `runs`).", False),
        ("summary   per model x corruption: n seeds, mean, sample std and 95 % t-interval of each `paired` column (formulas).", False),
        ("cleaners  per dataset: rows removed, corrupted rows removed, precision, recall of Cleanlab / Isolation Forest (formulas).", False),
        ("", False),
        ("Run IDs", True),
        ("RUN-01 / RUN-38 = Custom CNN / ResNet-18 clean baseline, training seed 1; RUN-01-S2 .. RUN-01-S6 and RUN-38-S2 .. RUN-38-S6 = the same with seeds 2..6.", False),
        ("RUN-02..RUN-37 (CNN) and RUN-39..RUN-74 (ResNet-18): tracker datasets LN-10-S1..S3, LN-30-S1..S3, SVHN-10-S1..S3, SVHN-30-S1..S3, "
         "three runs each in the order corrupted, cleaned, random removal.", False),
        (f"RUN-{EXTRA_BASE['custom_cnn']}..RUN-{EXTRA_BASE['custom_cnn'] + 35} (CNN) and RUN-{EXTRA_BASE['resnet18']}..RUN-{EXTRA_BASE['resnet18'] + 35} (ResNet-18): "
         "the second batch of datasets S4..S6 in the same layout.", False),
        ("", False),
        ("Seeds", True),
        (f"Dataset seed tags {', '.join(ALL_SEED_TAGS)} are Drive folders seed_0 .. seed_5 (column drive_seed). The training seed equals the "
         "dataset seed number, so corrupted / cleaned / random runs of one seed are paired. Clean baselines use the same six training seeds.", False),
        ("", False),
        ("Training", True),
        ("One fixed budget per model (30 epochs, batch 128, SGD + Nesterov 0.9, cosine LR, crop/flip): CNN lr 0.1 / wd 5e-4, ResNet-18 lr 0.05 / wd 1e-3; "
         "chosen on the clean validation split, test set never used for tuning. test_acc = final-epoch model on the 10,000 CIFAR-10 test images.", False),
        ("Full definitions and code: github.com/bharatsreyus/cs412-data-cleaning (results/results.csv is the source of this file).", False),
    ]
    for i, (text, bold) in enumerate(lines, start=1):
        c = ws.cell(i, 1, text)
        c.font = Font(name=FONT, bold=bold, size=12 if i == 1 else 10)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 150
    return ws


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_csv", default=str(REPO_ROOT / "results" / "results.csv"))
    p.add_argument("--out", help="output .xlsx (default: results/results_summary.xlsx next to the CSV)")
    a = p.parse_args(argv)
    results_csv = Path(a.results_csv)
    out = Path(a.out) if a.out else results_csv.parent / "results_summary.xlsx"

    rows = load_rows(results_csv)
    if not rows:
        print("no usable rows")
        return 1
    wb = Workbook()
    ws_runs, _ = write_runs(wb, rows)
    _, blocks = write_paired(wb, rows)
    write_summary(wb, blocks)
    write_cleaners(wb, rows)
    write_readme(wb, rows, results_csv)
    for ws in wb.worksheets:
        set_font(ws)
        if ws.title != "README":
            autosize(ws)
    wb.save(out)
    print(f"wrote {out}: {len(rows)} runs, sheets {[ws.title for ws in wb.worksheets]}")
    print("formulas have no cached values until the file is opened (or recalculated with LibreOffice).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
