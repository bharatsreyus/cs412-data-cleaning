# cs412-data-cleaning

Training code for the CS412 project **Measuring ML Robustness from Data Corruption** (Group G0).

We train two models (a custom CNN and a ResNet-18) on four versions of the CIFAR-10 training set —
**clean**, **corrupted**, **cleaned** (corruption detected and removed) and **random removal** (the same
number of examples removed at random) — under one fixed training budget per model, and compare
test accuracy. Two corruption types: wrong labels (cleaned with Cleanlab) and SVHN images injected
into CIFAR-10 (cleaned with Isolation Forest). Each corruption is applied at 10% and 30%, with three
dataset seeds, giving 74 training runs in total.

| Resource | Link |
|---|---|
| Tracker (datasets, run IDs, status, accuracies) | [CS412 Tracker – Google Sheet](https://docs.google.com/spreadsheets/d/1CBmRZQv7jPivSTOLT6506laV-o555jGWN_aWmGDqUaM/edit?usp=sharing) |
| Datasets (download from here, never commit them) | [CS412 Project Datasets – Google Drive](https://drive.google.com/drive/folders/1k45PAOCMzuQ9-9hQ2rgN-VUAl0gex3QH) |
| Code | [https://github.com/bharatsreyus/cs412-data-cleaning](https://github.com/bharatsreyus/cs412-data-cleaning) |

---

## 1. Project structure

```
cs412-data-cleaning/
├── configs/
│   ├── debug.yaml            smoke test: 512 images, 2 epochs, runs on CPU in ~20 s
│   ├── custom_cnn.yaml       FIXED budget for every Custom CNN run
│   └── resnet18.yaml         FIXED budget for every ResNet-18 run
├── src/
│   ├── batches.py            reads the batch files; maps tracker IDs (LN-10-S1, SVHN-30-S2) to Drive folders
│   ├── runs.py               the 74-run table of the tracker, generated from the IDs
│   ├── data.py               PyTorch datasets + augmentation
│   ├── models.py             CustomCNN (1.15M params) and ResNet18 (11.2M params)
│   ├── train.py              the training loop
│   ├── evaluate.py           accuracy / predictions
│   └── utils.py              seeding, config loading, git + environment info, results.csv
├── scripts/
│   ├── run_experiment.py     THE entry point: one command = one tracker run
│   ├── run_all.py            resumable queue over the whole run table (skips finished runs)
│   ├── tune.py               hyper-parameter grid on the validation set, test never touched
│   ├── plot_tuning.py        tuning figures from results_tuning/summary_*.csv
│   ├── analyze_results.py    tables + figures from results/results.csv (mean ± std over seeds)
│   └── inspect_batch.py      prints what is inside a batch file (no torch needed)
├── tests/test_smoke.py       quick tests, no data needed
├── notebooks/
│   ├── colab_runner.ipynb         annotated template: Drive shortcut, GPU runtime, token secret, every cell explained
│   └── CS412-Runner_Manual.ipynb  the notebook actually used for the tuning grid and all 78 runs (outputs cleared)
├── report/                   paste-ready report sections written from the committed results
├── data/                     your local copy of the Drive folder  (git-ignored)
├── results/                  one folder per run + results.csv, summary_*.csv, figures/   (run folders git-ignored)
└── results_tuning/           same layout for the tuning grid: summary_*.csv and figures/ committed
```

Experiment logic lives in `src/`, experiment *settings* live in `configs/`. To run a different
condition you change a flag or a config, never the code.

---

## 2. Setup (once per machine)

Requires Python 3.10+ and Git. Windows commands shown; mac/Linux equivalents in comments.

```
git clone https://github.com/bharatsreyus/cs412-data-cleaning.git
cd cs412-data-cleaning
python -m venv .venv
.venv\Scripts\activate.bat              # cmd.  PowerShell: .venv\Scripts\Activate.ps1   mac/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest tests/
```

Expected (the two slowest tests train a tiny model on fake data):

```
collected 11 items
tests\test_smoke.py ...........                               [100%]
================= 11 passed in 12.3s =================
```

Always use `python -m pip` / `python -m pytest`; the prompt shows `(.venv)` when the environment is active.

---

## 3. Data

Download from the Drive folder into `data/`, **keeping the Drive folder names exactly** (the configs and
the tracker-ID mapping depend on them, and the same paths work on Colab).

Minimum, needed by every run (~186 MB):

```
data/
└── CIFAR-10-Train-Valid-Split (also has original test_batch)/
    ├── train_batch          40,000 images  (the clean training set; 4,000 per class)
    ├── valid_batch          10,000 images  (validation: used for every "which setting is better" decision)
    ├── test_batch           10,000 images  (the original CIFAR-10 test set: reported once per run, never tuned on)
    └── split_metadata.json  seed 1234567, 80/20 split
```

Label-noise datasets, one folder per tracker ID (`LN-<rate>-S<k>` lives in `noise_<rate>/seed_<k-1>`):

```
data/CIFAR-10-Corrupted-ALL/
├── Corrupted Datasets - CleanLab/noise_10/seed_0/                       LN-10-S1 corrupted   {train_batch, metadata.json}
├── Corrupted Datasets - CleanLab/noise_30/seed_2/                       LN-30-S3 corrupted
└── Cleaned Datasets - CleanLab/noise_10/seed_0/clean_seed_4120123/
    ├── cleanlab/                                                       LN-10-S1 cleaned     {train_batch, metadata.json}
    └── random/                                                         LN-10-S1 random removal
```

SVHN-injection datasets live in the same Drive folder with their own naming (`SVHN-<rate>-S<k>` lives in
`seed<k-1>_rate0.<rate/10>`):

```
data/CIFAR-10-Corrupted-ALL/
├── Corrupted Datasets - SVHN/seed0_rate0.1/              SVHN-10-S1 corrupted   {train_batch, corruption_metadata.json, corruption_info.npz}
├── Cleaned Datasets - SVHN/seed0_rate0.1/                SVHN-10-S1 cleaned     {train_batch, report.json, removed_idx.npy}
└── Cleaned Datasets - SVHN/random_removal/seed0_rate0.1/ SVHN-10-S1 random removal
```

All 36 sets together are about 4 GB; for the seed-1 grid you need the 12 `*seed_0*` / `*seed0*` folders (~1.3 GB).
`detectors/`, `pred_probs.npy` and `detector_config.json` are not needed for training. For an SVHN cleaned or
random set, also download its corrupted sibling: `corruption_info.npz` is where the ground truth lives.

Check any file with `inspect_batch.py`:

```
python scripts\inspect_batch.py "data\CIFAR-10-Train-Valid-Split (also has original test_batch)\train_batch"

file     : data\CIFAR-10-Train-Valid-Split (also has original test_batch)\train_batch
images   : (40000, 3, 32, 32) uint8   labels: (40000,) int64  min=0 max=9
extra keys: ['batch_label', 'filenames']
labels   : airplane=4000, automobile=4000, bird=4000, cat=4000, deer=4000, dog=4000, frog=4000, horse=4000, ship=4000, truck=4000
```

On a corrupted / cleaned / random set (`--dataset_id LN-10-S1 --variant cleaned`) it also reports how many
corrupted rows are still in the set and what the cleaner's own report implies — the two numbers should match.

File format: every `*_batch` is a CIFAR-10-style pickle (`data`: uint8 N×3072, `labels`: N ints).
Corrupted sets keep the row order of the clean set; cleaned sets drop the rows listed by the cleaner
(`metadata.json → removed_indices` for LN, `removed_idx.npy` for SVHN). Wrong labels are found by comparing
with the clean split; injected SVHN images keep their label, so they are located via `corruption_info.npz → cifar_idx`.

---

## 4. Hyper-parameter tuning (once per model, validation set only)

The budgets in `configs/custom_cnn.yaml` and `configs/resnet18.yaml` are chosen **once**, on the clean split,
by validation accuracy, and then frozen for all runs. Fixed by design: SGD + Nesterov momentum 0.9, cosine
schedule, batch 128, crop + flip augmentation, 30 epochs. Tuned: learning rate × weight decay.

```
python scripts\tune.py --config configs\custom_cnn.yaml        # 6 runs: lr {0.02, 0.05, 0.1} x wd {5e-4, 1e-3}
python scripts\tune.py --config configs\resnet18.yaml
```

Each run uses `--skip_test`, so **test accuracy is never computed during tuning**. Results land in
`results_tuning/`; the script prints a table ranked by final-epoch validation accuracy and names the winner.
Then: write the winning `lr` / `weight_decay` into the config, commit (`Freeze custom_cnn budget: lr=0.05 wd=5e-4,
val 0.87xx`), and do not touch it again — if a budget changes later, every run of that model must be repeated.
Keep `results_tuning/summary_<model>.csv` for the report. Completed tuning runs are skipped on re-run.

Figures for the report (heat-map of the grid, ranked runs, training curves of the winners) come from the
summary files:

```
python scripts\plot_tuning.py                      # reads results_tuning\, writes results_tuning\figures\
!python scripts/plot_tuning.py --results_dir /content/drive/MyDrive/cs412-results/tuning   # in Colab
```

(Needs `matplotlib`, in `requirements.txt`. The training-curve figure also needs the winners'
`results_tuning/<run_id>/history.json`; without it the other two figures are still produced.)

**Result (Colab, 2 Nov 2026, seed 1, 30 epochs, validation accuracy at the final epoch):**

| model | lr 0.02 / wd 5e-4 | lr 0.02 / wd 1e-3 | lr 0.05 / wd 5e-4 | lr 0.05 / wd 1e-3 | lr 0.1 / wd 5e-4 | lr 0.1 / wd 1e-3 | frozen |
|---|---|---|---|---|---|---|---|
| Custom CNN | 89.88 | 90.28 | 90.70 | 91.26 | **91.55** | 91.34 | lr 0.1, wd 5e-4 |
| ResNet-18 | 91.77 | 92.51 | 92.06 | **93.05** | 91.75 | 92.01 | lr 0.05, wd 1e-3 |

Both winners peak at epoch 29–30, so the 30-epoch budget is long enough and final-epoch accuracy is what we report.

---

## 5. Running experiments

### 5.1 Smoke test first

```
python scripts\run_experiment.py --config configs\debug.yaml --run_id DEBUG
```

Expected (numbers will differ slightly; accuracy is meaningless here):

```
[00:25:05] run_id=DEBUG config=configs\debug.yaml git=a1b2c3d (main, dirty=False)
[00:25:05] env={'python': '3.14.7', 'platform': 'Windows-11-...', 'torch': '2.15.0+cpu', 'cuda': False, 'gpu': None}
[00:25:06] model=custom_cnn params=1,148,874 device=cpu amp=False seed=1
[00:25:06] train=512 (of 40000) valid=1000 test=1000 train_dir=CIFAR-10-Train-Valid-Split (also has original test_batch) corrupted_in_train=0
[00:25:16] epoch   1/2  train_loss=2.3347  train_acc=0.1621  val_acc=0.1400  lr=0.02500  (7.5s)
[00:25:23] epoch   2/2  train_loss=1.9369  train_acc=0.2695  val_acc=0.1440  lr=0.00000  (6.8s)
[00:25:26] DONE  val_acc_final=0.1440  val_acc_best=0.1440 (epoch 2)  test_acc=0.1470  runtime=17s
[00:25:26] appended to results\results.csv
```

If the first line says `git=unknown`, Git is not on your PATH; install Git so each run records its commit.

### 5.2 Real runs

One command per tracker row. The three flags that change between runs are `--run_id`, the dataset and `--seed`:

```
# clean baseline (RUN-01 = Custom CNN, RUN-38 = ResNet-18), one run per training seed
python scripts\run_experiment.py --config configs\custom_cnn.yaml --run_id RUN-01 --seed 1 --label "Custom CNN | clean"
python scripts\run_experiment.py --config configs\custom_cnn.yaml --run_id RUN-01-S2 --seed 2 --label "Custom CNN | clean"
python scripts\run_experiment.py --config configs\custom_cnn.yaml --run_id RUN-01-S3 --seed 3 --label "Custom CNN | clean"

# any corrupted / cleaned / random-removal dataset, by tracker ID
python scripts\run_experiment.py --config configs\resnet18.yaml --run_id RUN-40 --seed 1 --dataset_id LN-10-S1 --variant cleaned --label "ResNet-18 | LN-10-S1 - Cleaned"
```

- `--config` picks the model **and its fixed budget**. Do not pass `--epochs` or edit the budget for a real run.
- `--dataset_id LN-<rate>-S<k>` or `SVHN-<rate>-S<k>` + `--variant corrupted | cleaned | random` resolves to the Drive folder.
- `--seed` is the training seed. **Use the dataset's seed number**: S1 → 1, S2 → 2, S3 → 3, so that runs are paired.
  The clean baseline has no dataset seed, so it is trained three times, with seeds 1, 2 and 3 (`RUN-01`, `RUN-01-S2`,
  `RUN-01-S3`; likewise `RUN-38`, `RUN-38-S2`, `RUN-38-S3`). Baseline seed *k* is the clean partner of every S*k* dataset,
  and the baseline's own std tells us which differences are just seed noise. (The tracker currently lists only
  RUN-01 and RUN-38; the extra seeds are proposed to the team.)
- `--label` is free text copied into results.csv (use the tracker's wording).
- A run ID that already has a results folder is refused; add `--overwrite` only if you really mean to redo it.

### 5.3 Many runs at once: the queue

`scripts/run_all.py` generates the whole run table (next section) and works through it, **skipping every run
that already has a `metrics.json`** — so after a crash, a reboot or a Colab disconnect you just run the same
command again and it continues. Runs whose dataset folder is not downloaded are reported as MISSING and skipped.
Order is seed-major: the complete seed-1 grid finishes before anything at seed 2.

```
python scripts\run_all.py --dry_run                         # list what would run; nothing starts
python scripts\run_all.py --seeds 1                         # the seed-1 grid: 13 runs per model (midterm-report set)
python scripts\run_all.py --seeds 1 --models custom_cnn     # laptop: CNN half      (Colab takes --models resnet18)
python scripts\run_all.py --families LN --seeds 1 2 3       # label-noise datasets only
python scripts\run_all.py --seeds 4 5 6                     # second batch of datasets (final report), 26 runs per seed
```

Progress is appended to `results/queue_status.csv`; an ETA is printed once the first run of each model has finished.

### 5.4 Run IDs

Each dataset has three runs per model: **corrupted / cleaned / random removal**, in that order. The first batch
(S1–S3) follows the tracker's Training sheet; the second batch (S4–S6, Drive folders `seed_3..seed_5`, added for the
final report) continues the numbering. 156 runs in total: 2 models × (6 clean baselines + 24 datasets × 3 variants).

| Dataset | Custom CNN | ResNet-18 |
|---|---|---|
| clean (unmodified split), seeds 1 … 6 | RUN-01, RUN-01-S2 … RUN-01-S6 | RUN-38, RUN-38-S2 … RUN-38-S6 |
| LN-10-S1 | RUN-02 / 03 / 04 | RUN-39 / 40 / 41 |
| LN-10-S2 | RUN-05 / 06 / 07 | RUN-42 / 43 / 44 |
| LN-10-S3 | RUN-08 / 09 / 10 | RUN-45 / 46 / 47 |
| LN-30-S1 | RUN-11 / 12 / 13 | RUN-48 / 49 / 50 |
| LN-30-S2 | RUN-14 / 15 / 16 | RUN-51 / 52 / 53 |
| LN-30-S3 | RUN-17 / 18 / 19 | RUN-54 / 55 / 56 |
| SVHN-10-S1 | RUN-20 / 21 / 22 | RUN-57 / 58 / 59 |
| SVHN-10-S2 | RUN-23 / 24 / 25 | RUN-60 / 61 / 62 |
| SVHN-10-S3 | RUN-26 / 27 / 28 | RUN-63 / 64 / 65 |
| SVHN-30-S1 | RUN-29 / 30 / 31 | RUN-66 / 67 / 68 |
| SVHN-30-S2 | RUN-32 / 33 / 34 | RUN-69 / 70 / 71 |
| SVHN-30-S3 | RUN-35 / 36 / 37 | RUN-72 / 73 / 74 |
| LN-10-S4 / S5 / S6 | RUN-75–77 / 78–80 / 81–83 | RUN-111–113 / 114–116 / 117–119 |
| LN-30-S4 / S5 / S6 | RUN-84–86 / 87–89 / 90–92 | RUN-120–122 / 123–125 / 126–128 |
| SVHN-10-S4 / S5 / S6 | RUN-93–95 / 96–98 / 99–101 | RUN-129–131 / 132–134 / 135–137 |
| SVHN-30-S4 / S5 / S6 | RUN-102–104 / 105–107 / 108–110 | RUN-138–140 / 141–143 / 144–146 |

Example: RUN-52 = ResNet-18, LN-30-S2, cleaned →
`--config configs\resnet18.yaml --run_id RUN-52 --seed 2 --dataset_id LN-30-S2 --variant cleaned`

### 5.5 On a GPU (Colab)

Two notebooks in `notebooks/`: `colab_runner.ipynb` is the annotated template (read its first cell for the
one-time setup: Drive shortcut, GPU runtime, `GITHUB_TOKEN` secret); `CS412-Runner_Manual.ipynb` is the one that
actually produced `results_tuning/` and all 78 rows of `results/results.csv` — open that one to repeat a run.
Both mount Drive, clone this repo and run the **same** scripts with two extra flags:

```
--data_root "/content/drive/MyDrive/CS412 Project Datasets"      # the shared folder (add it to My Drive as a shortcut first)
--results_dir "/content/drive/MyDrive/cs412-results"             # so run folders survive the Colab session
```

Data is copied to the Colab disk first (`cp -rn` of the split and of `CIFAR-10-Corrupted-ALL` into
`/content/data`, a few minutes) because reading pickles straight from Drive is slow. Nothing else changes between
a laptop and a GPU. Cost per run at the frozen budgets: on the Colab GPU we were given (RTX PRO 6000 class)
Custom CNN ~0.5 min and ResNet-18 ~1 min, i.e. ~20 min per seed and ~1 h for all 78 runs; on a T4 about 4–5× that;
on a GTX 1650 Ti laptop ~10 and ~20 min per run. **On Windows, PyPI installs
the CPU-only torch** — install the CUDA build or every run is 20× slower:
`python -m pip uninstall -y torch` then `python -m pip install torch --index-url https://download.pytorch.org/whl/cu126`.

---

## 6. How results are recorded

Every run writes `results/<RUN-ID>/`:

| File | Content |
|---|---|
| `config.yaml` | the exact settings used (config + command-line overrides) |
| `log.txt` | the console output above, with git commit and environment |
| `history.json` | per-epoch train loss/acc, validation loss/acc, learning rate |
| `metrics.json` | final numbers: validation and test accuracy, per-class test accuracy, sizes, runtime, dataset metadata |
| `test_preds.npy` | predicted class for each of the 10,000 test images |

and appends one line to `results/results.csv`:

```
run_id, label, model, train_dir, train_seed, git_commit, git_dirty, config, train_size, valid_size, test_size,
epochs, val_acc_final, val_acc_best, best_epoch, test_acc, n_corrupted_in_train, runtime_s, device, torch, timestamp, notes
```

`test_acc` is the accuracy of the **final-epoch** model (fixed budget, no early stopping on the test set).
`n_corrupted_in_train` is how many corrupted rows (wrong label or injected SVHN image) were in the training set —
the ground truth for the "did cleaning remove the right examples" analysis. `metrics.json → hparams` records the
learning rate, weight decay etc. actually used. Tuning runs go to `results_tuning/` and never write `test_acc`.

After a batch of runs:

1. Runs on Colab write to Drive (`My Drive/cs412-results/`): the run folders stay there (git-ignored), and
   `cs412-results/results.csv` is copied over `results/results.csv` in the repo and committed — that file is the
   source of truth for every number in the report.
2. In the tracker's Training sheet, fill the row: Training seed, Validation accuracy, Test accuracy, Status → TRUE.
3. Regenerate the summary tables and figures (the Analyze step):

```
python scripts\analyze_results.py                 # reads results\results.csv
python scripts\analyze_results.py --seeds 1       # only some seeds
```

It maps every run ID back to (model, dataset, variant, seed) through `src/runs.py`, prints two markdown tables
(test accuracy of corrupted / cleaned / random per model and corruption, with cleaned − corrupted and
cleaned − random; and per dataset the cleaner's precision / recall from `n_corrupted_in_train`), writes
`results/summary_by_condition.csv`, `results/summary_cleaners.csv` and `results/figures/`. With more than one
seed per cell everything becomes mean ± std over seeds.

`±` is the sample standard deviation over seeds and `[lo, hi]` the 95 % t-interval of the mean of the paired
difference. The same numbers as a spreadsheet for the team (raw runs + formulas for the paired differences,
summaries and cleaner quality):

```
python scripts\export_results_xlsx.py           # results\results.csv -> results\results_summary.xlsx
```

The written-up versions of these numbers live in `report/`: `midterm_tuning_section.md` (how the budgets were
chosen, Figures 1–3 from `results_tuning/figures/`) and `midterm_results_section.md` (all 78 runs, the two tables
above, findings, figure captions for `results/figures/`). They are drafts to paste into the report; the numbers in
them come from the committed CSVs, so re-run the scripts and re-check them if `results.csv` changes.

---

## 7. Rules that keep the comparison fair

1. **Fixed budget.** `custom_cnn.yaml` and `resnet18.yaml` are tuned once on the clean validation split and then frozen.
   If they ever change, every run of that model has to be repeated.
2. **Validation decides, test reports.** Never choose a setting by looking at test accuracy.
3. **Paired seeds.** Three dataset seeds × matching training seed, and the clean baseline with the same three seeds;
   results are reported as mean ± std over the three.
4. **Commit before a real run.** The log records the commit; a run from uncommitted code cannot be reproduced.
5. **Big files stay on Drive.** `data/`, `results/<run>/` and model checkpoints are git-ignored (GitHub rejects files over 100 MB).
6. **Branch → pull request → main.** `main` must always run; work on `feature/...` branches.
