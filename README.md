# Measuring ML Robustness from Data Corruption

Code for the CS412 course project of Group G0 (UIUC), repository `cs412-data-cleaning`.

**The question:** if a training set contains bad data, how much accuracy does a model lose — and does cleaning
the data with an automatic tool get that accuracy back?

**The data.** [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html): 60,000 colour photos of 32×32 pixels in ten
classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck), shipped as 50,000 training and
10,000 test images. We split the 50,000 training images into **40,000 for training** and **10,000 for validation**
(4,000 and 1,000 per class) and keep the **10,000 test images untouched** for the final score only.
[SVHN](http://ufldl.stanford.edu/housenumbers/): ~600,000 colour photos of 32×32 pixels showing house-number digits
cropped from Google Street View — same image size as CIFAR-10, completely different content, which is what makes
them good "foreign" images to inject.

Two kinds of bad data are added to the 40,000 training images, and two cleaning tools try to find them:

| Corruption | What is wrong with the training set | Cleaning tool |
|---|---|---|
| **Label noise** | 10 % or 30 % of the images (4,000 or 12,000) carry a wrong label | Cleanlab (finds likely label errors) |
| **SVHN injection** | 10 % or 30 % of the images (4,000 or 12,000) are replaced by SVHN digit photos; the labels are left as they were | Isolation Forest (finds outlier images) |

The validation and test images are never corrupted.

Two models are trained on every version of the data: a small custom CNN (1.15 M parameters) and ResNet-18 (11.2 M).
All numbers live in [`results/`](results/).

## How the experiment works

Every corrupted dataset is turned into four training sets, and the **same model is trained the same way** on each one.
The only thing that differs between the four runs is the data, so any difference in test accuracy comes from the data.

```mermaid
flowchart LR
    V[10,000 validation images<br/>to tune the training parameters] -.-> T
    A[clean CIFAR-10<br/>40,000 training images] -->|add 10 % or 30 %<br/>wrong labels / SVHN images| B[corrupted]
    B -->|Cleanlab or Isolation Forest<br/>removes the rows it flags| C[cleaned]
    B -->|remove the same number<br/>of rows, picked at random| D[random removal]
    A --> T
    B --> T
    C --> T
    D --> T
    T((train the model<br/>identical settings<br/>for every run)) --> E[score: accuracy on the<br/>untouched 10,000 test images]
```

| Training set | What it is | What it tells us |
|---|---|---|
| **clean** | the original 40,000 images | the best this model can do |
| **corrupted** | clean + the corruption | how much accuracy the corruption costs |
| **cleaned** | corrupted, with the rows the cleaning tool flagged removed | how much of that loss cleaning recovers |
| **random removal** | corrupted, with *the same number* of rows removed at random | the control: did the tool remove the *right* rows, or does just removing rows do the same? |

Reading the results: cleaning **helped** only if *cleaned* beats *corrupted*. Beating *random removal* only shows the
tool picked better rows than chance — it can do that and still hurt (this is what happens with Isolation Forest).

Everything is repeated with six dataset seeds (six independent corruptions of the same clean set), so every number
is a mean over six runs with its spread. That is where the 156 runs come from:

| Training data | versions trained | seeds | runs per model |
|---|---|---|---|
| clean | 1 | 6 | 6 |
| label noise 10 % | 3 (corrupted, cleaned, random removal) | 6 | 18 |
| label noise 30 % | 3 | 6 | 18 |
| SVHN injection 10 % | 3 | 6 | 18 |
| SVHN injection 30 % | 3 | 6 | 18 |
| **per model** | | | **78** |
| **× 2 models (Custom CNN, ResNet-18)** | | | **156** |

## Results

| Where | What |
|---|---|
| [`results/results.csv`](results/results.csv) | one row per run: accuracies, sizes, seed, git commit, runtime — the source of every reported number |
| [`results/summary_by_condition.csv`](results/summary_by_condition.csv) | mean ± std per model and corruption, paired differences with 95 % confidence intervals |
| [`results/summary_cleaners.csv`](results/summary_cleaners.csv) | how good each cleaner was: rows removed, precision, recall |
| [`results/results_summary.xlsx`](results/results_summary.xlsx) | the same as a spreadsheet (raw runs + formulas) |
| [`results/figures/`](results/figures/) | the plots; [`results_tuning/`](results_tuning/) has the hyper-parameter search; [`report/`](report/) the write-ups |

## Getting started

```
git clone https://github.com/bharatsreyus/cs412-data-cleaning.git
cd cs412-data-cleaning
python -m venv .venv
.venv\Scripts\activate.bat                 # mac/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest tests                     # quick self-check, needs no data
```

On Windows with an NVIDIA GPU, reinstall torch from `https://download.pytorch.org/whl/cu126` afterwards — the default
install is CPU-only and 20× slower.

**Data.** The datasets are on the shared Drive folder
[CS412 Project Datasets](https://drive.google.com/drive/folders/1k45PAOCMzuQ9-9hQ2rgN-VUAl0gex3QH) (never commit them).
Download what you need into `data/`, keeping the Drive folder names exactly — the code finds a dataset by its name:

```
data/
├── CIFAR-10-Train-Valid-Split (also has original test_batch)/   needed by every run: 40,000 train / 10,000 validation / 10,000 test
└── CIFAR-10-Corrupted-ALL/                                       the corrupted, cleaned and random-removal training sets
```

`data/README.md` shows the full tree. `python scripts\inspect_batch.py <folder>` tells you what a batch file contains.

## Running experiments

Datasets are named `LN-<rate>-S<k>` (label noise) or `SVHN-<rate>-S<k>` (SVHN injection) with rate `10` or `30` and
seed `S1`…`S6`; a version is picked with `--variant corrupted | cleaned | random`.

```
# 1. smoke test (512 images, 2 epochs, ~20 s on CPU): does everything work?
python scripts\run_experiment.py --config configs\debug.yaml --run_id DEBUG

# 2. one run of the study: ResNet-18 on the cleaned label-noise-10% set, seed 1
python scripts\run_experiment.py --config configs\resnet18.yaml --run_id RUN-40 --seed 1 --dataset_id LN-10-S1 --variant cleaned

# 3. the whole study (or part of it); finished runs are skipped, so re-run the same command after any interruption
python scripts\run_all.py --dry_run            # lists what would run, nothing starts
python scripts\run_all.py --seeds 1 2 3        # every run for those seeds
```

- `--config` chooses the model and its training settings (see *How the comparison is kept fair*). Never pass `--epochs` or change the settings for a real run.
- The training seed is the dataset's seed number (`S2` → `--seed 2`), so the three versions of one dataset are trained
  with the same seed and can be compared pair-wise. The clean baseline is trained once per seed (`RUN-01`, `RUN-01-S2`, …).
- Run IDs: `RUN-01` / `RUN-38` are the CNN / ResNet-18 clean baselines; `RUN-02…37` / `RUN-39…74` are the twelve
  S1–S3 datasets × (corrupted, cleaned, random); `RUN-75…110` / `RUN-111…146` the same for S4–S6.
  `python scripts\run_all.py --dry_run` prints the full list.

**On a GPU (Google Colab).** Open `notebooks/CS412-Runner_Manual.ipynb` (one-time setup is explained in
`notebooks/colab_runner.ipynb`). It clones this repo, copies the data from Drive to the Colab disk and runs the same
scripts with `--data_root /content/data --results_dir /content/drive/MyDrive/cs412-results`, so results survive the
session. On the GPU we used (RTX PRO 6000 class) a CNN run takes ~0.4 min and a ResNet-18 run ~0.9 min, about an hour
per 78 runs; a T4 is ~5× slower.

## What a run produces

Each run writes a folder `results/<RUN-ID>/` with the exact settings used (`config.yaml`), the console log with git
commit and environment (`log.txt`), per-epoch curves (`history.json`), the final numbers (`metrics.json`) and the
predicted label of every test image (`test_preds.npy`), and appends one line to `results/results.csv`.
`test_acc` is the accuracy of the model after the last epoch. `n_corrupted_in_train` is how many bad rows were in the
training set — that is how we score the cleaners.

```
python scripts\analyze_results.py        # tables and figures from results.csv (mean ± std, paired differences, 95 % CI)
python scripts\export_results_xlsx.py    # the spreadsheet in results/
```

## Project structure

```
cs412-data-cleaning/
│
├── configs/                  training settings, one file per model
│   ├── debug.yaml              tiny smoke test
│   ├── custom_cnn.yaml         the settings used for every Custom CNN run
│   └── resnet18.yaml           the settings used for every ResNet-18 run
│
├── src/                      the code
│   ├── batches.py              reads the batch files, maps a dataset name to its Drive folder, finds the bad rows
│   ├── data.py                 PyTorch datasets and augmentation
│   ├── models.py               CustomCNN and ResNet18
│   ├── train.py                the training loop
│   ├── evaluate.py             accuracy and predictions
│   ├── runs.py                 the table of all 156 runs (IDs, datasets, seeds)
│   └── utils.py                seeding, config loading, git/environment info, results.csv
│
├── scripts/                  commands you run
│   ├── run_experiment.py       one run
│   ├── run_all.py              all runs, resumable
│   ├── tune.py                 the search that chose the learning rate and weight decay
│   ├── analyze_results.py      tables and figures
│   ├── export_results_xlsx.py  spreadsheet
│   ├── plot_tuning.py          tuning figures
│   └── inspect_batch.py        look inside a batch file
│
├── tests/test_smoke.py       quick checks, no data needed
├── notebooks/                Colab notebooks
├── report/                   report sections written from the results
├── data/                     your local copy of the Drive data      (git-ignored)
├── results/                  all 156 runs: results.csv, summaries, spreadsheet, figures   (run folders git-ignored)
└── results_tuning/           the hyper-parameter search
```

## How the comparison is kept fair

**Identical training settings for every run.** The settings are everything about *how* a model is trained:
30 epochs, batch size 128, SGD with momentum, a cosine learning-rate schedule, random crops and flips, plus a
learning rate and a weight decay. We chose the learning rate and weight decay once per model, by trying a small grid
on the clean data and picking the best **validation** accuracy (`results_tuning/`). After that the settings are
written into `configs/` and never change — a test fails if they do. Because every run uses the same settings, a
better or worse test accuracy can only come from the training data.

**Validation decides, test reports.** All choices (the training settings, which epoch to report) were made on the validation
split. The test set is touched exactly once per run, after the last epoch, and never used to pick anything.

**Paired seeds.** The corrupted, cleaned and random-removal versions of a dataset are trained with the same seed,
and the clean baseline with each seed too. Differences are computed seed by seed and then averaged; the tables give
the mean, the spread across seeds, and a 95 % confidence interval.

**Ground truth for the cleaners.** Wrong labels are found by comparing with the clean split; injected SVHN images keep
their labels, so they are located through the corruption's own index file. From this we count how many bad rows each
cleaner removed (recall) and how many of the rows it removed were actually bad (precision).

**Reproducibility.** Every run records its full settings, git commit, Python/torch/GPU and all random seeds. Code is
committed before a run, data and run folders stay on Drive, and the summaries are regenerated from `results.csv`
by script, never typed in.

## Links

- Tracker (dataset and run IDs): [CS412 Tracker – Google Sheet](https://docs.google.com/spreadsheets/d/1CBmRZQv7jPivSTOLT6506laV-o555jGWN_aWmGDqUaM/edit?usp=sharing)
- Datasets: [CS412 Project Datasets – Google Drive](https://drive.google.com/drive/folders/1k45PAOCMzuQ9-9hQ2rgN-VUAl0gex3QH)
- Team: Junbo Du (label noise, Cleanlab), Hengrui Zhang (SVHN injection, Isolation Forest), Bharat Sreyus (models, training, analysis)
