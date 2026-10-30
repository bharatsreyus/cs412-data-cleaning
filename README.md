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
│   ├── batches.py            reads the batch files; maps tracker IDs (LN-10-S1) to Drive folders
│   ├── data.py               PyTorch datasets + augmentation
│   ├── models.py             CustomCNN (1.15M params) and ResNet18 (11.2M params)
│   ├── train.py              the training loop
│   ├── evaluate.py           accuracy / predictions
│   └── utils.py              seeding, config loading, git + environment info, results.csv
├── scripts/
│   ├── run_experiment.py     THE entry point: one command = one tracker run
│   └── inspect_batch.py      prints what is inside a batch file (no torch needed)
├── tests/test_smoke.py       quick tests, no data needed
├── notebooks/colab_runner.ipynb   runs the same script on a Colab GPU
├── data/                     your local copy of the Drive folder  (git-ignored)
└── results/                  one folder per run + results.csv    (run folders git-ignored, results.csv committed)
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
collected 7 items
tests\test_smoke.py .......                                   [100%]
================= 7 passed in 11.69s =================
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
data/CIFAR-10-Label_Noise-ALL/
├── Corrupted Datasets/noise_10/seed_0/                                 LN-10-S1 corrupted   {train_batch, metadata.json}
├── Corrupted Datasets/noise_30/seed_2/                                 LN-30-S3 corrupted
└── Cleaned Datasets/noise_10/seed_0/clean_seed_4120123/
    ├── cleanlab/                                                       LN-10-S1 cleaned     {train_batch, metadata.json}
    └── random/                                                         LN-10-S1 random removal
```

All 18 label-noise sets together are about 2 GB. `detectors/`, `pred_probs.npy` and `detector_config.json`
are not needed for training. SVHN datasets are not on Drive yet.

Check any file with `inspect_batch.py`:

```
python scripts\inspect_batch.py "data\CIFAR-10-Train-Valid-Split (also has original test_batch)\train_batch"

file     : data\CIFAR-10-Train-Valid-Split (also has original test_batch)\train_batch
images   : (40000, 3, 32, 32) uint8   labels: (40000,) int64  min=0 max=9
extra keys: ['batch_label', 'filenames']
labels   : airplane=4000, automobile=4000, bird=4000, cat=4000, deer=4000, dog=4000, frog=4000, horse=4000, ship=4000, truck=4000
```

Add `--against "<path to the clean train_batch>"` on a corrupted or cleaned set and it also reports how many
labels differ from the clean split, i.e. how many wrong labels the set still contains.

File format: every `*_batch` is a CIFAR-10-style pickle (`data`: uint8 N×3072, `labels`: N ints).
Corrupted sets keep the row order of the clean set; cleaned sets drop the rows listed in `metadata.json → removed_indices`.

---

## 4. Running experiments

### 4.1 Smoke test first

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

### 4.2 Real runs

One command per tracker row. The three flags that change between runs are `--run_id`, the dataset and `--seed`:

```
# clean baseline (RUN-01 = Custom CNN, RUN-38 = ResNet-18)
python scripts\run_experiment.py --config configs\custom_cnn.yaml --run_id RUN-01 --seed 1 --label "Custom CNN | clean"

# any corrupted / cleaned / random-removal dataset, by tracker ID
python scripts\run_experiment.py --config configs\resnet18.yaml --run_id RUN-40 --seed 1 --dataset_id LN-10-S1 --variant cleaned --label "ResNet-18 | LN-10-S1 - Cleaned"
```

- `--config` picks the model **and its fixed budget**. Do not pass `--epochs` or edit the budget for a real run.
- `--dataset_id LN-<rate>-S<k>` + `--variant corrupted | cleaned | random` resolves to the Drive folder.
- `--seed` is the training seed. **Use the dataset's seed number**: S1 → 1, S2 → 2, S3 → 3, so that runs are paired.
  The clean baseline uses seed 1.
- `--label` is free text copied into results.csv (use the tracker's wording).
- A run ID that already has a results folder is refused; add `--overwrite` only if you really mean to redo it.

### 4.3 Run IDs (from the tracker's Training sheet)

Each dataset has three runs per model: **corrupted / cleaned / random removal**, in that order.

| Dataset | Custom CNN | ResNet-18 |
|---|---|---|
| clean (unmodified split) | RUN-01 | RUN-38 |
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

Example: RUN-52 = ResNet-18, LN-30-S2, cleaned →
`--config configs\resnet18.yaml --run_id RUN-52 --seed 2 --dataset_id LN-30-S2 --variant cleaned`

### 4.4 On a GPU (Colab)

Open `notebooks/colab_runner.ipynb` in Colab with a GPU runtime. It mounts Drive, clones this repo and runs
the **same** `run_experiment.py` with two extra flags:

```
--data_root "/content/drive/MyDrive/CS412 Project Datasets"      # the shared folder (add it to My Drive as a shortcut first)
--results_dir "/content/drive/MyDrive/cs412-results"             # so run folders survive the Colab session
```

Nothing else changes between a laptop and a GPU. Rough cost per run on a T4 at the current budget:
Custom CNN a few minutes, ResNet-18 about 10–15 minutes.

---

## 5. How results are recorded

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
`n_corrupted_in_train` is how many wrong labels were in the training set, computed from the clean split —
it is the ground truth for the "did cleaning remove the right examples" analysis.

After a run:

1. Commit `results/results.csv` (small) and push.
2. Copy the run folder to Drive (proposed location, to be agreed with the team: `CS412 Project Datasets/results/<RUN-ID>/`); run folders are git-ignored.
3. In the tracker's Training sheet, fill the row: Training seed, Validation accuracy, Test accuracy, Status → TRUE.

---

## 6. Rules that keep the comparison fair

1. **Fixed budget.** `custom_cnn.yaml` and `resnet18.yaml` are tuned once on the clean validation split and then frozen.
   If they ever change, every run of that model has to be repeated.
2. **Validation decides, test reports.** Never choose a setting by looking at test accuracy.
3. **Paired seeds.** Three dataset seeds × matching training seed; results are reported as mean ± std over the three.
4. **Commit before a real run.** The log records the commit; a run from uncommitted code cannot be reproduced.
5. **Big files stay on Drive.** `data/`, `results/<run>/` and model checkpoints are git-ignored (GitHub rejects files over 100 MB).
6. **Branch → pull request → main.** `main` must always run; work on `feature/...` branches.
