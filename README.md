# cs412-data-cleaning

Code for the CS412 project *Measuring ML Robustness from Data Corruption* (Group G0): train a
Custom CNN and a ResNet-18 on clean, corrupted, cleaned and random-removal versions of CIFAR-10
under a **fixed training budget**, and measure how much accuracy corruption costs and cleaning recovers.

The repo is the source of truth for **code + configs + small results**. Datasets and run folders
live on the shared Google Drive. The CS412 Tracker sheet is filled from `results/results.csv`.

## Layout

```
configs/      debug.yaml (smoke test) · custom_cnn.yaml · resnet18.yaml   <- the frozen budgets
src/          batches.py (read the pickles, tracker-id -> folder) · data.py · models.py
              train.py · evaluate.py · utils.py
scripts/      run_experiment.py (the ONE entry point) · inspect_batch.py
tests/        pytest smoke tests (no real data needed)
notebooks/    colab_runner.ipynb (clone + run the same script on a GPU)
data/         git-ignored mirror of the Drive folder (see data/README.md)
results/      git-ignored run folders; results.csv IS committed
```

## Setup (once)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1        # PowerShell  (cmd: .venv\Scripts\activate.bat · mac/linux: source .venv/bin/activate)
pip install -r requirements.txt
pip freeze > requirements-lock.txt
pytest tests/                     # ~1 minute, no data needed
```

If PowerShell refuses to run `Activate.ps1`, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
If the run log says `git=unknown`, Git is not on your PATH (GitHub Desktop keeps its own copy): install
[Git for Windows](https://git-scm.com/download/win) so every run records its commit.

Then download the split from Drive into `data/CIFAR-10-Train-Valid-Split/` (see `data/README.md`).

## Run

```powershell
# 0. look at a batch file (no torch needed)
python scripts/inspect_batch.py "data/CIFAR-10-Train-Valid-Split/train_batch"

# 1. smoke test: 512 images, 2 epochs, CPU, ~1 minute. Must finish and write results/DEBUG/
python scripts/run_experiment.py --config configs/debug.yaml --run_id DEBUG

# 2. clean baseline (tracker RUN-01), real budget, needs a GPU
python scripts/run_experiment.py --config configs/custom_cnn.yaml --run_id RUN-01 --seed 1 --label "Custom CNN | clean"

# 3. any tracker dataset, by its ID (one line)
python scripts/run_experiment.py --config configs/resnet18.yaml --run_id RUN-40 --seed 1 --dataset_id LN-10-S1 --variant cleaned --label "ResNet-18 | LN-10-S1 - Cleaned"
```

`--dataset_id LN-<rate>-S<k>` + `--variant corrupted|cleaned|random` resolves to the Drive folder
(S1 = seed_0, S2 = seed_1, S3 = seed_2). `--seed` is the **training seed; use the dataset seed**
(S1 -> 1, S2 -> 2, S3 -> 3) so runs are paired. SVHN datasets are not on Drive yet; the script says so.

Each run writes `results/<run_id>/{config.yaml, log.txt, history.json, metrics.json, test_preds.npy}`
and appends one row to `results/results.csv` with: run_id, model, train_dir, seed, git commit,
sizes, val/test accuracy, runtime, device, timestamp. Copy the run folder to Drive when done.

## The rules (from the research-code-workflow)

1. **Edit -> Test -> Commit -> Push -> Run -> Record -> Analyze.** Never report a number from uncommitted code
   (the run log prints the commit and warns if the tree is dirty).
2. **Configs, not constants.** Change experiments through `configs/` and CLI flags. The budget files
   (`custom_cnn.yaml`, `resnet18.yaml`) are tuned once on the clean validation split, then frozen for all 74 runs.
3. **Same entry point everywhere.** Laptop, Colab and cluster all call `scripts/run_experiment.py`;
   only `--data_root` and `--results_dir` change.
4. **Validation decides, test reports.** Hyper-parameters and cleaning settings are chosen on `valid_batch`;
   `test_batch` is evaluated once per run, on the final-epoch model (no early stopping on test).
5. **Three paired seeds** (1, 2, 3) per condition; report mean +- std.
6. **Big files stay on Drive.** `data/`, `results/<run>/` and `*.pt` are git-ignored; GitHub rejects > 100 MB anyway.
7. `main` always runs. Work on `feature/...` branches, merge through pull requests.

## Data format

Every `train_batch` / `valid_batch` / `test_batch` is a CIFAR-10-style pickle: dict with `data`
(uint8, N x 3072, R/G/B planes) and `labels` (N ints). Corrupted sets keep the row order of the clean
split; cleaned sets drop the rows listed in `metadata.json -> removed_indices`. That is how
`src/batches.py::ground_truth_mask()` recovers which remaining labels are wrong (evaluation only).
