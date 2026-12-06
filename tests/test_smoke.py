"""Fast tests that need no real data. Run:  pytest tests/

The torch-dependent tests are skipped automatically if PyTorch is not installed.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.batches import LN_ROOT, ground_truth_mask, load_batch, subset_indices, tracker_path  # noqa: E402
from src.runs import all_runs, seed_major, select_runs  # noqa: E402
from src.utils import append_csv_row, load_config  # noqa: E402


SPLIT_DIR = "CIFAR-10-Train-Valid-Split (also has original test_batch)"   # exact Drive folder name


# ---- helpers -------------------------------------------------------------------------------
def write_batch(path: Path, n: int, seed: int, labels=None, str_keys=True):
    """Write a CIFAR-10-style pickle with random images. Returns the labels."""
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 256, size=(n, 3072), dtype=np.uint8)
    y = rng.integers(0, 10, size=n).tolist() if labels is None else list(labels)
    d = {"data": data, "labels": y, "batch_label": f"fake {path.name}"}
    if not str_keys:
        d = {k.encode(): (v.encode() if isinstance(v, str) else v) for k, v in d.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(d, f)
    return np.asarray(y)


def make_fake_data_root(root: Path, n_train=64, n_valid=32, n_test=32):
    split = root / SPLIT_DIR
    write_batch(split / "train_batch", n_train, seed=1)
    write_batch(split / "valid_batch", n_valid, seed=2)
    write_batch(split / "test_batch", n_test, seed=3)
    return split


# ---- pure numpy tests ----------------------------------------------------------------------
def test_tracker_path():
    assert tracker_path("LN-10-S1", "corrupted") == "CIFAR-10-Corrupted-ALL/Corrupted Datasets - CleanLab/noise_10/seed_0"
    assert tracker_path("ln-30-s3", "cleaned") == "CIFAR-10-Corrupted-ALL/Cleaned Datasets - CleanLab/noise_30/seed_2/clean_seed_4120123/cleanlab"
    assert tracker_path("LN-30-S2", "random").endswith("noise_30/seed_1/clean_seed_4120123/random")
    assert tracker_path("SVHN-10-S1", "corrupted") == "CIFAR-10-Corrupted-ALL/Corrupted Datasets - SVHN/seed0_rate0.1"
    assert tracker_path("SVHN-30-S2", "cleaned") == "CIFAR-10-Corrupted-ALL/Cleaned Datasets - SVHN/seed1_rate0.3"
    assert tracker_path("SVHN-30-S3", "random") == "CIFAR-10-Corrupted-ALL/Cleaned Datasets - SVHN/random_removal/seed2_rate0.3"
    # second batch: S4..S6 = Drive seed_3..seed_5
    assert tracker_path("LN-10-S4", "corrupted") == "CIFAR-10-Corrupted-ALL/Corrupted Datasets - CleanLab/noise_10/seed_3"
    assert tracker_path("LN-30-S6", "cleaned").endswith("noise_30/seed_5/clean_seed_4120123/cleanlab")
    assert tracker_path("SVHN-10-S5", "random") == "CIFAR-10-Corrupted-ALL/Cleaned Datasets - SVHN/random_removal/seed4_rate0.1"
    for bad in ("LN-10-S1", "nope"), ("LN-20-S1", "cleaned"), ("XX-10-S1", "cleaned"), ("LN-10-S7", "cleaned"):
        with pytest.raises(ValueError):
            tracker_path(*bad)


def test_resolve_train_dir_tolerates_other_clean_seed(tmp_path):
    from src.batches import resolve_train_dir

    rel = tracker_path("LN-10-S4", "cleaned")                 # .../seed_3/clean_seed_4120123/cleanlab
    assert resolve_train_dir(tmp_path, rel) == tmp_path / rel  # nothing exists -> unresolved path back
    other = tmp_path / "CIFAR-10-Label_Noise-ALL/Corrupted Datasets/noise_10/seed_3"     # legacy names (old local copy)
    other.mkdir(parents=True)
    alt = tmp_path / "CIFAR-10-Label_Noise-ALL/Cleaned Datasets/noise_10/seed_3/clean_seed_999/cleanlab"
    alt.mkdir(parents=True)
    assert resolve_train_dir(tmp_path, rel) == alt             # legacy names + unique clean_seed_* sibling
    (alt.parent.parent / "clean_seed_1000").mkdir()
    assert resolve_train_dir(tmp_path, rel) == tmp_path / rel  # ambiguous -> unresolved
    assert resolve_train_dir(tmp_path, tracker_path("LN-10-S4", "corrupted")) == other   # legacy corrupted folder
    new = tmp_path / "CIFAR-10-Corrupted-ALL/Corrupted Datasets - CleanLab/noise_10/seed_3"
    new.mkdir(parents=True)
    assert resolve_train_dir(tmp_path, tracker_path("LN-10-S4", "corrupted")) == new     # current names win


def test_ground_truth_mask_svhn(tmp_path):
    """SVHN sets keep their labels; the mask must come from corruption_info.npz (also for cleaned/random)."""
    root = tmp_path / "data"
    make_fake_data_root(root, n_train=40)
    corrupted = root / tracker_path("SVHN-10-S1", "corrupted")
    cleaned = root / tracker_path("SVHN-10-S1", "cleaned")
    random_rm = root / tracker_path("SVHN-10-S1", "random")
    _, y, _ = load_batch(root / SPLIT_DIR / "train_batch")
    cifar_idx = np.array([3, 8, 15, 22, 30, 37])
    write_batch(corrupted / "train_batch", 40, seed=5, labels=y)            # same labels, different images
    corrupted.mkdir(parents=True, exist_ok=True)
    np.savez(corrupted / "corruption_info.npz", cifar_idx=cifar_idx, svhn_idx=np.arange(6))
    assert ground_truth_mask(y, corrupted, root / SPLIT_DIR).sum() == 6
    removed = np.array([3, 8, 15, 1, 2])                                     # 3 of the 5 removed rows are SVHN
    kept = np.delete(np.arange(40), removed)
    for folder in (cleaned, random_rm):
        write_batch(folder / "train_batch", len(kept), seed=5, labels=y[kept])
        np.save(folder / "removed_idx.npy", removed)
        mask = ground_truth_mask(y[kept], folder, root / SPLIT_DIR)
        assert mask is not None and mask.sum() == 3 and len(mask) == 35


def test_run_table():
    full = all_runs()
    assert len(full) == 156                                  # 2 models x (6 baselines + 24 datasets x 3 variants)
    assert len({r.run_id for r in full}) == 156              # no duplicate IDs across the two batches
    by_full = {r.run_id: r for r in full}
    assert (by_full["RUN-75"].model, by_full["RUN-75"].dataset_id, by_full["RUN-75"].variant, by_full["RUN-75"].seed) == ("custom_cnn", "LN-10-S4", "corrupted", 4)
    assert (by_full["RUN-110"].model, by_full["RUN-110"].dataset_id, by_full["RUN-110"].variant) == ("custom_cnn", "SVHN-30-S6", "random")
    assert (by_full["RUN-111"].model, by_full["RUN-111"].dataset_id, by_full["RUN-111"].variant) == ("resnet18", "LN-10-S4", "corrupted")
    assert (by_full["RUN-146"].model, by_full["RUN-146"].dataset_id, by_full["RUN-146"].seed) == ("resnet18", "SVHN-30-S6", 6)
    assert by_full["RUN-01-S6"].seed == 6 and by_full["RUN-38-S4"].model == "resnet18"
    assert len(select_runs(full, seeds=[4, 5, 6])) == 78     # the second batch: 26 per seed
    runs = all_runs(baseline_seeds=(1, 2, 3))
    runs = [r for r in runs if r.seed <= 3]
    assert len(runs) == 78                                   # 74 tracker rows + 2 extra baseline seeds per model
    by_id = {r.run_id: r for r in runs}
    assert by_id["RUN-01"].model == "custom_cnn" and by_id["RUN-01"].dataset_id is None and by_id["RUN-01"].seed == 1
    assert by_id["RUN-38-S3"].model == "resnet18" and by_id["RUN-38-S3"].seed == 3
    r = by_id["RUN-40"]
    assert (r.model, r.dataset_id, r.variant, r.seed) == ("resnet18", "LN-10-S1", "cleaned", 1)
    r = by_id["RUN-37"]
    assert (r.model, r.dataset_id, r.variant, r.seed) == ("custom_cnn", "SVHN-30-S3", "random", 3)
    r = by_id["RUN-74"]
    assert (r.model, r.dataset_id, r.variant, r.seed) == ("resnet18", "SVHN-30-S3", "random", 3)
    assert by_id["RUN-52"].dataset_id == "LN-30-S2" and by_id["RUN-52"].variant == "cleaned"
    assert len([r for r in all_runs(baseline_seeds=(1,)) if r.seed <= 3]) == 74
    seed1 = select_runs(runs, seeds=[1])
    assert len(seed1) == 26                                  # 13 per model: baseline + 4 datasets x 3 variants
    assert len(select_runs(runs, models=["custom_cnn"], families=["LN"], seeds=[1])) == 6
    ordered = seed_major(runs)
    assert [r.seed for r in ordered] == sorted(r.seed for r in runs)
    assert ordered[0].dataset_id is None                     # baselines first within a seed
    assert ordered[2].family == "LN"                         # LN before SVHN


def test_parse_overrides():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from run_experiment import parse_overrides

    assert parse_overrides(["lr=0.05", "augment=false", "epochs=3", "schedule=none"]) == {
        "lr": 0.05, "augment": False, "epochs": 3, "schedule": "none"}


def test_run_all_dry_run(tmp_path, capsys):
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from run_all import main as run_all_main

    make_fake_data_root(tmp_path / "data")
    rc = run_all_main(["--dry_run", "--seeds", "1", "--data_root", str(tmp_path / "data"),
                       "--results_dir", str(tmp_path / "results")])
    out = capsys.readouterr().out
    assert rc == 0 and "selected 26 runs" in out and "24 missing data" in out and "TODO    RUN-01 " in out


def test_load_batch_str_and_bytes_keys(tmp_path):
    y1 = write_batch(tmp_path / "a", 10, seed=0, str_keys=True)
    y2 = write_batch(tmp_path / "b", 10, seed=0, str_keys=False)
    x1, yy1, extras1 = load_batch(tmp_path / "a")
    x2, yy2, _ = load_batch(tmp_path / "b")
    assert x1.shape == (10, 3, 32, 32) and x1.dtype == np.uint8
    assert np.array_equal(yy1, y1) and np.array_equal(yy2, y2) and np.array_equal(x1, x2)
    assert "batch_label" in extras1


def test_ground_truth_mask_corrupted_and_cleaned(tmp_path):
    split = make_fake_data_root(tmp_path, n_train=40)
    _, y_clean, _ = load_batch(split / "train_batch")
    # corrupted: flip 8 labels, same order
    y_bad = y_clean.copy()
    bad_idx = np.array([1, 5, 7, 12, 20, 25, 33, 39])
    y_bad[bad_idx] = (y_bad[bad_idx] + 1) % 10
    corrupted = tmp_path / "corrupted"
    write_batch(corrupted / "train_batch", 40, seed=9, labels=y_bad)
    mask = ground_truth_mask(y_bad, corrupted, split)
    assert mask.sum() == 8 and set(np.flatnonzero(mask)) == set(bad_idx)
    # cleaned: drop 6 rows (4 of them corrupted), recorded in metadata.json
    removed = [1, 5, 7, 12, 2, 3]
    kept = np.delete(np.arange(40), removed)
    cleaned = tmp_path / "cleaned"
    write_batch(cleaned / "train_batch", len(kept), seed=9, labels=y_bad[kept])
    (cleaned / "metadata.json").write_text('{"method": "cleanlab", "removed_indices": %s}' % removed)
    mask2 = ground_truth_mask(y_bad[kept], cleaned, split)
    assert mask2 is not None and mask2.sum() == 4
    # clean set itself -> no corruption
    assert ground_truth_mask(y_clean, split, split).sum() == 0


def test_subset_indices_deterministic():
    a = subset_indices(100, 10, seed=3)
    b = subset_indices(100, 10, seed=3)
    assert np.array_equal(a, b) and len(a) == 10 and len(set(a.tolist())) == 10
    assert len(subset_indices(100, None, 0)) == 100 and len(subset_indices(100, 500, 0)) == 100


def test_configs_load_and_csv(tmp_path):
    for name in ("debug", "custom_cnn", "resnet18"):
        cfg = load_config(REPO_ROOT / "configs" / f"{name}.yaml")
        assert cfg["model"] in ("custom_cnn", "resnet18") and cfg["epochs"] >= 1
        assert cfg["split_dir"] == SPLIT_DIR, f"{name}.yaml split_dir must match the Drive folder name"
    csv_path = tmp_path / "results.csv"
    append_csv_row(csv_path, {"run_id": "X", "test_acc": 0.5, "ignored_key": 1})
    append_csv_row(csv_path, {"run_id": "Y", "test_acc": None})
    lines = csv_path.read_text().splitlines()
    assert lines[0].startswith("run_id,") and len(lines) == 3 and lines[1].startswith("X,")


def test_tuning_summaries_match_frozen_configs():
    """The committed tuning summaries must agree with the lr / weight_decay frozen in the configs."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from plot_tuning import read_summary

    for model in ("custom_cnn", "resnet18"):
        rows = read_summary(REPO_ROOT / "results_tuning" / f"summary_{model}.csv")
        cfg = load_config(REPO_ROOT / "configs" / f"{model}.yaml")
        assert len(rows) == 6 and rows[0]["val_acc_final"] >= rows[-1]["val_acc_final"]
        assert (cfg["lr"], cfg["weight_decay"]) == (rows[0]["lr"], rows[0]["weight_decay"]), \
            f"{model}.yaml does not hold the tuning winner lr={rows[0]['lr']} wd={rows[0]['weight_decay']}"


def test_analyze_results_tables():
    """results.csv rows map back to tracker runs; tables are internally consistent."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from analyze_results import cleaner_table, condition_table, load_rows

    rows = load_rows(REPO_ROOT / "results" / "results.csv")
    assert rows and all(r["run_id"].startswith("RUN-") for r in rows)
    by_id = {r["run_id"]: r for r in rows}
    if "RUN-03" in by_id:
        assert (by_id["RUN-03"]["model"], by_id["RUN-03"]["condition"], by_id["RUN-03"]["variant"]) == ("custom_cnn", "LN-10", "cleaned")
    for c in condition_table(rows):
        if c["cleaned"] and c["corrupted"] and c["d_clean"]:
            assert abs(c["d_clean"]["mean"] - (c["cleaned"]["mean"] - c["corrupted"]["mean"])) < 1e-9 or c["cleaned"]["n"] > 1
    for k in cleaner_table(rows):
        assert 0 <= k["precision"] <= 1 and 0 <= k["recall"] <= 1 and k["removed"] >= k["corrupted_removed"]


# ---- torch tests ----------------------------------------------------------------------------
def test_models_output_shape_and_size():
    torch = pytest.importorskip("torch")
    from src.models import build_model, count_params

    x = torch.zeros(2, 3, 32, 32)
    cnn, resnet = build_model("custom_cnn"), build_model("resnet18")
    assert cnn(x).shape == (2, 10) and resnet(x).shape == (2, 10)
    assert 0.5e6 < count_params(cnn) < 3e6
    assert 10e6 < count_params(resnet) < 12e6


def test_end_to_end_tiny_run(tmp_path):
    pytest.importorskip("torch")
    from src.train import run

    make_fake_data_root(tmp_path / "data")
    cfg = load_config(REPO_ROOT / "configs" / "debug.yaml")
    cfg.update(data_root=str(tmp_path / "data"), train_subset=32, valid_subset=16, test_subset=16,
               epochs=1, batch_size=16, device="cpu", num_workers=0)
    run_dir = tmp_path / "results" / "T"
    metrics = run(cfg, run_dir, log=lambda m: None)
    assert metrics["train_size"] == 32 and metrics["epochs"] == 1
    assert 0.0 <= metrics["test_acc"] <= 1.0 and metrics["n_corrupted_in_train"] == 0
    for f in ("metrics.json", "history.json", "test_preds.npy"):
        assert (run_dir / f).exists()
    assert len(np.load(run_dir / "test_preds.npy")) == 16
