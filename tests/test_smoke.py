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

from src.batches import ground_truth_mask, load_batch, subset_indices, tracker_path  # noqa: E402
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
    assert tracker_path("LN-10-S1", "corrupted") == "CIFAR-10-Label_Noise-ALL/Corrupted Datasets/noise_10/seed_0"
    assert tracker_path("ln-30-s3", "cleaned").endswith("noise_30/seed_2/clean_seed_4120123/cleanlab")
    assert tracker_path("LN-30-S2", "random").endswith("noise_30/seed_1/clean_seed_4120123/random")
    with pytest.raises(ValueError):
        tracker_path("SVHN-10-S1", "corrupted")  # not prepared yet
    with pytest.raises(ValueError):
        tracker_path("LN-10-S1", "nope")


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
