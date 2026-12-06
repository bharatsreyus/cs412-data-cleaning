"""The full run table of the study, generated instead of typed.

First batch (the tracker's Training sheet): RUN-01 = Custom CNN clean baseline, then for each dataset in
tracker order (LN-10-S1..S3, LN-30-S1..S3, SVHN-10-S1..S3, SVHN-30-S1..S3) three runs: corrupted, cleaned,
random. ResNet-18 starts at RUN-38 with the same layout (RUN-38..RUN-74).
Second batch (final report, seeds S4..S6 = Drive seed_3..seed_5): same layout, Custom CNN RUN-75..RUN-110,
ResNet-18 RUN-111..RUN-146. Extra clean-baseline seeds are RUN-01-S2..RUN-01-S6 and RUN-38-S2..RUN-38-S6.
Total: 2 models x (6 baselines + 24 datasets x 3 variants) = 156 runs.
"""
from __future__ import annotations

from dataclasses import dataclass

from .batches import ALL_DATASET_IDS, ALL_SEED_TAGS, DATASET_IDS, EXTRA_DATASET_IDS, VARIANTS, parse_dataset_id, tracker_path

MODELS = (("custom_cnn", "Custom CNN", "configs/custom_cnn.yaml", 1),
          ("resnet18", "ResNet-18", "configs/resnet18.yaml", 38))
EXTRA_BASE = {"custom_cnn": 75, "resnet18": 111}      # first run ID of the second batch, per model
BASELINE_SEEDS = tuple(range(1, len(ALL_SEED_TAGS) + 1))   # (1, ..., 6)
VARIANT_LABEL = {"corrupted": "Corrupted", "cleaned": "Cleaned", "random": "Random removal"}
SPLIT_DIR = "CIFAR-10-Train-Valid-Split (also has original test_batch)"


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    model: str
    config: str
    dataset_id: str | None      # None = clean baseline
    variant: str | None
    seed: int
    train_dir: str
    label: str

    @property
    def family(self) -> str:
        return "clean" if self.dataset_id is None else parse_dataset_id(self.dataset_id)[0]


def all_runs(baseline_seeds=BASELINE_SEEDS) -> list[RunSpec]:
    """Every run of the study: per model, baselines, first-batch datasets x variants, second batch."""
    runs = []
    for model, model_label, config, base in MODELS:
        for s in baseline_seeds:
            rid = f"RUN-{base:02d}" + (f"-S{s}" if s != 1 else "")
            runs.append(RunSpec(rid, model, config, None, None, s, SPLIT_DIR, f"{model_label} | clean"))
        for first_id, dataset_ids in ((base + 1, DATASET_IDS), (EXTRA_BASE[model], EXTRA_DATASET_IDS)):
            for d_i, dataset_id in enumerate(dataset_ids):
                seed = parse_dataset_id(dataset_id)[2]          # training seed = dataset seed number
                for v_i, variant in enumerate(VARIANTS):
                    rid = f"RUN-{first_id + 3 * d_i + v_i:02d}"
                    runs.append(RunSpec(rid, model, config, dataset_id, variant, seed, tracker_path(dataset_id, variant),
                                        f"{model_label} | {dataset_id} - {VARIANT_LABEL[variant]}"))
    return runs


def select_runs(runs, models=None, seeds=None, families=None, variants=None, run_ids=None):
    """Filter the run list. Every argument is an iterable or None (= no filter)."""
    models = set(models) if models else None
    seeds = set(int(s) for s in seeds) if seeds else None
    families = set(f.upper() for f in families) if families else None
    variants = set(variants) if variants else None
    run_ids = set(run_ids) if run_ids else None
    out = []
    for r in runs:
        if models and r.model not in models:
            continue
        if seeds and r.seed not in seeds:
            continue
        if families and r.family.upper() not in families and not (r.dataset_id is None and "CLEAN" in families):
            continue
        if variants and (r.variant not in variants) and not (r.dataset_id is None and "clean" in variants):
            continue
        if run_ids and r.run_id not in run_ids:
            continue
        out.append(r)
    return out


def seed_major(runs):
    """Order so that a complete grid at seed 1 finishes before anything at seed 2, etc.
    Within a seed: baselines first, then LN before SVHN, CNN before ResNet for each dataset."""
    model_rank = {m[0]: i for i, m in enumerate(MODELS)}
    ds_rank = {d: i for i, d in enumerate(ALL_DATASET_IDS)}
    var_rank = {v: i for i, v in enumerate(VARIANTS)}

    def key(r: RunSpec):
        return (r.seed, 0 if r.dataset_id is None else 1, ds_rank.get(r.dataset_id, -1),
                var_rank.get(r.variant, -1), model_rank[r.model])

    return sorted(runs, key=key)
