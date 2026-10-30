# data/ — local mirror of the Drive folder "CS412 Project Datasets"

Everything in this folder is git-ignored. Download from Drive and keep the **same folder names**,
so the paths in configs/ and in `src/batches.py::tracker_path()` work unchanged (and the same
config works on Colab with `--data_root "/content/drive/MyDrive/CS412 Project Datasets"`).

Minimum for the smoke test and the clean baselines (~186 MB):

```
data/
└── CIFAR-10-Train-Valid-Split (also has original test_batch)/
    ├── split_metadata.json      # seed 1234567, 80/20 -> 40,000 train / 10,000 valid
    ├── train_batch              # 40,000 images
    ├── valid_batch              # 10,000 images
    └── test_batch               # 10,000 images (original CIFAR-10 test set)
```

Add one label-noise dataset to test the corrupted / cleaned / random path (~330 MB):

```
data/
└── CIFAR-10-Label_Noise-ALL/
    ├── Corrupted Datasets/noise_10/seed_0/                       {train_batch, metadata.json}
    └── Cleaned Datasets/noise_10/seed_0/clean_seed_4120123/
        ├── cleanlab/                                             {train_batch, metadata.json}
        └── random/                                               {train_batch, metadata.json}
```

`detectors/`, `pred_probs.npy` and `detector_config.json` are NOT needed for training.

Tracker IDs map to folders like this: `LN-<rate>-S<k>` -> `noise_<rate>/seed_<k-1>`
(S1 = seed_0, S2 = seed_1, S3 = seed_2).
