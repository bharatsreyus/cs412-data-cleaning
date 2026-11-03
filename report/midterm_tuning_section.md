# Hyper-parameter selection (midterm report draft, models workstream)

## Protocol

Both models are trained under one **fixed training budget** so that every accuracy difference in the
main experiments comes from the data (corrupted vs. cleaned vs. random removal), not from re-tuning.
The budget was chosen once, before any experiment run, as follows:

- **Data:** the clean CIFAR-10 training split (40,000 images); scored on the held-out validation split
  (10,000 images). The 10,000-image test set was never evaluated during tuning.
- **Fixed by design:** SGD with Nesterov momentum 0.9, cosine learning-rate schedule, batch size 128,
  random-crop (pad 4) + horizontal-flip augmentation, mixed precision, 30 epochs, seed 1.
- **Searched:** a full grid of learning rate ∈ {0.02, 0.05, 0.1} × weight decay ∈ {5·10⁻⁴, 10⁻³},
  i.e. 6 runs per model, 12 runs in total (Google Colab GPU; ≈0.4 min per CNN run, ≈1.1 min per ResNet-18 run).
- **Selection rule:** highest validation accuracy at the final epoch (the quantity we will report for
  every experiment run; see the note on best-vs-final epoch below).

## Results (validation accuracy %, final epoch)

| model | lr 0.02 / wd 5e-4 | lr 0.02 / wd 1e-3 | lr 0.05 / wd 5e-4 | lr 0.05 / wd 1e-3 | lr 0.1 / wd 5e-4 | lr 0.1 / wd 1e-3 |
|---|---|---|---|---|---|---|
| Custom CNN (1.15 M params) | 89.88 | 90.28 | 90.70 | 91.26 | **91.55** | 91.34 |
| ResNet-18 (11.2 M params) | 91.77 | 92.51 | 92.06 | **93.05** | 91.75 | 92.01 |

**Frozen budgets:**

| model | learning rate | weight decay | val. acc. (final / best epoch) | margin over runner-up |
|---|---|---|---|---|
| Custom CNN | 0.1 | 5·10⁻⁴ | 91.55 % / 91.58 % (epoch 29) | +0.21 pt |
| ResNet-18 | 0.05 | 10⁻³ | 93.05 % / 93.14 % (epoch 29) | +0.54 pt |

## What the grid shows

- **The small CNN wants the largest learning rate.** Averaged over weight decay, validation accuracy rises
  monotonically with lr (90.08 → 90.98 → 91.44 %); weight decay matters little (90.71 vs 90.96 % on average).
- **ResNet-18 prefers the middle learning rate and the stronger weight decay.** lr 0.1 is the worst setting
  for it (91.88 % on average vs 92.56 % at lr 0.05), and wd 10⁻³ beats 5·10⁻⁴ in all three lr columns (+0.66 pt
  on average). The larger model over-fits more (train accuracy ≈ 99.5 % by epoch 30), so it benefits from more
  regularisation.
- **30 epochs is enough.** For both winners the best validation epoch is 29 and the final epoch is within
  0.1 pt of it; the curves have plateaued (Figure 3). We therefore report the final-epoch accuracy in all
  experiments rather than an early-stopped "best epoch", which would otherwise leak validation information into
  the reported number.
- **Limitation.** Tuning used a single seed. The 0.2–0.5 pt margins between the top configurations are of the
  same order as seed-to-seed variation on CIFAR-10, so the exact winner is not a strong claim — but the choice
  only needs to be *reasonable and fixed*: the same budget is applied to every corrupted / cleaned / random
  variant, which is what makes the main comparison fair.

## Figures

- **Figure 1 – `fig_tuning_grid`**: lr × weight-decay heat-map of final-epoch validation accuracy per model;
  the chosen cell is outlined.
- **Figure 2 – `fig_tuning_ranked`**: all 12 runs ranked; orange = frozen configuration, tick = best epoch.
- **Figure 3 – `fig_tuning_convergence`**: train / validation accuracy per epoch for the two frozen configurations.

Suggested caption for Figure 1: *"Grid search over learning rate and weight decay on the clean CIFAR-10 split
(validation accuracy at epoch 30, seed 1; all other training settings fixed). The outlined cell is the budget
frozen for all subsequent experiments with that model. The test set was not used."*

Reproduce: `python scripts/tune.py --config configs/<model>.yaml` then `python scripts/plot_tuning.py`
(repository `cs412-data-cleaning`, raw per-run outputs in Drive `cs412-results/tuning/`).
