# Results (midterm report draft, models workstream) — all 78 runs, 3 seeds

## Setup recap

- 2 models (Custom CNN, 1.15 M params; ResNet-18, 11.2 M params), each with one frozen training budget
  (see the tuning section). 30 epochs, final-epoch model evaluated once on the untouched 10,000-image test set.
- 4 corruptions of the 40,000-image training split: wrong labels at 10 % / 30 % (cleaned with **Cleanlab**) and
  SVHN digit images injected in place of 10 % / 30 % of the images, labels unchanged (cleaned with **Isolation Forest**,
  contamination set to the true rate).
- For every corrupted set, three training sets: **corrupted** (as is), **cleaned** (rows flagged by the cleaner removed),
  **random removal** (the same number of rows removed at random — the control that separates "removed the right rows"
  from "removed rows").
- 3 dataset seeds × paired training seeds (S1/S2/S3); every cell below is mean ± std over the 3 seeds.
  78 runs in total (26 per seed), all on Google Colab GPUs; the clean baselines use 3 training seeds as well.
- Source of truth: `results/results.csv` (one row per run with commit, config, sizes, accuracies);
  tables and figures regenerate with `python scripts/analyze_results.py`.

## Table 1 — test accuracy (%), mean ± std over 3 seeds

**Custom CNN** — clean baseline 91.14 ± 0.14

| corruption | corrupted | cleaned | random removal | corrupted − clean | cleaned − corrupted | cleaned − random | damage recovered |
|---|---|---|---|---|---|---|---|
| label noise 10 % | 87.04 ± 0.11 | **88.70 ± 0.15** | 85.93 ± 0.17 | −4.10 | **+1.66 ± 0.24** | **+2.78 ± 0.31** | 41 % |
| label noise 30 % | 82.34 ± 0.14 | **85.49 ± 0.11** | 78.91 ± 0.32 | −8.80 | **+3.16 ± 0.04** | **+6.59 ± 0.40** | 36 % |
| SVHN images 10 % | **90.60 ± 0.06** | 89.98 ± 0.12 | 89.89 ± 0.04 | −0.54 | −0.62 ± 0.17 | +0.09 ± 0.09 | none |
| SVHN images 30 % | **89.23 ± 0.08** | 87.52 ± 0.07 | 87.09 ± 0.32 | −1.91 | −1.71 ± 0.15 | +0.43 ± 0.32 | none |

**ResNet-18** — clean baseline 92.35 ± 0.46

| corruption | corrupted | cleaned | random removal | corrupted − clean | cleaned − corrupted | cleaned − random | damage recovered |
|---|---|---|---|---|---|---|---|
| label noise 10 % | 89.59 ± 0.15 | **89.76 ± 0.14** | 87.78 ± 0.11 | −2.76 | +0.16 ± 0.25 | **+1.98 ± 0.23** | 6 % |
| label noise 30 % | 84.70 ± 0.30 | **85.98 ± 0.21** | 80.46 ± 0.26 | −7.65 | **+1.28 ± 0.26** | **+5.52 ± 0.41** | 17 % |
| SVHN images 10 % | **92.13 ± 0.13** | 91.57 ± 0.25 | 91.44 ± 0.16 | −0.22 | −0.57 ± 0.13 | +0.12 ± 0.10 | none |
| SVHN images 30 % | **90.83 ± 0.19** | 89.02 ± 0.09 | 88.04 ± 0.21 | −1.52 | −1.81 ± 0.27 | +0.98 ± 0.23 | none |

"cleaned − corrupted" and "cleaned − random" are paired per seed (same dataset seed), then averaged.
"damage recovered" = (cleaned − corrupted) / (clean − corrupted).

## Table 2 — what the cleaners removed (ground truth from the corruption metadata; same data for both models)

| corruption | cleaner | rows removed (of 40,000) | corrupted rows removed (of N) | precision | recall | corrupted rows left: cleaned / random |
|---|---|---|---|---|---|---|
| label noise 10 % (N = 4,000) | Cleanlab | 6,451–6,562 | 3,654–3,670 | 56 % | 91–92 % | 330–346 / 3,319–3,367 |
| label noise 30 % (N = 12,000) | Cleanlab | 14,572–14,640 | 11,116–11,196 | 76 % | 93 % | 804–884 / 7,614–7,707 |
| SVHN images 10 % (N = 4,000) | Isolation Forest | 4,000 | 2,532–2,641 | 63–66 % | 63–66 % | 1,359–1,468 / 3,582–3,608 |
| SVHN images 30 % (N = 12,000) | Isolation Forest | 12,000 | 7,746–7,816 | 65 % | 65 % | 4,184–4,254 / 8,328–8,468 |

Ranges are over the three dataset seeds (`results/summary_cleaners.csv` has every value).

## Findings

1. **Wrong labels are the damaging corruption; injected images are not.** 10 % / 30 % label noise costs 2.8–4.1 /
   7.7–8.8 points of test accuracy. Replacing 10 % / 30 % of the images by SVHN digits (labels unchanged) costs only
   0.2–0.5 / 1.5–1.9 points — both networks largely ignore out-of-distribution images that carry arbitrary labels, and
   the loss is close to what losing that many genuine training images would cost.

2. **Cleanlab helps, and the random-removal control shows it is because it removes the right rows.** Cleaned beats
   random removal of the same number of rows by +2.0 to +6.6 points (5–16 standard deviations), and beats the
   untouched corrupted set by +1.7 / +3.2 points for the CNN and +0.2 / +1.3 points for ResNet-18. Cleanlab finds
   91–93 % of the wrong labels, but its precision is only 56 % at 10 % noise and 76 % at 30 %: it also throws away
   ~2,800–3,500 correctly-labelled images, which is why the recovered share of the damage is partial (36–41 % for the
   CNN, 6–17 % for ResNet-18) and why the gain over random removal is much larger than the gain over no cleaning.

3. **Isolation Forest cleaning lowers accuracy.** Cleaned is below the untouched corrupted set in all four
   model × rate cells (−0.6 to −1.8 points, 4–11 standard deviations) and only marginally above random removal
   (+0.1 to +1.0). With contamination set to the true rate the detector removes exactly N rows, of which only
   63–66 % are SVHN images; it therefore discards 1,400–4,250 genuine CIFAR images to remove images that were
   barely hurting. For this corruption the number of genuine training images left is what drives accuracy:
   corrupted (36k / 28k genuine) > cleaned > random. A detector with higher precision, or a lower contamination
   setting, would be needed for cleaning to pay off here.

4. **The larger model is more robust on its own and benefits less from cleaning.** ResNet-18 loses less to label
   noise than the CNN (−2.8 / −7.7 vs −4.1 / −8.8) and recovers less from Cleanlab (+0.2 / +1.3 vs +1.7 / +3.2);
   the cleaned-vs-random margin is similar for both, so Cleanlab's selection is equally good — the big model simply
   tolerates the remaining noise better.

5. **Late-epoch memorisation at 30 % label noise.** On the 30 %-noise sets the best validation epoch comes early
   (mean 26.8 for corrupted, 25.0 for random removal, over models and seeds) while clean data and the Cleanlab-cleaned
   set peak at the end (29.2 for both): the networks fit the wrong labels in the last, low-learning-rate epochs, and
   cleaning removes that effect. We report the final epoch by protocol (no early stopping on test or validation),
   so the corrupted numbers include it. At 10 % noise and for SVHN injection the effect is within noise.

6. **Seed-to-seed variation** is 0.1–0.3 points in most cells (0.46 for the ResNet-18 clean baseline), so every
   label-noise effect above is far outside noise; the SVHN cleaned-vs-random margins (+0.1 to +1.0) are the only
   small ones.

## Figures

- **Figure A – `fig_results_test_acc`**: test accuracy of corrupted / cleaned / random per corruption and model,
  error bars = std over 3 seeds, dashed line = clean baseline.
- **Figure B – `fig_results_cleaning_effect`**: cleaned − corrupted and cleaned − random per cell; above zero = cleaning helped.
- **Figure C – `fig_results_cleaner_quality`**: precision and recall of Cleanlab and Isolation Forest.

Suggested caption for Figure A: *"Test accuracy (mean ± std over 3 dataset/training seeds) after training each model
under its fixed budget on the corrupted training set, on the set cleaned by Cleanlab (label noise) or Isolation Forest
(SVHN injection), and on the corrupted set with the same number of rows removed at random. Dashed line: clean baseline."*

## Reproducibility note

All 78 runs were produced by `scripts/run_all.py` from the committed configs (seed 1 at commit `a1c4900`, seeds 2–3 at
`9b92bb4`, which differs only in result files); each run folder on Drive holds the resolved config, log, per-epoch history,
metrics and test predictions. The committed `results/results.csv` records the commit, environment and sizes for every run.
