# Target-driven image-quality classification

## Study design

This supplementary study evaluates five controlled conditions on flower photographs. The input is a crop and the output is one of clean, blur, low light, JPEG compression or occlusion. R6 was selected on the 150 development selection groups. The freeze records three R6 checkpoints and three checkpoints for each of R0, R1 and R5. The comparator plan was carried forward without model reselection. Source assignment used 600 train, 150 selection, 150 calibration and 200 final originals. The same 200 final originals contribute 1,000 examples per regime.

Each checkpoint received a scalar temperature fitted on 750 ordinary variants from the 150 calibration groups. A single frozen temperature was applied to all regimes. Duplicate clean predictions across regimes are represented by one scored clean variant per model. The evaluation saved 36,000 logical rows and made 31,200 unique scored case decisions across 12 checkpoints.

## Frozen final results

Values are mean +/- sample SD across three fit seeds. The seeds share one final source cohort. P, R and F1 are macro averages. Class support is equal, so accuracy, balanced accuracy and macro/weighted recall coincide. The macro and weighted measures coincide for precision and F1 as well.

| Regime | Model | Accuracy | Macro P | Macro R | Macro F1 | Macro specificity |
|---|---|---:|---:|---:|---:|---:|
| ordinary | R0 | 0.8333 +/- 0.1007 | 0.8366 +/- 0.1040 | 0.8333 +/- 0.1007 | 0.8219 +/- 0.1096 | 0.9583 +/- 0.0252 |
| subtle | R0 | 0.7330 +/- 0.0930 | 0.7765 +/- 0.0809 | 0.7330 +/- 0.0930 | 0.7324 +/- 0.0942 | 0.9333 +/- 0.0232 |
| strong | R0 | 0.8457 +/- 0.0921 | 0.8462 +/- 0.0973 | 0.8457 +/- 0.0921 | 0.8331 +/- 0.1022 | 0.9614 +/- 0.0230 |
| ordinary | R1 | 0.7670 +/- 0.0267 | 0.7496 +/- 0.0385 | 0.7670 +/- 0.0267 | 0.7529 +/- 0.0371 | 0.9417 +/- 0.0067 |
| subtle | R1 | 0.7343 +/- 0.0124 | 0.7327 +/- 0.0316 | 0.7343 +/- 0.0124 | 0.7274 +/- 0.0246 | 0.9336 +/- 0.0031 |
| strong | R1 | 0.7560 +/- 0.0213 | 0.7398 +/- 0.0267 | 0.7560 +/- 0.0213 | 0.7413 +/- 0.0304 | 0.9390 +/- 0.0053 |
| ordinary | R5 | 0.7687 +/- 0.1152 | 0.7601 +/- 0.1321 | 0.7687 +/- 0.1152 | 0.7505 +/- 0.1264 | 0.9422 +/- 0.0288 |
| subtle | R5 | 0.7510 +/- 0.1271 | 0.7460 +/- 0.1433 | 0.7510 +/- 0.1271 | 0.7362 +/- 0.1358 | 0.9377 +/- 0.0318 |
| strong | R5 | 0.7690 +/- 0.1091 | 0.7636 +/- 0.1221 | 0.7690 +/- 0.1091 | 0.7502 +/- 0.1212 | 0.9423 +/- 0.0273 |
| ordinary | R6 | 0.9710 +/- 0.0101 | 0.9733 +/- 0.0090 | 0.9710 +/- 0.0101 | 0.9706 +/- 0.0105 | 0.9928 +/- 0.0025 |
| subtle | R6 | 0.9647 +/- 0.0084 | 0.9660 +/- 0.0073 | 0.9647 +/- 0.0084 | 0.9642 +/- 0.0087 | 0.9912 +/- 0.0021 |
| strong | R6 | 0.9670 +/- 0.0072 | 0.9692 +/- 0.0060 | 0.9670 +/- 0.0072 | 0.9666 +/- 0.0076 | 0.9918 +/- 0.0018 |

### Calibration

| Regime | Model | ECE raw / calibrated | Brier raw / calibrated | NLL raw / calibrated |
|---|---|---|---|---|
| ordinary | R0 | 0.0174 +/- 0.0037 / 0.0139 +/- 0.0054 | 0.1946 +/- 0.1020 / 0.1948 +/- 0.1022 | 0.3169 +/- 0.1594 / 0.3181 +/- 0.1606 |
| subtle | R0 | 0.0366 +/- 0.0044 / 0.0373 +/- 0.0036 | 0.3369 +/- 0.0960 / 0.3379 +/- 0.0958 | 0.6617 +/- 0.1972 / 0.6588 +/- 0.1897 |
| strong | R0 | 0.0185 +/- 0.0085 / 0.0144 +/- 0.0091 | 0.1755 +/- 0.0913 / 0.1756 +/- 0.0911 | 0.2751 +/- 0.1322 / 0.2768 +/- 0.1336 |
| ordinary | R1 | 0.0347 +/- 0.0122 / 0.0304 +/- 0.0053 | 0.2677 +/- 0.0314 / 0.2652 +/- 0.0333 | 0.4517 +/- 0.0714 / 0.4302 +/- 0.0715 |
| subtle | R1 | 0.0399 +/- 0.0124 / 0.0284 +/- 0.0044 | 0.3194 +/- 0.0193 / 0.3140 +/- 0.0217 | 0.5470 +/- 0.0490 / 0.5268 +/- 0.0480 |
| strong | R1 | 0.0385 +/- 0.0198 / 0.0334 +/- 0.0071 | 0.2792 +/- 0.0404 / 0.2774 +/- 0.0417 | 0.4732 +/- 0.0873 / 0.4510 +/- 0.0906 |
| ordinary | R5 | 0.0468 +/- 0.0224 / 0.0342 +/- 0.0138 | 0.2841 +/- 0.1371 / 0.2814 +/- 0.1330 | 0.5204 +/- 0.2752 / 0.5054 +/- 0.2591 |
| subtle | R5 | 0.0482 +/- 0.0309 / 0.0304 +/- 0.0128 | 0.3204 +/- 0.1587 / 0.3156 +/- 0.1530 | 0.5866 +/- 0.3102 / 0.5719 +/- 0.2959 |
| strong | R5 | 0.0510 +/- 0.0260 / 0.0351 +/- 0.0124 | 0.2925 +/- 0.1333 / 0.2879 +/- 0.1280 | 0.5423 +/- 0.2664 / 0.5250 +/- 0.2506 |
| ordinary | R6 | 0.0234 +/- 0.0050 / 0.0100 +/- 0.0045 | 0.0398 +/- 0.0098 / 0.0391 +/- 0.0116 | 0.0774 +/- 0.0129 / 0.0651 +/- 0.0177 |
| subtle | R6 | 0.0352 +/- 0.0106 / 0.0093 +/- 0.0029 | 0.0570 +/- 0.0088 / 0.0508 +/- 0.0122 | 0.1091 +/- 0.0131 / 0.0884 +/- 0.0198 |
| strong | R6 | 0.0207 +/- 0.0024 / 0.0131 +/- 0.0039 | 0.0429 +/- 0.0064 / 0.0442 +/- 0.0077 | 0.0802 +/- 0.0067 / 0.0726 +/- 0.0114 |

R6 temperatures in seed order 42, 123, and 2026 were 0.54599, 0.73361, 0.57498. Scaling preserves the winning class. ECE uses ten equal-width top-label confidence bins. Brier is the mean sum of squared error over five classes. R6 calibrated NLL decreased in all three regimes, while strong Brier increased slightly.

## Targets

| Target | Scope | Measured | Criterion | Result |
|---|---|---:|---:|---|
| Macro recall | ordinary | 0.971 | >= 0.9 | Achieved |
| Calibrated ECE | ordinary | 0.010048 | <= 0.1 | Achieved |
| Macro F1 | ordinary | 0.97055 | >= 0.96 | Achieved |
| Macro recall | subtle | 0.96467 | >= 0.9 | Achieved |
| Calibrated ECE | subtle | 0.0093385 | <= 0.1 | Achieved |
| Macro F1 | subtle | 0.96423 | >= 0.75 | Achieved |
| Macro recall | strong | 0.967 | >= 0.9 | Achieved |
| Calibrated ECE | strong | 0.01309 | <= 0.1 | Achieved |
| Macro F1 | strong | 0.96657 | >= 0.75 | Achieved |
| Parameters | maximum across R6 seeds | 40349 | <= 25000000 | Achieved |
| Native CPU P95, ms | maximum across R6 seeds, development timing | 6.5977 | <= 100 | Achieved |

The R6 latency criterion uses each seed and is scoped to the frozen native development benchmark. This begins with encoded JPEG bytes in memory and includes decode, orientation, cropping, resize, normalization and class decision. Disk I/O is excluded. The largest P95 among the three R6 seeds is 6.60 ms. Checkpoints have 40,349 parameters and weigh 177,729 bytes each.

## Error patterns and interpretation

Subtle R6 class recall was 99.7% for JPEG, 100.0% for blur, and 96.5% for low light. Clean controls had 86.3% recall. Retaining a 192-pixel input preserves more local structure than resampling the same corruption canvas to 128 pixels. The matched R6?R1 comparison evaluates the full resolution effect. It does not isolate the role of the JPEG grid or identify a biological or operational mechanism.

The failure galleries show the imposed transformation, model prediction, and recorded calibrated confidence. High-confidence errors remain important even when the average ECE is small. Grad-CAM overlays use development selection images. Those overlays show spatial support for a predicted logit and do not establish a causal explanation. Earlier and new Flowers cohorts used different source groups and severity settings. The historical figure is context rather than a paired test.

## Evidence

- [Complete per-run metrics](../03_Metrics/per-run-metrics.csv), [three-seed summaries](../03_Metrics/three-seed-comparison.csv), and [per-class metrics](../03_Metrics/per-class-three-seed.csv)
- [Target dashboard](../06_Figures/10_Target_Dashboard/R6-targets.pdf), [accuracy-efficiency comparison](../06_Figures/07_Efficiency/pareto.pdf), and [held-out robustness](../06_Figures/05_Robustness_and_Ablation/three-seed-and-paired.pdf)
- [Example and failure galleries](../07_Examples/FAILURE_CASES.md) and [creator attributions](../08_Datasets/visual-attribution.csv)
- [Freeze](../09_Reproducibility/final/freeze.json) and [opening receipt](../09_Reproducibility/final/opening-receipt.json)
- [Executed notebook](../02_Notebooks/Target_Driven_Final_Analysis.ipynb)

The locked outcomes apply to isolated synthetic corruptions in this Flowers cohort and one group split. Natural and combined degradations, person photographs, and downstream face retrieval were outside this evaluation.
