# Full CPU development results
The grid contains 12 complete fits for seeds 42, 123, and 2026. All fits used the same 600 training originals and 150 selection originals. The frozen full protocol used 16 epochs at most and stopped after four non-improving selection epochs. The best checkpoint maximizes the lower of subtle and strong macro F1, then ordinary F1, then earliest epoch. Every regime contributes 750 selection predictions per fit. The calibration and final roles were excluded. Values with a dispersion are mean +/- sample SD across three training seeds on one split.
## Selection metrics by corruption regime
### Ordinary
| Configuration | Accuracy | Macro precision | Macro recall | Macro F1 | Raw ECE | Brier | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| R0 Ordinary-only residual | 0.830 +/- 0.104 | 0.831 +/- 0.107 | 0.830 +/- 0.104 | 0.817 +/- 0.115 | 0.021 +/- 0.005 | 0.200 +/- 0.099 | 0.333 +/- 0.154 |
| R1 Multi-severity residual | 0.765 +/- 0.019 | 0.749 +/- 0.026 | 0.765 +/- 0.019 | 0.753 +/- 0.025 | 0.039 +/- 0.006 | 0.271 +/- 0.027 | 0.462 +/- 0.064 |
| R5 Multi-scale residual | 0.773 +/- 0.110 | 0.764 +/- 0.123 | 0.773 +/- 0.110 | 0.757 +/- 0.120 | 0.056 +/- 0.029 | 0.279 +/- 0.130 | 0.525 +/- 0.263 |
| R6 192 px residual | 0.978 +/- 0.004 | 0.979 +/- 0.004 | 0.978 +/- 0.004 | 0.978 +/- 0.004 | 0.024 +/- 0.007 | 0.033 +/- 0.007 | 0.069 +/- 0.010 |

### Subtle
| Configuration | Accuracy | Macro precision | Macro recall | Macro F1 | Raw ECE | Brier | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| R0 Ordinary-only residual | 0.739 +/- 0.107 | 0.772 +/- 0.091 | 0.739 +/- 0.107 | 0.736 +/- 0.109 | 0.038 +/- 0.008 | 0.326 +/- 0.104 | 0.633 +/- 0.193 |
| R1 Multi-severity residual | 0.740 +/- 0.011 | 0.735 +/- 0.020 | 0.740 +/- 0.011 | 0.732 +/- 0.017 | 0.046 +/- 0.006 | 0.313 +/- 0.017 | 0.544 +/- 0.044 |
| R5 Multi-scale residual | 0.755 +/- 0.126 | 0.749 +/- 0.136 | 0.755 +/- 0.126 | 0.741 +/- 0.134 | 0.054 +/- 0.025 | 0.311 +/- 0.150 | 0.583 +/- 0.296 |
| R6 192 px residual | 0.971 +/- 0.012 | 0.971 +/- 0.012 | 0.971 +/- 0.012 | 0.971 +/- 0.012 | 0.039 +/- 0.004 | 0.048 +/- 0.008 | 0.099 +/- 0.013 |

### Strong
| Configuration | Accuracy | Macro precision | Macro recall | Macro F1 | Raw ECE | Brier | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| R0 Ordinary-only residual | 0.839 +/- 0.106 | 0.836 +/- 0.112 | 0.839 +/- 0.106 | 0.824 +/- 0.118 | 0.024 +/- 0.007 | 0.183 +/- 0.099 | 0.291 +/- 0.143 |
| R1 Multi-severity residual | 0.756 +/- 0.019 | 0.743 +/- 0.021 | 0.756 +/- 0.019 | 0.743 +/- 0.024 | 0.039 +/- 0.008 | 0.286 +/- 0.031 | 0.492 +/- 0.075 |
| R5 Multi-scale residual | 0.774 +/- 0.105 | 0.768 +/- 0.115 | 0.774 +/- 0.105 | 0.756 +/- 0.117 | 0.053 +/- 0.044 | 0.289 +/- 0.125 | 0.549 +/- 0.246 |
| R6 192 px residual | 0.974 +/- 0.001 | 0.975 +/- 0.001 | 0.974 +/- 0.001 | 0.974 +/- 0.001 | 0.021 +/- 0.002 | 0.038 +/- 0.002 | 0.075 +/- 0.003 |

## Training behavior
| Arm | Selected / completed epoch by seed (42, 123, 2026) | First-epoch ordinary selection F1 | Selected ordinary train F1 | Selected ordinary selection F1 | Mean F1 gap |
|---|---|---:|---:|---:|---:|
| R0 | 15/16, 6/10, 16/16 | 0.631 | 0.829 | 0.817 | +0.012 |
| R1 | 10/14, 9/13, 6/10 | 0.538 | 0.760 | 0.753 | +0.007 |
| R5 | 2/6, 9/13, 16/16 | 0.545 | 0.755 | 0.757 | -0.002 |
| R6 | 13/16, 10/14, 10/14 | 0.586 | 0.975 | 0.978 | -0.004 |

Training curves report a fixed ordinary training panel per epoch alongside the optimization loss on the actual training mix. Selection metrics are tracked for all three conditions every epoch. A high ordinary training score and persistent ordinary selection gap are consistent with overfitting to the training distribution. Poor subtle scores and a change in corruption severity indicate a generalization gap across conditions. A plateau or early stop does not by itself identify underfitting. Checkpoint selection may favor a later or earlier epoch than the one with maximum ordinary F1. The saved curves retain both traces.
## Matched comparisons and seed consistency
| Arm vs parent | Regime | Delta F1 at seeds 42 / 123 / 2026 | Mean +/- SD | Paired source bootstrap 95% interval |
|---|---|---|---:|---:|
| R1 vs R0 | ordinary | -0.013 / +0.036 / -0.215 | -0.064 +/- 0.133 | -0.079 to -0.048 |
| R1 vs R0 | subtle | +0.026 / +0.098 / -0.136 | -0.004 +/- 0.120 | -0.024 to +0.016 |
| R1 vs R0 | strong | -0.022 / +0.012 / -0.235 | -0.082 +/- 0.134 | -0.099 to -0.064 |
| R5 vs R1 | ordinary | -0.087 / -0.057 / +0.156 | +0.004 +/- 0.133 | -0.012 to +0.020 |
| R5 vs R1 | subtle | -0.095 / -0.042 / +0.164 | +0.009 +/- 0.137 | -0.007 to +0.025 |
| R5 vs R1 | strong | -0.069 / -0.053 / +0.161 | +0.013 +/- 0.128 | -0.003 to +0.029 |
| R6 vs R1 | ordinary | +0.238 / +0.192 / +0.246 | +0.225 +/- 0.029 | +0.211 to +0.241 |
| R6 vs R1 | subtle | +0.259 / +0.222 / +0.234 | +0.239 +/- 0.019 | +0.225 to +0.254 |
| R6 vs R1 | strong | +0.243 / +0.204 / +0.248 | +0.232 +/- 0.024 | +0.216 to +0.247 |
| R6 vs R0 | ordinary | +0.225 / +0.228 / +0.031 | +0.161 +/- 0.113 | +0.148 to +0.176 |
| R6 vs R0 | subtle | +0.286 / +0.321 / +0.099 | +0.235 +/- 0.119 | +0.216 to +0.254 |
| R6 vs R0 | strong | +0.221 / +0.216 / +0.013 | +0.150 +/- 0.119 | +0.138 to +0.161 |

Multi-severity training changed subtle macro F1 by -0.004 versus the ordinary-only full reference. The pilot used a smaller cohort and a shorter budget. A comparison between pilot and full results cannot isolate training duration.
Higher resolution improved subtle F1 in 3/3 matched seeds relative to R1. Both arms use the same source canvases and severity distribution. The paired source bootstrap holds weights fixed and is descriptive after model selection on these groups.
## Subtle JPEG and clean-image errors
- **R0.** Subtle JPEG recall was 46.2%. Its most frequent JPEG error was Clean (220/450 across the three fits). 22.9% of subtle-panel clean controls were classified as corrupted, most often as JPEG (81/450).
- **R1.** Subtle JPEG recall was 52.4%. Its most frequent JPEG error was Clean (156/450 across the three fits). 63.3% of subtle-panel clean controls were classified as corrupted, most often as JPEG (232/450).
- **R5.** Subtle JPEG recall was 63.6%. Its most frequent JPEG error was Clean (74/450 across the three fits). 60.9% of subtle-panel clean controls were classified as corrupted, most often as JPEG (182/450).
- **R6.** Subtle JPEG recall was 99.1%. Its most frequent JPEG error was Clean (4/450 across the three fits). 8.9% of subtle-panel clean controls were classified as corrupted, most often as Low light (36/450).

The three runs reuse the same 150 selection source groups, so the 450 predictions per class are not independent. The JPEG-quality table stratifies recorded predictions by generator quality. A quality-dependent pattern can motivate a development experiment. The table does not establish the causal contribution of image content, block artifacts or resize.
## Efficiency and target status
| Arm | Parameters | Checkpoint bytes | Native P50 ms | Native P95 ms | Optimization seconds | Epoch metric seconds | Peak working set MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| R0 | 40,349 | 177,729 | 3.184 +/- 0.263 | 5.853 +/- 0.572 | 148.466 +/- 74.654 | 66.826 +/- 36.181 | 1468.246 +/- 11.660 |
| R1 | 40,349 | 177,729 | 3.134 +/- 0.040 | 5.619 +/- 0.148 | 74.997 +/- 24.048 | 29.157 +/- 9.897 | 1478.779 +/- 2.717 |
| R5 | 41,429 | 182,337 | 3.202 +/- 0.075 | 5.599 +/- 0.099 | 64.195 +/- 14.156 | 26.073 +/- 4.910 | 1489.573 +/- 16.306 |
| R6 | 40,349 | 177,729 | 3.621 +/- 0.075 | 6.381 +/- 0.278 | 168.434 +/- 38.326 | 78.343 +/- 20.361 | 1726.915 +/- 3.072 |

Native timing starts from encoded development JPEG bytes in memory and includes decode, orientation, RGB conversion, crop and resize, scaling, forward and classification. Disk I/O is excluded. The per-run table also includes a common encoded corruption-canvas timing.
| Arm | Ordinary guardrail | Both shifted F1 targets | Recall in all regimes | Raw ECE in all regimes | All CPU P95 | Parameter cap |
|---|---|---|---|---|---|---|
| R6 | Met | Met | Met | Met | Met | Met |
| R5 | Missed | Missed | Missed | Met | Met | Met |
| R0 | Missed | Missed | Missed | Met | Met | Met |
| R1 | Missed | Missed | Missed | Met | Met | Met |

The ordinary guardrail floor was 0.960, the larger of 0.96 and the new ordinary-only reference minus 0.02. Discrimination and ECE columns describe three-seed regime means. The latency column checks every seed. No calibrated estimates are reported.
## Recommended configuration
**R6 (192 px residual)** ranked first using the predeclared ordinary guardrail and worst-shift criterion. Its ordinary, subtle and strong macro F1 means were 0.978, 0.971 and 0.974. It met the ordinary guardrail on selection data. Any calibration fit or final evaluation requires a separate approval. The 150 calibration groups and the 200 locked final groups remain excluded.
## Evidence index
- [Mean and sample SD for all regimes](three-seed-results.json)
- [Per-run metrics](per-run-metrics.csv), [per-class results](per-class-three-seed.csv), [confusion matrices](all-confusions.json) and [JPEG quality buckets](subtle-jpeg-by-quality.csv)
- [Epoch histories](training-validation-history.csv), [efficiency](efficiency-per-run.csv) and [matched effects](matched-effects.csv)
- [Architecture diagrams](figures/architectures.png), [robustness and efficiency](figures/robustness-efficiency.png), and [subtle per-class recall](figures/subtle-per-class-recall.png)
- R0 [training](figures/training-R0.png) / [confusion](figures/confusions-R0.png) / [raw reliability](figures/reliability-R0.png)
- R1 [training](figures/training-R1.png) / [confusion](figures/confusions-R1.png) / [raw reliability](figures/reliability-R1.png)
- R5 [training](figures/training-R5.png) / [confusion](figures/confusions-R5.png) / [raw reliability](figures/reliability-R5.png)
- R6 [training](figures/training-R6.png) / [confusion](figures/confusions-R6.png) / [raw reliability](figures/reliability-R6.png)
