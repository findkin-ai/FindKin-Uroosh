# Target-driven development pilot

Ten completed fits, seed 42, exactly four epochs each. Every arm used the
same 200 development training originals and the same 50 selection
originals. The selection sample has ten originals per species. Each regime
has 250 cases, with 50 per condition. Checkpoints maximize the lower of
subtle and strong selection macro F1, with ordinary macro F1 and earliest
epoch as tie-breakers. None met the ordinary guardrail, so the table ranks
the exploratory candidates by worst-shift macro F1. Calibration and final
groups were excluded from extraction, training, selection, and scoring.

## Ranked selection results

| Arm | Method | Epoch | Ordinary F1 | Subtle F1 | Strong F1 | Ordinary recall | Subtle recall | Strong recall | Subtle raw ECE | Native CPU median ms | Native CPU P95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R6 | Higher resolution | 3 | 0.678 | 0.661 | 0.677 | 0.704 | 0.680 | 0.708 | 0.098 | 4.465 | 7.981 |
| R7 | Learning rate schedule | 3 | 0.641 | 0.619 | 0.650 | 0.680 | 0.652 | 0.692 | 0.161 | 3.754 | 6.766 |
| R0 | Residual reference | 4 | 0.681 | 0.608 | 0.699 | 0.704 | 0.620 | 0.724 | 0.064 | 4.931 | 8.394 |
| R5 | Multi-scale spatial features | 4 | 0.641 | 0.605 | 0.652 | 0.680 | 0.636 | 0.692 | 0.054 | 4.462 | 7.699 |
| R4 | Hard-example sampling | 4 | 0.648 | 0.594 | 0.656 | 0.668 | 0.604 | 0.680 | 0.057 | 4.920 | 8.152 |
| P1 | Partial fine-tuning | 3 | 0.673 | 0.592 | 0.740 | 0.692 | 0.604 | 0.760 | 0.067 | 9.964 | 14.123 |
| R3 | Focal loss | 4 | 0.631 | 0.584 | 0.649 | 0.668 | 0.608 | 0.692 | 0.125 | 4.597 | 7.665 |
| P0 | Pretrained transfer anchor | 3 | 0.677 | 0.564 | 0.699 | 0.700 | 0.572 | 0.728 | 0.110 | 6.829 | 9.477 |
| R1 | Multi-severity training | 2 | 0.553 | 0.498 | 0.562 | 0.576 | 0.520 | 0.588 | 0.061 | 3.434 | 5.734 |
| R2 | Curriculum | 4 | 0.511 | 0.494 | 0.517 | 0.588 | 0.564 | 0.596 | 0.083 | 3.963 | 7.330 |

Recall equals accuracy on these class-balanced panels. The [complete score
table](all-regime-metrics.csv) contains accuracy, macro precision, macro
recall, macro F1, raw ECE, CE and both directions of clean/corrupted confusion
for training and selection. The [per-class table](per-class-metrics.csv)
contains precision, recall and F1 for all classes and regimes. The
[run table](ranked-pilot.csv) includes parameters, state bytes, elapsed
training, native and canonical latency, and peak process working set.
The [epoch table](curve-data.csv) and curve panels report ordinary training
CE and accuracy plus validation CE on three regimes. Training objective
loss is separately recorded for focal loss.

## Matched subtle effects

| Arm | Matched parent | Delta macro F1 | Paired selection-source bootstrap 95% interval |
|---|---|---:|---|
| R1 | R0 | -0.110 | -0.184 to -0.041 |
| R2 | R1 | -0.004 | -0.072 to +0.064 |
| R3 | R1 | +0.086 | +0.024 to +0.152 |
| R4 | R1 | +0.096 | +0.028 to +0.159 |
| R5 | R1 | +0.107 | +0.038 to +0.178 |
| R6 | R1 | +0.163 | +0.101 to +0.221 |
| R7 | R1 | +0.121 | +0.068 to +0.178 |
| P1 | P0 | +0.028 | -0.028 to +0.085 |

The intervals resample 50 source groups with their five associated cases,
holding fitted weights fixed. They describe sample variation on this
selection cohort. They do not quantify variation across training seeds or
correct for screening multiple arms.

- **R1, multi-severity.** Under the short matched budget it lost 0.110
  subtle F1 against R0, and also lowered ordinary and strong F1. Subtle
  low-light recall improved from 0.60 to 0.92 while blur recall dropped from
  0.92 to 0.38. Augmentation changed which classes the model recognized.
- **R2, curriculum.** Ordering the same exposures ordinary-first yielded
  roughly unchanged subtle F1 against R1. Strong F1 fell by 0.045 and raw
  strong ECE rose to 0.151. Reducing subtle cases labeled clean did not
  translate into a general improvement.
- **R3, focal loss.** Improved subtle F1 by 0.086 over R1. Subtle raw ECE
  was 0.125 and low-light cases were labeled clean more often, 18% versus
  4% for R1.
- **R4, hard-example sampling.** Improved subtle F1 by 0.096 over R1 and
  reduced raw strong ECE from 0.113 to 0.075. Subtle blur-to-clean fell from
  8% to 4%, and low-light-to-clean rose from 4% to 8%.
- **R5, multi-scale head.** Improved subtle F1 by 0.107 over R1 and kept raw
  ECE below 0.10 in every regime. Subtle blur-to-clean and low-light-to-clean
  were 0% and 2%, but only 26% of clean controls were correctly recognized.
  This is a clear false-alarm trade-off.
- **R6, 192 px.** Best worst-shift F1 at 0.661. Relative to R1, subtle F1
  improved by 0.163, with 0% blur-to-clean and 4% low-light-to-clean. As a
  complete recipe compared with R0, ordinary F1 was 0.003 lower and strong
  F1 was 0.022 lower. Subtle blur recall rose to 96% and low-light recall
  rose to 86%, versus 92% and 60% for R0. Mild JPEG recall remained 28%.
  The change against R0 includes both augmentation and resolution.
- **R7, cosine.** Improved subtle F1 by 0.121 against R1, with a subtle
  clean recall of only 12% and raw ECE of 0.161. It ranks second by F1
  under the pilot rule, with a substantial confidence and false-alarm cost.
- **P1, partial fine-tuning.** Strong F1 reached 0.740 versus 0.699 for P0.
  The subtle improvement of 0.028 spans zero in the paired interval.
  Partial fine-tuning had the highest native P95 of 14.12 ms.

## Targets and recommended replication

No arm met the 90% macro recall goal, the 75% F1 goal across both shifts,
or the ordinary 0.96 guardrail. The best observed macro recall was 0.760
in the strong panel. The best subtle F1 was 0.661 and the best strong F1
was 0.740, in different arms. R0, R4 and R5 had raw ECE at or below 0.10
in all three regimes. Every architecture was below 25 million parameters
and 100 ms native P95. Native timing uses 100 forwards starting from
encoded native JPEG bytes, including decode, orientation, crop, resize,
normalization, model forward and decision. The canonical benchmark times
transport PNGs representing the altered canvases. Disk I/O is excluded.

Recommend a primary nine-fit replication of R0, R1 and R6 across seeds
42, 123 and 2026. R1 remains the matched parent and tests whether the
weak short-run severity result persists with longer training. Include
R5 for a 12-fit replication if the lower raw ECE and multi-scale pathway
are priorities. Its clean false alarms are the main guardrail. Hold the
fresh calibration role for later calibration and keep the final locked
role sealed. The single selected seed cannot establish robust gain.

Saved fit walls sum to 2.9 minutes across the ten arms. This
excludes process startup and the separate native timing pass. Scaling
optimization and metric-pass time threefold for 600/150 groups and up to
16 epochs gives roughly 16-33 minutes
of measured-equivalent epoch work for nine fits at eight to sixteen
epochs, or 19-39 for twelve. Allow
**20-45 minutes for nine fits** or **25-55 minutes for twelve** for cache
preparation, I/O, process overhead, CPU variability, and training time.
Full train and evaluation runs are pending approval.

Verified 10 selected checkpoints, 40 epoch records, 37,500 archived
development predictions and 60 reconstructed confusion matrices. The
AI341 submission ZIP, main IEEE report and frozen FindKin checkpoint
match their recorded hashes.
