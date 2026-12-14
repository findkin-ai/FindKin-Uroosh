# FEI capture-condition classification

The lightweight CNN achieved **76.0% mean accuracy**, two percentage points above
the luminance histogram. The CNN had the largest accuracy variation across
folds, and the histogram recovered more slot-14 images. These results support
classification of two FEI acquisition slots on this pilot and are insufficient
to validate a FindKin image-quality warning.

## Data and protocol

The experiment uses the 100 verified slot-13 and slot-14 images in the local FEI
Original Images Part 1 archive. Each of 50 subjects contributes one image per
slot. The preserved seed-42 manifest assigns ten subjects to each of five held-out
folds. Each model trains on 80 images from the other 40 subjects and scores
20 held-out images per fold. Every sample has one held-out score per model.
See the [dataset audit](fei-original-images-audit.md) for provenance, consent
limitations, and the scope of the capture-slot labels.

- **Mean luminance** standardizes one grayscale feature and fits logistic
  regression with fixed `C=1`.
- **Luminance histogram** uses the same fitting procedure on 16 normalized
  full-frame grayscale bins.
- **Lighting CNN** uses 48 × 36 grayscale frames, three convolution layers
  with 8, 16, and 16 channels, two average-pooling layers, adaptive 2 × 2
  pooling and a single logit. It uses binary cross-entropy, AdamW at
  learning rate 0.002, batch size 16, and 24 fixed epochs. Fold seeds are
  42 through 46. No pretrained weights were used.

All model fitting and the logistic models’ feature scaling took place inside
the training folds. The score threshold of 0.5 was fixed without fitting a
cutoff on held-out samples. The CNN was scored after epoch 24, and the
[training curves](../results/supplementary/fei/training-curves.png)
record training-fold loss and accuracy only. Its mean training loss went from
0.690 at epoch 1 to 0.485 at epoch 24, and its mean training accuracy reached
76.25%. The comparison was exploratory because the prior dataset audit had
already seen aggregate luminance from both slots.

## Held-out classification metrics

Mean ± sample standard deviation across the five folds, in percentage points.
Precision, recall and F1 give both classes equal weight. The folds contain
the same number of examples per class, so mean accuracy equals macro recall.

| Model | Accuracy | Macro F1 | Macro precision | Macro recall |
| --- | ---: | ---: | ---: | ---: |
| Mean luminance | 70.0 ± 8.7 | 69.4 ± 9.1 | 71.3 ± 8.3 | 70.0 ± 8.7 |
| Luminance histogram | 74.0 ± 6.5 | 73.8 ± 6.3 | 75.5 ± 8.3 | 74.0 ± 6.5 |
| Lighting CNN | 76.0 ± 10.8 | 75.0 ± 11.5 | 79.9 ± 11.0 | 76.0 ± 10.8 |

These standard deviations describe fold variability. The two-point accuracy
gain over the histogram amounts to two additional correct classifications out
of 100, with a trade-off by class.

### Pooled confusion counts

Rows are true slots and columns are predicted slots, both ordered 13, 14.

| Model | 13 → 13 | 13 → 14 | 14 → 13 | 14 → 14 |
| --- | ---: | ---: | ---: | ---: |
| Mean luminance | 40 | 10 | 20 | 30 |
| Luminance histogram | 41 | 9 | 17 | 33 |
| Lighting CNN | 47 | 3 | 21 | 29 |

The CNN achieved higher slot-13 recall than the histogram (94% versus 82%)
and lower slot-14 recall (58% versus 66%). See the
[confusion matrices](../results/supplementary/fei/confusion-matrices.png)
and [per-fold metrics](../results/supplementary/fei/metrics.json).

## Representative errors

The [failure plots](../results/supplementary/fei/failure-cases.png)
show luminance histograms without photographs. Cases were selected by largest
distance from the fixed decision point among the errors for each model and true
class. Model scores are shown on their own scales without a calibration claim.

- **F2-061**, a true slot-13 image, averaged **60.40 / 255**. All three predicted
  slot 14. The CNN assigned slot 14 a score of **0.876**.
- **F4-008**, a true slot-14 image, averaged **141.76 / 255**. All three
  predicted slot 13. The CNN’s slot-14 score was **0.251**.
- **F3-056**, a true slot-14 image, averaged **76.98 / 255**. The histogram’s
  slot-14 score was **0.012**. The mean baseline and CNN both correctly
  predicted slot 14.

All three models made the same error on 14 images. The bright slot-14 and
dark slot-13 examples illustrate why slot membership gives limited evidence
about actual underexposure. See the
[case records](../results/supplementary/fei/failure-cases.json).

## CPU benchmark

Timings are fold means ± sample standard deviation of single-image model-call
medians and 95th percentiles. They exclude image reads, decoding, resizing and
feature extraction. Timings include the trained scaler and predict-proba call
for logistic models, and CPU forward pass with sigmoid for the CNN. Each of
the five restored checkpoints received 30 warm-up calls and 250 timed calls.
PyTorch used two CPU threads.

| Model | Trainable parameters | Median latency (ms) | P95 latency (ms) | Saved bytes per fold |
| --- | ---: | ---: | ---: | ---: |
| Mean luminance | 2 | 0.446 ± 0.032 | 0.894 ± 0.278 | 1,361 |
| Luminance histogram | 17 | 0.434 ± 0.023 | 0.880 ± 0.229 | 1,857 |
| Lighting CNN | 3,633 | 0.595 ± 0.162 | 1.305 ± 0.460 | 18,407 |

Saved file sizes include serialization overhead and use joblib for the
logistic models and a PyTorch state dict for the CNN. The runtime and exact
architecture are recorded in [config.json](../results/supplementary/fei/config.json).

## Implications for FindKin

A useful upload warning needs to flag images whose lighting makes them unsuitable
for retrieval. FEI slot membership is a proxy for an acquisition condition, and
the study measured no relationship between these classifier scores and FindKin
retrieval outcomes. The CNN missed 21 of 50 slot-14 images, its higher overall
accuracy came from recognizing slot 13 more often, and the cohort uses a
controlled background and camera setup.

A defensible advisory would require independent, authorized FindKin-like images
with quality judgments or observed retrieval degradation, plus a threshold
chosen on separate validation data. A low-cost luminance rule and the histogram
would be natural comparisons for that evaluation. The current study supports
neither a warning threshold nor an automatic rejection rule.

## Reproduce and verify

Use the existing scientific Python environment and the audited FEI manifest.
Choose a fresh output directory.

```powershell
$FindKinPython = "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"
& $FindKinPython -B -m scripts.fei_lighting_experiment --output outputs/fei-capture-condition/v2-reproduction
```

The [public summary](../results/supplementary/fei) contains configuration, aggregate results and derived histogram plots. The original private run contains
the run configuration with code and split digests, 15 checkpoints with hashes,
300 out-of-fold predictions, per-fold metrics, training histories and plots.
Every checkpoint was reloaded and produced the same predictions as the
in-memory model. An independent check reconstructed the metrics from the
prediction CSV and verified all 15 checkpoint hashes. A fresh-process rerun
reproduced the prediction CSV, failure-case records, pooled metrics and training
histories exactly. CPU timings were measured separately and vary between runs.
The artifacts contain
aggregate figures and numeric results. The original FEI photographs remain
in the local data directory under the provider’s research terms.
