# Supplementary study · FEI lighting capture conditions

**Objective.** We compared inexpensive classifiers on two lighting capture slots
from the FEI Face Database. Each classifier predicts slot 13 or 14 from a single
image. FindKin's separate identity retrieval system compares a query embedding to
a reference gallery. The FEI results measure capture-slot classification and
provide no estimate of retrieval accuracy. [Dataset and license audit](../docs/fei-original-images-audit.md)

**Protocol.** The experiment used 100 images from 50 subjects, with one view per
slot for each subject. Five seed-42 folds held out ten complete subjects and
20 images per fold. Each model was fit on the other 40 subjects and 80 images.
Each logistic baseline fit its feature scaler using only the training fold. Scores
above 0.5 selected slot 14. The architecture, training period and score cutoff
were fixed for held-out scoring. The earlier audit had examined aggregate
brightness, so the cross-validation is exploratory.

**Models.** The baselines were logistic regressions on global mean luminance or
a normalized 16-bin luminance histogram. The CNN used 48 × 36 grayscale input,
three padded 3 × 3 convolutions (8, 16, 16 channels), ReLU, two average-pooling
layers, adaptive 2 × 2 average pooling and a one-logit linear head. Its 3,633
parameters were trained with binary cross-entropy on logits and AdamW
(learning rate 0.002, weight decay 0.0001, batch size 16, 24 epochs).

| Model | Accuracy (%) | Macro F1 (%) | Median CPU latency (ms) | Saved bytes |
| --- | ---: | ---: | ---: | ---: |
| Mean luminance | 70.0 ± 8.7 | 69.4 ± 9.1 | 0.446 ± 0.032 | 1,361 |
| Luminance histogram | 74.0 ± 6.5 | 73.8 ± 6.3 | 0.434 ± 0.023 | 1,857 |
| Lighting CNN | 76.0 ± 10.8 | 75.0 ± 11.5 | 0.595 ± 0.162 | 18,407 |

Accuracy and F1 are fold means ± sample standard deviation. Latency is the
mean ± sample standard deviation of the fold medians for batch-one CPU model
calls, excluding image preparation. Size is the serialized checkpoint per fold.

**Interpretation.** The CNN hit 47/50 slot-13 images and 29/50 slot-14 images.
The histogram hit 41/50 and 33/50, respectively. The CNN made six more correct
slot-13 decisions and four fewer correct slot-14 decisions, so it gained two
overall while slot-14 recall fell from 66% to 58%. A dark slot-13 image and a
bright slot-14 image were misclassified by both methods. The labels describe
capture conditions, and subject-disjoint evaluation within this archive leaves
camera and acquisition protocol shared across folds. Neither score was validated
against FindKin retrieval failures on representative images. Consequently no
frontend model or operational warning threshold was selected.

[Full results, graphs and reproduction commands](../docs/fei-capture-condition-results.md)
