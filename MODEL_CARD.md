# FindKin Model Card

## Submission model: FindKin LFW tuned-v2

- **Architecture and objective.** A three-block CNN with a 2×2 adaptive
  pooling grid, 128-D L2-normalized embeddings, and 159,360 parameters.
  Training used cross-entropy and batch-hard triplet on 2,219 images from
  260 LFW identities. No pretrained checkpoint enters this branch.
- **Data and evaluation.** Original validation uses identity-disjoint
  LFW. The one-time fresh test has 100 enrolled queries, 150 unknowns
  and a 100-image gallery. The separately locked LFW shift uses 80 paired
  enrolled probes from 40 identities with a fixed low-light-plus-blur transform.
- **Intended use and oversight.** Local educational candidate review on
  authorized, aligned photos. Scores express cosine similarity. Require
  independent human review before action. This model is outside scope for
  surveillance, security, emergency searches or consequential identification.
- **Observed quality.** Fresh Rank-1 25%, Rank-5 53%, mAP 0.2887 and
  unknown FAR 6%. The gate accepted three correct enrolled candidates,
  seven wrong enrolled candidates and nine unknown probes. Shifted Rank-1
  was 12.5%; all 80 shifted probes were rejected, yielding zero macro-F1.
- **Calibration.** Fresh ECE was 0.09139. The validation-fitted logistic
  map lost to the constant-validation-prevalence control on Brier loss
  (0.09987 versus 0.09790). Similarity is the displayed score.
- **Compute and trade-offs.** CPU Torch 2.14.1 with four threads; 1.171 ms
  median one-image forward time under the common benchmark, excluding
  preprocessing and gallery search. The measured state was 631.5 KiB.
  Compression variants are development research. At the frozen cutoff,
  channel slimming yielded 88% unknown FAR, so the FP32 model is retained.
- **Limitations and rights.** LFW contains imbalanced, aligned public-figure
  photos with third-party rights. Raw photos, identities and gallery
  embeddings should remain in authorized storage. Generalization to
  unconstrained photos and demographic parity are unverified. Dataset
  preparation uses the checksum-pinned academic download.
- **Reproduction.** [Submission runbook](docs/lfw-compliance.md),
  [frozen selection](results/lfw/tuning-v2/freeze.json),
  [paired shifted result](results/lfw/compliance/locked-shift.json),
  [measured development comparisons](results/lfw/compliance/development-metrics.json)
  and [report appendix](report/lfw-compliance-report.pdf).

## Previous model card notes


## Tuned LFW model

The evaluated follow-up uses 2×2 spatial pooling, a 128-dimensional unit
embedding and a training objective of cross-entropy plus batch-hard triplet
loss. The local demo uses a development gallery, the exact evaluated
weights and the frozen RGB cosine cutoff. Fresh LFW evidence is 25/100
Rank-1, 3/100 correct known accepts and 9/150 unknown accepts. The acceptance results rule out consequential identity decisions. Limit
use to educational candidate retrieval with authorized data and human
review. See the [follow-up report appendix](report/lfw-tuned-report.pdf)
and [evaluation details](docs/lfw-tuned.md).

## Original LFW and synthetic evidence

The current LFW model has a separate model card in the
[IEEE report appendix](report/lfw-report.pdf) and measured evidence in
[the LFW study](results/lfw/study/metrics.json). The LFW operating point
accepted zero correct clean test queries. The material below records the
historical synthetic models.

## Historical synthetic model

## Model and intended use

The 128-dimensional custom CNN has three stride-one convolutional blocks with
32, 64 and 128 channels, batch normalization and ReLU. Max pooling follows
the first two blocks. Global average pooling, a learned linear projection and
L2 normalization produce each retrieval embedding. The training-only linear
head predicts one of the enrolled training classes using cross-entropy with
Adam. The inference checkpoint contains 110,208 parameters and omits the
classifier. The project serves local, synthetic retrieval demonstrations.

## Data and provenance

Each pilot used 24 generated identities with 12 images per identity. Seeds
42, 123 and 2026 determine both the population and the partition. The recorded
train, validation and test identities are disjoint. Distinct views of a test
identity enter the evaluation gallery and probe set. The GUI gallery holds
training images for illustration and has a separate purpose from the test gallery.

The historical saved galleries contain one vector per synthetic identity and
have no source view metadata. The historical checkpoints have no recorded
training identity membership.

## Observed performance

The trained, untrained and corner-color baselines each reached Rank-1 of 1.0
on the 18 clean queries per pilot. Trained mAP and pair ROC AUC were 1.0 for all
three pilots. Darkening only the queries reduced Rank-1 to 0.333, 0.667 and
0.333. Validation-fitted pair cutoffs produced 0/216 false accepts per seed and
25/108, 2/108 and 0/108 false rejects. The pairs share images and identities,
so these denominators do not imply independent observations. CPU model-forward
latency was approximately 2.9 to 3.5 ms for 128×128 images with four PyTorch
threads. This excludes upload, resize and ranking.

## Score interpretation and limitations

Cosine expresses angular similarity between unit embeddings. The application
uses a fixed demo cutoff. Unknown queries passed that cutoff in all 36 trials per seed
when evaluated against the exact Gradio gallery cache. That operating point has no verified rejection utility.
The validation pair cutoff uses a different unit of analysis and remains in
the benchmark. No probability calibrator was validated for candidate acceptance.

The synthetic generator uses a stable identity color, shared face geometry and
small translations. Pose, visibility and scene are metadata tags. Corner
color alone solves the clean test, and grayscale retains luminance cues. The
prototype has no verified real-world identity or shifted real-data performance.
Use synthetic queries only.

[Executed metrics](results/audit-2026-12-13/metrics.json)
