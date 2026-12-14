# FindKin submission technical audit

Audit date December 14, 2026 (PKT). Plan to the team's December 16 submission
date. The original assignment evidence lists December 18, so the team should
confirm the portal deadline while working to December 16.

## Findings by severity

| Severity | Finding and direct evidence | Disposition |
|---|---|---|
| P0, scientific | Fresh LFW Rank-1 was 25/100. Genuine versus impostor validation cosine medians were .476 and .100, but the impostor 90th percentile was .551. Top-candidate correctness AUC fell to .643 on the fresh test. Only 3/100 enrolled probes were accepted correctly, with seven wrong enrolled accepts and 9/150 unknown accepts. | Freeze, gallery, cutoff and results preserved. Describe the prototype as research evidence for a human-review workflow. |
| P0, experimental integrity | The legacy `results/final_eval.json` synthetic proxy reports 100% accepted-only results and ECE=0. The later three-seed synthetic audit found 100% Rank-1 for the trained CNN, its untrained counterpart and the corner-color baseline. Dimming cut the trained CNN to 33%, 67% and 33%. Those results expose the easy generator signal and the fragility of the benchmark. | Keep the proxy in the archive. Use LFW results for actual retrieval conclusions. Pair-verification cutoffs in the synthetic audit have a different denominator from candidate-level unknown FAR. |
| P1, fixed | The generic trainer recorded `spatial_bins` but built a one-bin model. The generic evaluator also constructed a one-bin model, so it could not load the two-bin checkpoint. The synthetic Grad-CAM script's source guard omitted LFW. | Generic training, evaluation and Grad-CAM now honor the model configuration. The archived evaluator and its metric definitions remain hash-pinned. The CelebA pilot now matches the architecture between trained and untrained controls. |
| P1, calibration | Cross-fitted validation Brier was .1295 for logistic cosine and .1541 for a validation prevalence control, while ECE was .0482 and .0250 respectively. On the independent test the fitted map scored .0999 Brier, versus .0979 for the constant. ECE depends on binning and can be low for an uninformative constant. | Leave calibration as an offline diagnostic. The app shows cosine, abstention and limitations. The empirical 5% validation target is not an independent guarantee. |
| P1, robustness | Clean development Rank-1 .425 fell to .3125 under dimming, .2375 under blur, .3875 under JPEG and .225 under center occlusion. Paired historical shifted probes fell .2375 to .125, with all 80 rejected. | No test was reopened. Score drift and ranking degradation occur together. Shifted unknown FAR is undefined because that panel contains enrolled probes only. |
| P1, quality transfer | The Flowers v1 benchmark reports 98.13% ordinary accuracy for statistics, 85.63% MobileNet and 58.75% scratch CNN. The independent follow-up shows the descriptor drops sharply under changed degradations. FEI CNN accuracy is 76% versus 74% histogram but darker-slot recall is 58% versus 66%. | Keep both supplementary studies separate from case and photo search. The follow-up intervals quantify the limits of the apparent winners. |
| P2, presentation | Historical retrieval uses reference-image ranks and enrolled queries. The app displays one candidate per identity. Rank-1 is shared, while Rank-5 and Rank-10 can differ. mAP evaluates the positions of all relevant gallery views. | Dashboard labels already specify image rank. Use the distinction in the viva. |
| P2, metrics and cost | Historical FP32 model forward is 1.17 ms. Live requests add gallery ranking. The quality latency table starts from precomputed tensors or features. | Compare like-for-like latency scopes and report prepared-input timings as such. |

## Historical evidence and replay

- **Synthetic runs.** The prior one-epoch experiment manifest records 288 synthetic images and zero real images from CelebA and ForestPersons. Real-dataset labels were never inferred from Kaggle's CelebA attribute and image-partition files. Its acquisition audit found 202,599 decodable images and 131 extra byte-identical files, but the authorized identity annotation prerequisite was unresolved. The exploratory ForestPersons importer has no validated real identity result in the final evidence set.
- **LFW baseline and ablations.** The initial historical clean result was 3.75% Rank-1 for the trained model versus 2.5% for each control. The three-seed development ablations cover 48 px input, 64-D embeddings, flips and label smoothing as one-factor changes to the baseline (15 total runs). The 64 px baseline averaged 12.08% Rank-1 with 4.02 percentage-point sample SD. The 48 px variant averaged 10.83% with 2.60 points SD. The original train head used cross-entropy, Adam and fixed LR. Each face partition is determined by the pinned manifest. RGB conversion, bicubic resizing, CHW conversion and division by 255 agree between the selected loader and live Photo Search.
- **LFW follow-up.** The expanded run used 2,219 training views across 260 identities. It used AdamW, cosine LR decay, balanced sampling, flip/brightness/contrast augmentation and a validation mAP checkpoint rule. The tuned validation shortlist included CE, triplet, SupCon and CosFace. SupCon seed 42 reached 43.75% Rank-1 but seed 123 reached 32.5%. Triplet reached 42.5% and 37.5%, respectively. These are validation comparisons on a reused panel. The selected epoch reached 46.5% training-head accuracy and reduced validation retrieval NLL from 3.644 to 2.588. The same run reached 23.75% validation Rank-1 at epoch three and 42.5% at epoch 24, evidence that three epochs were insufficient for that recipe. Training-head accuracy measures prediction of training identities. The observed learning curves do not identify classical late-epoch overfitting, and they do not isolate why the selected checkpoint generalized weakly to a new panel.
- **Partition provenance.** Rehashed the open original and expanded LFW manifests, selected checkpoint, demo cache, saved fresh result and both sets of pinned implementation files. The original gallery identities equal those of their corresponding known-query roles, with no image digest reused across roles and no held-out person directory or image digest entering expanded training. The archived fresh evaluator enforces disjoint source identities and digests and has its one-time receipt. Both locked test inputs were left out of this audit's evaluation. Exact hashes and dHash screening cannot prove absence of all semantic near-duplicates.
- **Hand checks and exit criteria.** Numerical regression tests cover hand-computable ranks, AP, FAR and FRR denominators, absent classes, ECE endpoints, loss, and real checkpoint inference. The corrected CLI reproduced 42.5% validation Rank-1, .40235 mAP, 4/100 unknown accepts and zero training-identity overlap on the authorized development panel. Frozen weights and historical formal metrics are unchanged. Archived `results/final_eval.json` is kept for provenance and is not the formal submission result.
- **Efficiency.** Archived batch-one encoder timings were 1.17 ms FP32, 1.32 ms linear INT8, and 0.95 ms slim FP32. Linear INT8 was smaller (450,776 vs 646,622 bytes) but slower. Slim FP32 fell to 28.75% Rank-1 and gave 88% unknown FAR when using the reference cutoff. This demonstrates cutoff transfer failure as well as the latency trade-off. The full four-way Pareto panel is in the archived development report.

## Paired analysis of saved quality predictions

The new [aggregate JSON](../results/quality-paired-audit-2026-12-14.json) uses
10,000 paired cluster bootstrap draws. Rows from the same source original
(Flowers) or subject (FEI) move together. All 18 Flowers confusion matrices
were reconstructed from predictions. FEI prediction slots and held-out folds
were checked against the pinned manifest. These post hoc percentile intervals
reflect sample variability with fixed predictions. Comparisons are unadjusted
for multiplicity. The FEI training folds overlap, so the interval does not
capture cross-validation training variability or external-camera variation.

| Comparison | Metric | Difference and 95% interval |
|---|---|---|
| Flowers ordinary, statistics − MobileNetV3-Small | Macro F1 | +11.32 points [6.22, 16.78] |
| Flowers shifted, Texture CNN − statistics | Macro F1 | +25.05 points [17.68, 32.34] |
| Flowers shifted, Texture CNN − MobileNetV3-Small | Macro F1 | +3.18 points [−4.40, 10.72] |
| Flowers Texture CNN, shifted − matched ordinary | Macro F1 | −13.54 points [−18.57, −9.13] |
| FEI CNN − histogram | Accuracy | +2.00 points [−4.00, 9.00] |

The shifted Texture CNN comparisons with ResNet18, EfficientNet-B0 and
MobileNetV3-Small all span zero. Its 31/60 incorrect JPEG flags on unaltered
shift-cohort controls are consequential for warning use. FEI slot labels are
camera-protocol labels and the two slots overlap in brightness. Architecture,
class-specific precision and recall, confusion matrices, training curves,
checkpoint sizes, failure cases and latency scopes are recorded in the
[quality follow-up](model-audit-and-quality-followup.md) and
[FEI results](fei-capture-condition-results.md). For a further warning study,
predefine target-domain failure labels, hold out original images and capture
devices, and specify a tolerable false-warning rate before evaluation.

```powershell
python -m scripts.audit_saved_comparisons --output results/quality-paired-audit-reproduction.json
```

## Application and submission

Photo Search runs actual local CNN inference. Prepared development examples
match an independently loaded encoder and gallery matrix calculation.
Research Results presents saved LFW JSON and the first Flowers study. The
latest study and paired uncertainty are in the report and documentation.
Case monitoring compares dates, locations, age and descriptions. The separate
private SQLite workspace keeps case images available for authorized human
review. Case images are never fed to the research gallery or model.

The demo was already empty at this audit. Read-only storage verification found
zero records across seven demo data tables, including tracking, review
activity, case links, discoveries, notifications and the simulated SMS outbox,
and zero photo BLOBs. SQLite integrity and foreign-key checks passed. The app
remains available in localhost Demo Reviewer Mode. Tests use isolated storage.

The [audited IEEE edition](../report/findkin-submission-audit.pdf) updates the
technical record. Preserve the older reports and evaluation receipts. The
previous code ZIP predates this audit. The team still needs to assemble and
inspect the final submission bundle, confirm member contributions and perform
the individual viva. Exclude LFW and FEI photographs, identity manifests,
private databases and tokens, and large model weights. Keep the live demo
assets on the authorized workstation.
