# Results and requirements review

The official AI341 rubric was absent. This review covers the local
[stakeholder requirements](../docs/requirements.md) and the project evidence.
Use the [pilot measurements](../results/audit-2026-12-13/metrics.json) and
[pilot figure](../results/audit-2026-12-13/pilot.png) for current results.

| Requirement | Evidence and status |
|---|---|
| Rank-1 / Rank-5 / Rank-10 | All 1.0 for the three trained models on small clean synthetic tests. Three equally represented identities per seed. High-cost identity performance remains untested. |
| Baselines and training value | Random CNN and corner RGB also obtained perfect clean Rank-1. Clean results cannot justify more epochs, a wider model or a metric-loss change. The historical ablation changed augmentation alongside contrastive loss, so the loss effect was confounded. |
| False acceptance, rejection and precision | The legacy CLI and all three saved pilot demo caches accepted 36/36 unknown test images at 0.5, giving accepted precision 0. Pair-specific FAR was 0/216 per seed at validation-fitted cutoffs, with nonzero FRR in two seeds. The application has no validated operating point. |
| Held-out robustness | Measured brightness, blur, noise and occlusion at one strength. Low brightness produced the largest observed degradation. Resizing, cropping, contrast and actual pose interventions are outside the verified pilot. Historical figure values are retained for audit. |
| Shifted macro F1 ≥ 0.75 | Unavailable. The earlier synthetic fallback result is historical. It cannot substantiate a locked real-data claim. |
| ECE ≤ 0.10 | Unavailable for the application. ECE code passed manual tests. An independent deployment-style calibration dataset with both correct and incorrect outcomes is still needed. |
| ≤ 25M parameters and ≤ 100 ms/sample | 110,208 parameters, 2.92–3.49 ms CPU forward pass on this machine. Timing excludes image handling and retrieval, and should be labeled model-only. |
| Human review and demo | Synthetic example, gallery count, bounded candidate display, cosine explanation and separate rejection status. Browser/API smoke tests exercised the normal path. |
| Provenance and reproduction | A separate seed directory preserves each tested configuration, training identity list, checkpoint, gallery and epoch history. Existing files in `outputs/` and legacy results remain historical. |

For metric selection, CMC adds little to an 18-image gallery with all clean
queries correct at rank one. Pair AUC/AP and score means are in the machine-readable
results. An identity confusion matrix, PCA or t-SNE would add little to the current
clean ranking question. Reliability diagrams need an independent deployment-style
validation and test design with varied outcomes. The training curves report
cross-entropy and the histories report validation Rank-1 and mAP. Validation
cross-entropy for unseen identities would require a different prediction target.
