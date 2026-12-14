# Final AI341 requirement-to-evidence audit

Checked against the official three-page Fall 2026 handout. Its recorded
deadline is 18 December 2026. The original AI policy and the instructor's
subsequent verbal clarification as relayed by the project lead are disclosed in the
report. The [source fingerprint and ablation verification](../results/lfw/compliance/verified-ablations.json)
bind the review to the assigned brief. This is an evidence audit and does
not predict a grade.

## Official rubric

| Criterion | Marks | Status | Evidence |
|---|---:|---|---|
| Problem, requirements and analysis | 10 | Complete and verified | IEEE Decision and Requirements and [ranked target table](../docs/lfw-compliance.md). |
| Data analysis and baseline | 15 | Complete and verified | [LFW audit](../results/lfw/acquisition-audit.json); [historical common-panel baselines](../results/lfw/study/metrics.json); [paired locked shift](../results/lfw/compliance/locked-shift.json). |
| Model design and ablations | 20 | Complete and verified | [15-run control and statistics check](../results/lfw/compliance/verified-ablations.json); IEEE Architecture, Ablations, and Learning Follow-up; [tuned objective](../findkin/lfw_tune.py). |
| Optimization and Pareto | 10 | Complete and verified | [Development metrics](../results/lfw/compliance/development-metrics.json), [Pareto plot](../results/lfw/compliance/development-pareto.png) and IEEE Optimization Under Constraint. |
| Robustness, calibration and failure analysis | 20 | Complete and verified | [Locked protocol and paired result](../results/lfw/compliance/locked-shift-protocol.json), [cross-fitted reliability](../results/lfw/compliance/crossfit-reliability.json), photo-derived maps held in the private research edition, [fresh test](../results/lfw/tuning-v2/fresh-final.json) and IEEE Compliance Study. |
| Prototype and model card | 10 | Complete and verified | [Gradio source](../app.py), [demo command](../docs/lfw-compliance.md), [model card](../MODEL_CARD.md) and IEEE appendix. |
| Report and viva | 15 | Partially complete | IEEE PDF, executed notebook, documented roles and viva guide verified. Individual viva and submission await the students. |

## Technical requirement checks

| Requirement | Status | Result and evidence |
|---|---|---|
| Organizational decision and at least three stakeholders | Complete and verified | IEEE Decision and Requirements defines safeguarding/research triage, reviewer, ethics and operator needs. |
| Ranked measurable targets, conflicts and cutoff rationale | Complete and verified | [Achieved versus target](../docs/lfw-compliance.md); usefulness conflicts with false acceptance. |
| Dataset choice, imbalance, sample distribution and licensing | Complete and verified | [Acquisition audit](../results/lfw/acquisition-audit.json) shows 13,233 images and 5,749 identities, 4,069 singletons. IEEE Dataset and model card cover public-figure, aligned-image limitations and local academic use. |
| Split provenance and leakage prevention | Complete and verified | [Fresh reservation](../results/lfw/tuning-v2/split-provenance.json), [shift protocol](../results/lfw/compliance/locked-shift-protocol.json) and receipts. Source image hashes/disjoint roles verified. |
| High-cost macro recall target | Not applicable with justification | LFW has no defensible stakeholder high-cost identity classes. Aggregate shifted recall counting abstentions is 0%. |
| Shifted macro-F1, parameters, latency and ECE targets | Complete and verified | 0% shifted macro-F1 vs 75% guide; 159,360 parameters and 1.171 ms forward vs 25M/100 ms guides; fresh ECE 0.09139 with worse-than-constant Brier. |
| Trained baseline, untrained baseline and color control on comparable cohorts | Complete and verified | Original [clean panel](../results/lfw/study/metrics.json) and new [same-photo shifted panel](../results/lfw/compliance/locked-shift.json). Original clean and fresh final probes were not rescored. |
| CNN, cross-entropy, batch-hard triplet, augmentation and regularization | Complete and verified | [Architecture](../findkin/models.py), [tuning implementation](../findkin/lfw_tune.py) and IEEE Learning Follow-up. |
| Four single-factor ablations, three seeds, mean and sample SD | Complete and verified | All configs and stats of 15 historical runs checked. Resolution, embedding width, flip and label smoothing only changed one factor per comparison. New tuning is a distinct two-seed shortlist. |
| Two efficiency strategies with comparable measurements and degradation | Complete and verified | Physical dense channel slimming and dynamic linear INT8, plus combination. Identical 64px RGB/batch-one inputs, warm-up and repeated trials. [Development metrics](../results/lfw/compliance/development-metrics.json). |
| Pareto plot, dominated and nondominated points | Complete and verified | On rank/latency FP32 dominates INT8, slim FP32 dominates slim+INT8. On rank/size slim+INT8 dominates slim FP32. The joint three-axis frontier contains all four. |
| Real-data low-light, blur, JPEG and occlusion robustness | Complete and verified | Absolute ranks, changes and rejection outcomes in [development measurements](../results/lfw/compliance/development-metrics.json). |
| Identity-unknown versus broader OOD | Complete and verified | 4/100 unknown LFW validation accepts. Separate 0/48 avatar, 0/96 procedural and 0/2 natural non-face controls; limited generalization. |
| Frozen, one-time locked shifted evaluation | Complete and verified | [Predeclared protocol](../results/lfw/compliance/locked-shift-protocol.json), [receipt](../results/lfw/compliance/locked-shift-opened.json), [result](../results/lfw/compliance/locked-shift.json). Every model rejected all 80 shifted probes. |
| Reliability, ECE, Brier, constant control and validation-only fitting | Complete and verified | [Cross-fitted reliability](../results/lfw/compliance/crossfit-reliability.png) and [fresh results](../results/lfw/tuning-v2/fresh-final.json). |
| FAR, FRR, correct and wrong accepts, uncertainty | Complete and verified | Fresh: 9/150 unknown, 90/100 enrolled rejected, 3 correct and 7 wrong enrolled accepts. Shifted unknown FAR undefined. Prototype advises independent verification. |
| Attribution and shortcut analysis | Complete and verified | [Cosine-targeted Grad-CAM](../findkin/lfw_visuals.py), photo-derived maps held in the private research edition, controlled center/edge masks, and preserved synthetic RGB shortcut result. |
| Five actual failure cases with proposed fixes | Complete and verified | Seven unique observed development cases with expected/actual outcomes, scores, observed mechanisms and proposed tests in the [case evidence](../results/lfw/compliance/development-metrics.json) and IEEE report. |
| Fixed seeds, configurations, dependencies, hardware, hashes and reproduction | Complete and verified | [Reproduction commands](../docs/lfw-compliance.md), [pins](../requirements-lfw.txt), ablation model hash records and evaluation receipts. |
| Pretrained model source and license | Not applicable with justification | The selected branch uses only scratch-trained CNNs, deterministic untrained CNN and a color baseline. |

## Eight deliverables

| Deliverable | Status | Submission evidence |
|---|---|---|
| 1. Ranked requirements | Complete and verified | IEEE Decision and Requirements and runbook target table. |
| 2. Dataset and in-distribution versus shifted baseline | Complete and verified | IEEE report and executed notebook include original and paired data. |
| 3. Ablation and efficiency analysis | Complete and verified | Three-seed evidence and validation Pareto comparisons in both. |
| 4. Robustness, calibration, OOD and failure analysis | Complete and verified | Shift/validation, reliability, seven examples and attribution in both. |
| 5. Prototype and code | Complete and verified | Local demo and code bundle. Actual portal submission remains a student action. |
| 6. Model card and trade-off justification | Complete and verified | IEEE appendix and [standalone model card](../MODEL_CARD.md). |
| 7. IEEE PDF, maximum 12 pages | Complete and verified | [Final PDF](lfw-compliance-report.pdf) and [source](lfw-compliance-report.tex). |
| 8. Individual viva and contribution statement | Partially complete | Report disclosure and [viva learning guide](../docs/FINDKIN_LEARNING_GUIDE.md) prepared; viva and team confirmation are pending. |

[Executed notebook](lfw-compliance-analysis.ipynb) · [Submission and reproduction runbook](../docs/lfw-compliance.md)
