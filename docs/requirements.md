# FindKin Requirements and Stakeholders

## Purpose
FindKin is a research/educational, human-in-the-loop decision-support prototype. It
produces candidate rankings and abstention decisions for controlled image retrieval
experiments. It does not autonomously verify the identity of a real missing person.

## Stakeholders

### Search-and-rescue operator
- Need: rank potential visual matches quickly and understand uncertainty.
- Risk: relying on a candidate ranking as identification.
- Measurable requirement: Recall@5 at least 0.90 on a validated proxy test set; every
  candidate includes similarity, calibrated confidence, and an abstention state.
- Conflict: aggressive ranking improves recall but increases false alarms.

### Human verifier / field investigator
- Need: inspect the reference, candidate images, rank, and match evidence.
- Risk: confirmation bias or acting on an incorrect high-similarity candidate.
- Measurable requirement: the system must never make an identification-only output;
  100% of queries show “potential match” or “No reliable match found.”
- Conflict: human review adds cost and latency.

### System/IT operator
- Need: predictable latency, memory use, and reproducible model runs.
- Risk: resource exhaustion or inconsistent deployment behavior.
- Measurable requirement: report parameters, model size, and CPU latency for each
  operating point; keep the maximum demo batch bounded.
- Conflict: larger embeddings may improve retrieval but increase latency and storage.

### Ethics/data reviewer
- Need: privacy, licensing, bias, and misuse controls.
- Risk: facial recognition misuse, proxy-to-reality overclaim, and identity leakage.
- Measurable requirement: dataset provenance and limitations are documented; no
  autonomous real-world identification claim; model and data usage require review.
- Conflict: useful retrieval coverage versus privacy and false identification.

### Domain expert / trained investigator
- Need: retrieval evidence that supports review, with false-match rates and known
  data limitations.
- Risk: treating a rank as proof or overlooking the high cost of a wrong person.
- Measurable requirement: macro Recall@5 >= 0.90 for high-cost known identities;
  every result has candidate rank, similarity, confidence, and human-review advice.
- Conflict: stronger conservative rejection improves trust but can reduce coverage.

## Priority ranking
1. Safety and false-match control — false identification is the highest-cost failure.
2. Macro recall and macro F1 for known identities — missed valid candidates are costly.
3. Calibration and honest rejection — confidence must not be misread as identity proof.
4. Robustness and distribution shift — inputs will vary in lighting, pose and camera.
5. Efficiency — a model must remain usable on the free CPU/GPU tier.
6. Explainability and human review — useful as evidence, not as an identification claim.

## Quantitative targets
| Target | Requirement | Rationale |
|---|---|---|
| Macro Recall@1 on high-cost identities | >= 0.90 | Identity retrieval should place critical known identities first. |
| Recall@5 | Report; target >= 0.90 | Human-verifier ranking should retain the correct candidate. |
| False-match rate | Report and minimize | False people are more harmful than an extra conservative reject. |
| Macro F1 on locked shifted test | >= 0.75 | Tests balanced performance across identities under shift. |
| Parameters | <= 25M | Fits free-tier memory and course constraint. |
| Latency | <= 100 ms/sample | Supports an interactive human-verifier workflow. |
| ECE | <= 0.10 | Reject/confidence outputs must not be severely miscalibrated. |

## Retrieval target justification
Retrieval is judged by rank hit and accepted-match correctness, not only overall
accuracy. Macro metrics prevent frequent identities from hiding failures on rare
classes. Targets may be adjusted only before unblinded final evaluation and require
a written rationale. The shifted set remains untouched for this adjustment process.

## Domain-specific measurable targets

| Objective | Target / rule | Reason |
|---|---|---|
| Candidate retrieval | Report Recall@1, Recall@5, Recall@10 on held-out identities | Search retrieval is rank-based, not single-label classification |
| Reliable matches | Report accepted-match precision, false acceptance rate, false rejection rate | Domain decisions need abstention-aware error rates |
| Coverage | Freeze threshold on validation data and report test coverage | Threshold choice must not use the final test set |
| Calibration | Report ECE before and after validation-fitted calibration | Similarity is not probability |
| Robustness | Measure degradation under blur, resolution, brightness, noise, and occlusion | Search imagery may be degraded |
| Shifted test | Evaluate once, with no shifted-data tuning | Prevent optimistic distribution-shift estimates |
| Efficiency | Report parameters, model size, latency, and Recall@1 | Operators need cost/performance trade-offs |

## Stakeholder trade-offs

1. High recall versus false alarms.
2. Model accuracy versus inference cost.
3. Calibrated confidence versus retained coverage.
4. Aggressive retrieval versus false identification.
5. Human verification latency versus operator throughput.
