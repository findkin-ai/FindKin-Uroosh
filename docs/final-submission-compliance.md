# AI341 final evidence and report

The [IEEE report](../report/findkin-submission-audit.pdf) records the two
one-time evaluations separately. The [analysis notebook](../report/lfw-compliance-analysis.ipynb)
and saved result files provide the evidence.

- [Fresh independent evaluation](../results/lfw/tuning-v2/fresh-final.json).
  Rank-1 was 25/100, Rank-5 was 53/100, and unknown false acceptance was
  9/150 at the frozen cosine cutoff 0.8194849491119385.
- [Paired locked shift](../results/lfw/compliance/locked-shift.json).
  Tuned Rank-1 changed from 23.75% clean to 12.50% shifted. All 80 shifted
  enrolled probes were rejected. Macro recall and macro F1 with
  rejections included were both 0%. The paired cohort had no unknowns.
- Fresh calibration ECE was 0.09139444761712659. The calibrated Brier score
  of 0.09986736796943388 was worse than the constant baseline's
  0.09790123456790126. Cosine similarity is a ranking score.
- The frozen FP32 model has 159,360 parameters, weighs 646,622 bytes, and
  took about 1.171 ms per CPU forward pass on the measured four-thread
  system. This timing excludes preprocessing and gallery search.

Case-workspace suggestions use structured report metadata. The CNN
workflow uses its controlled research gallery separately.

The course edition includes individual contribution material and attribution
figures omitted here. Restricted datasets, private case data, third-party
weights, and private research gallery artifacts require authorized local
access. The notebook reads saved evidence without reopening locked data.
