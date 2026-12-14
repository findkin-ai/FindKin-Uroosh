# LFW tuning follow-up

This follow-up uses the original LFW training and validation cohort for
development. The original clean test is historical. Its original shifted
companion remains sealed.

## Measured results

A first-step diagnostic found a first-convolution gradient L2 norm of 1.116
and a weight update of 0.0294. Input tensors were 32 × 3 × 64 × 64 in [0,1]
and the original embeddings had unit norm. The original validation pair
AUROC was 0.604. Genuine median cosine was 0.763 versus 0.698 for impostors.
A longer reference run improved same-cohort validation Rank-1 from its
epoch-three 8.75% to 30.0% at the selected checkpoint. It used AdamW and
cosine decay, so comparison to the old 13.75% result bundles optimizer,
schedule and duration differences.

A new expanded training set had 2,219 files across 260 identities, versus
720 files across 120 previously. Expanded CE achieved 32.5% validation
Rank-1. The spatial candidates used the same 2×2 pooling grid, balanced
identity batches and augmentation. Across seeds 42 and 123, Rank-1 was
37.5% and 38.75% for spatial CE, 43.75% and 32.5% for supervised contrastive,
40.0% and 32.5% for CosFace, and 42.5% and 37.5% for batch-hard triplet.
The triplet variant had the best two-seed composite of clean retrieval,
brightness/grayscale robustness and cross-fitted rejection, with measured
latency as a tiebreak. Seed 42 was the representative. Its pair AUROC
improved to 0.830, but validation Rank-1 under query dimming and blur
was 31.25% and 23.75%, respectively. Both-side grayscale drove unknown
acceptance to 52% at the RGB cutoff.

The final threshold of 0.819485 was fit on the original validation cohort.
Grouped validation gave 11/80 correct accepts and 5/100 unknown accepts.
On the fresh cohort, with a 100-image gallery and 100 enrolled queries
and 150 singleton unknown queries, the frozen model reached 25/100 Rank-1,
53/100 Rank-5 and 0.2887 mAP. It accepted 3 correct enrolled queries,
7 wrong enrolled matches and 9 unknown queries. Unknown FAR was 6% and
accepted precision was 3/19. Candidate AUROC was 0.6427. The fitted
logistic map had ECE 0.09139 and Brier loss 0.09987, worse on Brier than
the 0.09790 constant validation-prevalence control. These data support
ranking as a research benchmark and weak acceptance reliability.

The 13.75% to 42.5% Rank-1 comparison uses the same original validation
cohort. The original 3.75% and fresh 25% are different test populations
and gallery sizes.

## Artifacts and reproduction

- [Baseline gradients and separation](../results/lfw/tuning-v2/baseline-diagnosis.json)
- [Expanded-training provenance and reservation counts](../results/lfw/tuning-v2/split-provenance.json)
- [Validation model and calibration comparison](../results/lfw/tuning-v2/validation.json) and [diagnostic figure](../results/lfw/tuning-v2/validation-diagnostics.png)
- [Exact frozen model, cutoff and input fingerprints](../results/lfw/tuning-v2/freeze.json)
- [One-time fresh final evidence](../results/lfw/tuning-v2/fresh-final.json)
- [Updated IEEE report](../report/lfw-tuned-report.pdf) and [executed notebook](../report/lfw-tuned-analysis.ipynb)

The same CPython 3.13.7 and CPU Torch 2.14.1 environment described in
[the original workflow](lfw.md) was used, with four Torch threads per run.
Existing manifests and model directories are protected. Reproduce
training into an unused output path. The program
`scripts.prepare_lfw_tuning` creates these reservations if run on a new
copy without the existing manifests and refuses to replace them.

```powershell
$FindKinPython = "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"
& $FindKinPython -m findkin.lfw_tune spatial_triplet --seed 42 --output outputs/lfw-tuning-reproduction/spatial_triplet/seed-42 --threads 4
& $FindKinPython -m findkin.lfw_tune spatial_triplet --seed 123 --output outputs/lfw-tuning-reproduction/spatial_triplet/seed-123 --threads 4
$Demo = "outputs/lfw-tuning-v2/demo"
& $FindKinPython app.py --model "$Demo/findkin_embedding.pt" --gallery "$Demo/gallery.npz" --operating-point "$Demo/operating-point.json"
```

The real demo runs locally at `http://127.0.0.1:7860`. Use an authorized
aligned face image for demonstration. The gallery contains 80 original
development validation images. The model is the exact evaluated weight
file, and the operating point checks its checksum and the gallery checksum.
The fresh evaluation has already been consumed and its receipt blocks
another run. The original shifted evaluation still requires separate approval.
