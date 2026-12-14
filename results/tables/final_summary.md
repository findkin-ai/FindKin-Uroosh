# Final Experimental Summary

## Dataset disclosure
- Synthetic identity proxy: 24 identities, 288 images, train=192, val=24, test=72.
- ForestPersons: 0 images and 0 annotations processed; full official dataset size is 96,482 but was not used.
- CelebA: 0 images and 0 identities processed.
- Neither proxy nor synthetic data supports real-world identity verification.

## Baseline
- Clean held-out synthetic Recall@1: 1.0000
- Clean held-out synthetic Recall@5: 1.0000
- ForestPersons detection metrics: unavailable without local authorized data.

## Calibration and rejection
- Validation-fitted threshold: 1.0000
- Held-out coverage: 0.3472
- Rejection rate: 0.6528
- ECE before: 0.0000
- ECE after: 0.0000

## Held-out shift
- Combined severe shift Recall@1: 0.8750
- Recall@1 drop: 0.1250
- Shifted test was never used for training, threshold, or calibration.

All figures and machine-readable tables are in results/.
