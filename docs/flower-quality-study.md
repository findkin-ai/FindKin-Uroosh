# Controlled photo-quality classification

The statistical baseline reached **98.13% accuracy**, followed by
MobileNetV3-Small at **85.63%** and the custom CNN at **58.75%**. These are
controlled four-way classification results on flower photos. The study
neither predicts a person's identity nor establishes a warning threshold for
FindKin uploads.

## Data and protocol

The [TensorFlow Flowers distribution](https://www.tensorflow.org/tutorials/load_data/images)
contains 3,670 flower photographs. Its supplied creator credits and CC BY 2.0
terms were verified in the archive. The experiment preserves the original
archive locally and saves a copy of the attribution notice alongside its run.
The source files and credits remain with the local research artifacts.

Seed **341** assigns **320 training, 80 validation and 80 test originals**,
balanced across five species. The candidate selection removes exact matches
among 96 × 96 RGB crops and rejects near-duplicate candidates within Hamming
distance 4 on an 8 × 8 difference hash. This is a conservative filter on
encoded content, with residual risk for crops or larger transformations from
the same original. Each original has a single split assignment before
degradation, and therefore its four variants stay together. The finally
held-out split has 320 cases, 80 per class, from 80 source images.

The four labels refer to controlled manipulations on the same 96 × 96 RGB input.

| Class | Preparation |
| --- | --- |
| Clean | Base resized crop, with no added perturbation |
| Blur | Gaussian radius 1.35–3.2 px |
| Low illumination | Brightness multiplier 0.26–0.59 |
| JPEG compression | Re-encode at quality 8–24 with 4:2:0 subsampling |

Every example has one label. Original images can already have compression or
challenging lighting. The nominal clean label means the pipeline applied no
additional transformation. The experiment does not measure mixed degradations
or validate a semantic quality judgment.

## Models and training

- **Statistical baseline.** Six global grayscale features cover mean,
  contrast, dark-pixel fraction, Laplacian variance, and horizontal and
  vertical JPEG block-boundary ratios. Standard scaling and multinomial
  logistic regression with `C=1` fit on training variants. The classifier has
  28 trainable coefficients and biases, plus stored scaler statistics.
- **Custom CNN.** Three stride-two 3 × 3 convolutions produce 12, 24 and 32
  channels, each followed by ReLU. Adaptive 2 × 2 average pooling and a
  linear layer map 128 features to four logits. All **10,412** parameters
  train for 14 scheduled epochs at learning rate 0.003. Epoch 14 was selected.
- **MobileNetV3-Small.** Use the [TorchVision ImageNet-1K V1 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html),
  with the original classifier replaced by a learned 576 × 4 linear head.
  ImageNet channel normalization applies to the 96 × 96 inputs. The backbone
  and its batch-normalization statistics stay fixed. Frozen embeddings were
  cached for training only. The full raw-image inference model has **929,316**
  parameters with **2,308** trainable. The schedule was 24 epochs at learning
  rate 0.01, with epoch 15 selected.

Both neural models used cross-entropy, AdamW with weight decay 0.0001,
batch size 64, and earliest maximum validation macro F1 for checkpoint
selection. Test predictions were made after selection. Raw-image CNN scoring
for latency included the full MobileNet backbone rather than the cached embeddings.

## Held-out results and efficiency

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Parameters | Checkpoint | CPU median / P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Statistical baseline | 98.13% | 98.16% | 98.13% | 98.12% | 28 | 1,721 B | 0.186 / 0.290 ms |
| Custom CNN | 58.75% | 58.05% | 58.75% | 52.97% | 10,412 | 45,175 B | 0.545 / 0.929 ms |
| MobileNetV3-Small | 85.63% | 85.57% | 85.63% | 85.54% | 929,316 | 3,849,419 B | 6.527 / 10.933 ms |

Timing used a four-thread CPU runtime, batch one, 25 warm-ups and 120
measurements. The model-only timing includes scoring but excludes decoding,
resizing and feature extraction. The statistical result specifically excludes
computation of the six input features. Each of the 80 test sources produces
four related cases, so the 320 cases are not independent observations.

| Model | Clean F1 | Blur F1 | Low illumination F1 | JPEG F1 |
| --- | ---: | ---: | ---: | ---: |
| Statistical baseline | 96.15% | 100.00% | 96.93% | 99.38% |
| Custom CNN | 42.42% | 61.21% | 89.89% | 18.37% |
| MobileNetV3-Small | 76.25% | 96.86% | 78.71% | 90.36% |

The statistical features align closely with this benchmark's generators. The
JPEG boundary ratios respond to artifacts introduced on known block boundaries,
while dark-pixel fraction tracks the controlled brightness change. MobileNet
improved macro F1 substantially over the small CNN, especially for JPEG, but
lost to the statistical baseline on this protocol and used more time and storage.
The small CNN recognized only 9 of 80 JPEG cases and labeled 42 of them as blur.
MobileNet confused 14 clean photos with low illumination and missed 19 of 80
low-illumination examples, 16 of which it labeled clean. A representative
held-out clean image was classified as dim by the statistical baseline with
score 0.994. The score does not establish real underexposure.

The aggregate study appears under **Research Results → Photo quality study**.
Independent evidence linking a classifier score to impaired retrieval on
representative, authorized FindKin queries would be required for a warning.
Flower textures, camera conditions, and the synthetic degradation ranges limit
generalization. The image-quality models run only in the research scripts.

## Reproduce or inspect

Use the TensorFlow [archive](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz)
at `data/raw/quality-flowers/flower_photos.tgz` and the official
[ImageNet weights](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth)
at `outputs/quality-study/sources/mobilenet_v3_small-047dcff4.pth`. The
runner verifies both SHA-256 digests and records the code and source-manifest
hashes. Use the existing `requirements-lfw.txt` environment. Pick a fresh
output directory.

```powershell
$FindKinPython = "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"
& $FindKinPython -B -m scripts.run_quality_study --output outputs/quality-study/flower-quality-reproduction
```

The measured local run is in `outputs/quality-study/flower-quality-v1`.
It contains [configuration](../results/supplementary/flowers-v1/config.json),
[full per-class metrics](../results/supplementary/flowers-v1/metrics.json),
[confusion matrices](../results/supplementary/flowers-v1/confusion-matrices.png),
[learning curves](../results/supplementary/flowers-v1/learning-curves.png)
and [failure cases](../results/supplementary/flowers-v1/failure-cases.json),
plus checkpoints, attribution and the local source manifest. All 960 test
predictions and the three checkpoint hashes were checked against the saved
evidence. The public-facing [aggregate export](../web/quality-results.json)
contains no images, filenames or source IDs.
