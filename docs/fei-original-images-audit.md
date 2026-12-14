# FEI Original Images Part 1 dataset audit

**Original archive** `[local workspace]`
**Extracted directory** `[local workspace]`
**Archive SHA-256** `1d0b0ebe94278a5677edc450251f91450dadb821d9774edc111ad1be0e7475ed`

## Provenance and research use

The archive matches FEI Face Database’s Original Images Part 1 by release filename,
image count, filename pattern and dimensions. The publisher describes a controlled
portrait collection at FEI in São Bernardo do Campo, Brazil, from 2005 to 2006.
The full release comprises four original-image archives, with 2,800 views of 200
subjects. This audit covers the local 700-image archive. I found no publisher
checksum for independent byte-for-byte authentication. [FEI Face Database release page](https://fei.edu.br/~cet/facedatabase.html).

FEI grants research use and restricts redistribution and reproduction. Keep the
archive and extracted images local. The ZIP contains no individual releases,
and the publisher page does not describe the terms of participant consent.
Individual consent scope remains unverified. Published studies may describe
consent from their own experimental participants, which does not establish the
terms for people photographed in the original collection. [FEI Face Database
release page](https://fei.edu.br/~cet/facedatabase.html) and [FEI researchers’
example of a separate consented study](https://fei.edu.br/~cet/VagnerAmaral_sibgrapi15wip.pdf#page=2).

## Integrity, structure and distribution

| Check | Observed |
| --- | --- |
| ZIP size | 86,857,988 bytes |
| Expanded image bytes | 88,178,712 bytes |
| Structure | Flat directory with 700 JPEGs and no metadata or subdirectories |
| ZIP member integrity | All 700 passed CRC and extracted-byte verification |
| Corrupted images | 0 failed Pillow verification or full decoding |
| Byte-identical duplicates | 0 duplicate groups by SHA-256 |
| Pixel-identical duplicates | 0 duplicate groups by full decoded RGB SHA-256 |
| Dimensions and mode | All 700 are 640 × 480 RGB, with EXIF orientation 1 |
| Subject codes | 50, numbered 1 through 50, with 14 views each |
| Capture slots | 01 through 14, each represented 50 times |
| Non-biometric object categories | 0 supplied |
| JPEG size | 96,928 to 163,679 bytes, with a median of 125,699.5 bytes |

The local archive SHA-256 was identical before and after extraction.
Extraction validated all member names, rejected paths and collisions, checked
CRC and file sizes, and wrote into a fresh directory in exclusive-create mode.
Duplicate counts measure exact equality. Repeated views of a person and perceptually
similar captures may still share subject or appearance information.

Filenames encode subject and capture slot. Subject codes are grouping keys.
The archive supplies no independent annotation file, measured light levels,
calibrated angles, demographic table, landmarks or object-class labels. FEI
publishes landmarks separately for its normalized frontal subset. Published
protocol descriptions associate slots 01–10 with pose variation, 11–12 with
expression, and 13–14 with illumination variation. [FEI release documentation](https://fei.edu.br/~cet/facedatabase.html),
[acquisition slot mapping](https://www.intechopen.com/chapters/50438).

## Separate non-biometric classification pilot

The archive supports a small controlled experiment predicting **capture slot 13
versus 14** from global luminance statistics. The target is an image acquisition
condition. The model receives global luminance features with no pixel positions,
identity labels, face geometry, filenames or EXIF metadata as inputs. There is
no evidence here for general object classification or recognition of a physical
lighting level across cameras.

On the 0–255 grayscale scale, median per-image mean was **125.89** for slot 13
(range 60.40–138.23) and **67.82** for slot 14 (range 1.61–141.76). Slot 14 was
darker than slot 13 for **39 of 50** paired subjects. These full-archive statistics
were used for feasibility assessment. The grouped cross-validation is therefore
exploratory. Class ranges overlap, so slot IDs should stay distinct from semantic
labels like “well lit” or “underexposed.”

The [isolated pipeline](../scripts/fei_capture_condition.py) compares logistic
regression on mean luminance against the same classifier on a normalized
16-bin luminance histogram. It uses seed 42 and five preassigned subject-grouped
folds with 10 subjects and 20 images per held-out fold. Preprocessing and model
fitting occur within each training fold. The proposed outputs are pooled balanced
accuracy, per-fold balanced accuracy, and a pooled confusion matrix in
slot 13/14 order. Capture order, white backdrop, common acquisition setup and
limited participant pool constrain the interpretation. An independent dataset
would be necessary to test general lighting classification.

The prepared manifest is `data/manifests/fei_capture_condition_v1.json`, and
the intended metrics path is `outputs/fei-capture-condition/v1/metrics.json`.
Both are separate from FindKin. Preparing and checking the manifest performs no
model fitting. The check rehashed and decoded all 100 selected images and
verified 50 disjoint groups across five balanced folds. The manifest SHA-256 is
`decc1df1b63740ff00ee6800ca818fe51b08094a24ad7f7554cb9d9eac474a54`.

```powershell
$FindKinPython = "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"
& $FindKinPython -B scripts/fei_capture_condition.py check
```

Use `prepare` only when generating a fresh manifest path. The separate
`train` action performs fitting and requires a fresh metrics path. No training
was run for this audit. See the [subsequent FEI experiment results](fei-capture-condition-results.md)
for the separately authorized five-fold comparison.
