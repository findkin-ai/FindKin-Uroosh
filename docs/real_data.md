# FindKin real-data workflow

## Acquired data and access

The Kaggle package is under `data/raw/celeba/kaggle-v2`. Kaggle reports
version 2 and 1,452,931,921 bytes. The package contains aligned face images,
attribute labels, bounding boxes, landmarks and a publisher-supplied
image-level partition. It does not contain a mapping from image files to
identity IDs. CUHK offers that research annotation on request. Place the
authorized `identity_CelebA.txt` in `data/raw/celeba/` or provide its local path.
Keep the images, identity mapping, split manifests and validation scores within
authorized project storage. The publisher permits non-commercial research
and restricts redistribution. [Kaggle package](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset) · [CUHK release and terms](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)

The ForestPersons snapshot cache contained only metadata. Its public schema
documents person detection boxes, visibility and pose, with no reusable
identity field documented. The 47.6 GB transfer does not serve this face
retrieval experiment. Market-1501 was considered as an alternative for a
whole-person, cross-camera question. That question has separate data,
evaluation rules, and redistribution terms. No second dataset was acquired.
[ForestPersons dataset and terms](https://huggingface.co/datasets/etri/ForestPersons) · [Market-1501 author page](https://zheng-lab-anu.github.io/Project/project_reid.html)

To repeat the raw image and CSV integrity audit independently of the
restricted identity file, use a new report name.

```powershell
python -m scripts.audit_celeba_download --root data/raw/celeba/kaggle-v2 --source-version 2 --output results/celeba-acquisition-recheck.json
```

The [raw audit](../results/celeba-acquisition-2026-12-13.json) found zero
corrupted JPEGs and matched all 202,599 images to the 202,599 attribute rows
and the mirror partition. It found 131 extra byte-identical files. The raw
copy is preserved. The builder rejects exact duplicates among selected
samples, including matches across splits, and produces a near-duplicate
audit. Identity conflicts and class counts still require the authorized
identity file.

## Approved pilot

The approved seed-42 plan has 160 training identities, 30 validation
enrolled identities, 30 validation unknown identities, 40 test enrolled
identities, and 40 test unknown identities. The five identity groups are
disjoint. Within an enrolled group, two clean gallery images and three clean
queries per identity use distinct source files. Each unknown has four queries.
The shift contains two distinct attribute-positive queries per test enrolled
identity and shares the clean test gallery. The approved 64px CPU run uses
three epochs, batch size 32 and the existing cross-entropy CNN. The plan
selects 2,630 files if the audited identity inventory can support the quotas.
The three target attributes are eyeglasses, hat and blur. This is a combined
attribute-shift assessment on cropped celebrity faces. It does not model
whole-person or search-and-rescue identification.

The builder audits coverage and verifies every selected original image
decodes. It rejects repeated decoded pixels and reports cross-split dHash
candidates for review. A dHash match is advisory and can also arise from
similar genuine views. Review candidate matches before a substantive run.
The builder stores source-relative paths, so there is no resized image
copy. Validation, retrieval and UI use RGB with bicubic resize. Each selected original is bound by SHA-256 and rechecked on use. The locked
companion has its own hash and is loaded only by the final evaluator.
Preparation decodes selected shift images for integrity before the lock.

## Run after authorized identity annotations arrive

From the project directory use standard CPython and keep the approved
configuration paths together. If you put the official identity file
elsewhere, change `$CelebAIdentity`. Use fresh output paths for each new run.

```powershell
$FindKinPython = "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"
$CelebARoot = "data/raw/celeba/kaggle-v2"
$CelebAIdentity = "data/raw/celeba/identity_CelebA.txt"

& $FindKinPython scripts/build_celeba_subset.py --root $CelebARoot --identity-file $CelebAIdentity --audit-only
& $FindKinPython scripts/build_celeba_subset.py --root $CelebARoot --identity-file $CelebAIdentity --plan configs/celeba-split-plan.json --output data/manifests/celeba-pilot.json
& $FindKinPython -m findkin.real_pilot --config configs/celeba-pilot.json --model-output outputs/celeba-pilot-42 --output results/celeba-pilot-42 --threads 4 --max-validation-far 0.05
```

The runner first trains the CNN using the approved plan and regular validation
rank metrics. It then fits a separate cutoff for the trained CNN, the same
architecture with untrained initialization, and four-corner mean RGB. Each
cutoff maximizes the validation rate of correctly accepted enrolled queries
subject to the 5% unknown validation FAR ceiling. It writes a frozen operating
point before embedding any clean test or unknown test images. All methods score
the same clean gallery and queries. The trained CNN is also evaluated with the
query intensity scaled to 55% using the same cutoff. Brightness is an
image-space intervention and corner RGB is a low-level control, not verified
background segmentation. The validation and test galleries contain 60 and 80
images. A validation FAR constraint does not guarantee test FAR, especially
when gallery size changes. Always report probe and identity counts alongside
rates.

Rank-1, Rank-5, mAP and acceptance statistics address different questions.
Query-level FAR is conditional on unknown queries. Pair AUC and AP describe
pair verification. Pair thresholds and ECE provide no basis for presenting a
cosine score as a probability. A candidate-probability experiment would need
identity-grouped calibration and evaluation with sufficient outcomes.
One follow-up is to fit a logistic map from top cosine to correct candidate
outcome on a dedicated validation identity fold, select the operating point on
different validation identities and report Brier score and reliability bin
counts on test. Include unknowns and wrong enrolled matches in the negative
outcomes. The pilot leaves probability calibration out.

The final command below requires a separate student go-ahead after reviewing
the pilot and freezing its operating point. The locked runner verifies the
checkpoint, the approved manifest, the operating point, and the companion
hash. The shifted test contains enrolled identities and cannot estimate an
unknown FAR under shift.

```powershell
& $FindKinPython final_eval.py --model outputs/celeba-pilot-42/findkin_embedding.pt --operating-point results/celeba-pilot-42/operating-point.json --output results/celeba-pilot-42/final-shift.json
```

## Compute

The installed Windows runtime has PyTorch 2.14.1+cpu and a driver-visible
RTX 4050 Laptop GPU with 6 GiB of VRAM. Local CPU avoids an extra installation
or transferring licensed labels and should be adequate for the approved
subset. The 1–3 minute estimate is provisional until the first real run.
Install a CUDA build in a separate environment only if timing warrants it.
Kaggle can attach its hosted images and supply a notebook GPU. Use an external
runtime only if the CUHK access terms explicitly permit placing the restricted
annotations there. [PyTorch Windows setup](https://pytorch.org/get-started/locally/) · [Kaggle notebook accelerators](https://www.kaggle.com/docs/notebooks)
