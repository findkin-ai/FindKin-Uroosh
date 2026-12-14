# Public release and reproduction

## Included checkpoint

`artifacts/synthetic-demo/` contains the seed-42 synthetic CNN, its generated-data gallery, and configuration. The checkpoint loader uses a PyTorch weights-only state dict. Treat the synthetic result as a shortcut-learning control.

## Frozen LFW research bundle

The exact checkpoint, gallery embeddings and raw LFW images are deliberately left out pending redistribution clearance. On an authorized machine, copy the verified files from the private research workspace, preserving the layout below.

| Relative path | Verification |
|---|---|
| `outputs/lfw-tuning-v2/demo/findkin_embedding.pt` | SHA-256 `9e76c89342ee49553e4c52212892c9527692c46e2fb08317fbede3bc25abc036` |
| `outputs/lfw-tuning-v2/demo/gallery.npz` | SHA-256 `e9fe34e7b2e962cd9163ce57c820a72e58c8ed5a643f592d3242610f41caac05` |
| `outputs/lfw-tuning-v2/demo/config.json`, `operating-point.json` | Obtain from the same authorized run. The app checks the pinned cutoff and their provenance. |
| `data/manifests/lfw-pilot.json` and `data/raw/lfw/lfw_funneled/` | Authorized manifest and source images. The expected manifest and image hashes are checked during local use. |

For development replication from an empty workspace with appropriate LFW access:

```powershell
$Python = '.\.venv\Scripts\python.exe'
& $Python -m scripts.fetch_lfw_raw
& $Python -m scripts.prepare_lfw --root data/raw/lfw/lfw_funneled --plan configs/lfw-split-plan.json --output data/manifests/lfw-pilot.json
& $Python -m scripts.prepare_lfw_tuning
& $Python -m findkin.lfw_tune spatial_triplet --seed 42 --output outputs/lfw-training-reproduction/spatial_triplet/seed-42 --threads 4
```

Training replication is distinct from restoring the exact frozen weights. Differences in environment and floating-point execution may affect checkpoint bytes and scores. The saved clean and shifted evaluation outcomes are reporting records. Use them without reopening locked test partitions. [LFW paper and dataset documentation](https://people.cs.umass.edu/~elm/papers/lfw.pdf)

## Supplementary quality experiments

For the Flowers comparison, acquire the original Flowers archive from [TensorFlow](https://www.tensorflow.org/tutorials/load_data/images) and keep it under `data/raw/quality-flowers/flower_photos.tgz`. Retain its included attribution notice. Obtain the official PyTorch-hosted weights from the links below and keep the downloaded files under `outputs/quality-study/sources/`. The runners verify hashes and refuse to reuse an existing output folder. [TorchVision weight-use terms](https://docs.pytorch.org/vision/stable/models.html#general-information-on-pre-trained-weights)

- [MobileNetV3-Small](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth)
- [ResNet18](https://download.pytorch.org/models/resnet18-f37072fd.pth)
- [EfficientNet-B0](https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth)

```powershell
& $Python -m scripts.run_quality_study --output outputs/quality-study/flowers-v1-reproduction
& $Python -m scripts.run_quality_followup --earlier-manifest results/supplementary/flowers-v1/sources.json --output outputs/quality-study/flowers-v2-reproduction
```

For FEI, obtain authorized Original Images Part 1 directly from the [dataset provider](https://fei.edu.br/~cet/facedatabase.html). Keep the photos and derived manifest local. The capture-condition script checks the two expected slots and the published experiment checks the prepared manifest digest.

```powershell
& $Python -m scripts.fei_capture_condition prepare --root 'C:\path\to\authorized\fei-images'
& $Python -m scripts.fei_lighting_experiment --root 'C:\path\to\authorized\fei-images' --output outputs/fei-capture-condition/reproduction
```

Per-subject FEI predictions and its input manifest remain local. The public aggregate paired analysis remains available in `results/quality-paired-audit-2026-12-14.json`. For a full paired replay, supply authorized local FEI artifacts at the paths expected by `scripts.audit_saved_comparisons`. Flowers performance uses artificial degradations and FEI predicts capture slots. Neither study warrants production image warnings.

The public repository contains updated sources and historical aggregate evidence. The earlier private coursework bundle and the team repository's history are independent artifacts.
