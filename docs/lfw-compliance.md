# FindKin final submission runbook

## Submission files

- [Final IEEE report](../report/lfw-compliance-report.pdf)
- [Executed evidence notebook](../report/lfw-compliance-analysis.ipynb)
- [Public reproduction and checkpoint restoration](public-reproduction.md)
- [Official requirement audit](../report/AI341_REQUIREMENTS.md)
- [Standalone model card](../MODEL_CARD.md) and [viva guide](FINDKIN_LEARNING_GUIDE.md)

The bundle omits raw photographs, identity-bearing manifests, weights and
gallery embeddings. Use this authorized local workspace for the live demo
and keep those assets in approved storage. Earlier versions remain available
as historical evidence.

## Targets and measured outcomes

| Priority and original target | Achieved result |
|---|---|
| 1. Unknown validation FAR at most 5% to limit reviewer false leads | 4/100 at the refitted validation cutoff and 9/150 (6%) in the fresh test. |
| 2. Useful leading candidates for independently reviewed identity search | Fresh Rank-1 25/100, Rank-5 53/100. The original suggested high-cost group recall cannot be measured as such because LFW lacks stakeholder-defined high-cost classes. |
| 2. Suggested shifted macro-F1 at least 75% | 0%. All 80 enrolled shifted probes were rejected. Tuned Rank-1 fell from 23.75% to 12.5% on the same locked photos. |
| 3. At most 25M parameters and 100 ms CPU forward | 159,360 parameters, 1.171 ms median in the common validation timing panel; excludes intake and ranking. |
| Trust diagnostic: ECE at most 0.10 | Fresh ECE 0.09139, but Brier 0.09987 versus constant 0.09790. The gate and model are unsuitable for consequential confirmation. |

## Run the demo from the project root

```powershell
$Python = "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"
$Demo = "outputs/lfw-tuning-v2/demo"
& $Python app.py --model "$Demo/findkin_embedding.pt" --gallery "$Demo/gallery.npz" --operating-point "$Demo/operating-point.json"
```

Open `http://127.0.0.1:7860`. Supply an authorized aligned face locally.
This bundle holds the exact evaluated weights, a frozen cosine cutoff and
only development validation gallery embeddings. Candidate scores indicate
similarity and prompt independent human review.

## Reproduce without opening final tests

The run environment was CPython 3.13.7, Torch 2.14.1+cpu and four Torch
threads on an i7-13650HX. [Dependency pins](../requirements-lfw.txt) record
the working environment. Use the verified existing raw data and manifests,
or prepare them in a separate authorized workspace with these commands:

```powershell
& $Python -m scripts.fetch_lfw_raw
& $Python scripts/prepare_lfw.py --root data/raw/lfw/lfw_funneled --plan configs/lfw-split-plan.json --output data/manifests/lfw-pilot.json
& $Python -m scripts.prepare_lfw_tuning
```

Skip manifest preparation where the existing official manifests are
present; the scripts protect existing outputs. The original raw
LFW file archive is checksum-pinned; no real faces are redistributed.
The two natural non-face controls are the scikit-learn Creative Commons
sample images, used without reproduction in the report.
[LFW reference](https://people.cs.umass.edu/~elm/papers/lfw.pdf) · [Sample dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_sample_images.html)

Run development-only commands into fresh output locations:

```powershell
& $Python -B -c "from pathlib import Path; import torch; from findkin.config import FindKinConfig; from findkin.lfw_study import fit_models; torch.set_num_threads(4); fit_models(FindKinConfig.load('configs/lfw-baseline.json'), Path('outputs/lfw-validation-repro'))"
& $Python -m findkin.lfw_tune spatial_triplet --seed 42 --output outputs/lfw-tuning-repro/spatial_triplet/seed-42 --threads 4
& $Python -m findkin.lfw_tune spatial_triplet --seed 123 --output outputs/lfw-tuning-repro/spatial_triplet/seed-123 --threads 4
& $Python -m findkin.lfw_compliance_dev --output results/lfw/development-repro
& $Python -m findkin.lfw_compliance_calibration --output results/lfw/development-repro
& $Python -m pytest -q -p no:cacheprovider
& .\.tools\tectonic.exe --outdir report report/lfw-compliance-report.tex
```

The compliance development commands use the original frozen experiment
artifacts already on this machine. The development-only ablation helper
does not invoke the historical clean-test entry point. The executed notebook
reads evidence JSON and figures without training or access to either final
dataset. Use the [original shift result](../results/lfw/compliance/locked-shift.json)
and [receipt](../results/lfw/compliance/locked-shift-opened.json), plus the
[fresh result](../results/lfw/tuning-v2/fresh-final.json), as the immutable
reporting records. Do not clear either receipt to run a second evaluation.
