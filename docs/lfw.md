# LFW experiment and reproduction

The locally acquired funneled archive had SHA-256
`b47c8422c8cded889dc5a13418c4bc2abbda121092b3533a83306f90d900100a`
and was 243,346,528 bytes in transit. It came from the public source pinned by
the scikit-learn loader. LFW is used here for local academic research. The
release comprises third-party photos. Keep originals off the submission and
public gallery. The custom identity-held-out retrieval split is distinct from
the official LFW verification protocol.
[Source loader](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/_lfw.py) ·
[LFW paper](https://people.cs.umass.edu/~elm/papers/lfw.pdf)

The [raw audit](../results/lfw/acquisition-audit.json) recorded 13,233 JPEGs,
5,749 identity directories, no corrupt images and no additional exact
decoded duplicates. Three near-duplicate candidates were screened out.
The [study results](../results/lfw/study/metrics.json) record the fixed
split, 15 model runs, test metrics and locked status. Useful companion files
are the [operating point](../results/lfw/study/operating-point.json) and
[five-case failure review](../results/lfw/study/failure-review.json).
No LFW identities, photos or personal data are needed to read the notebook.

## Reproduce

Use the existing Windows CPython 3.13.7 environment or provision an
equivalent one with [requirements-lfw.txt](../requirements-lfw.txt).
The study used the Torch 2.14.1 CPU build, Gradio 5.29.1 and four threads
on an Intel Core i7-13650HX. Fresh installation of all pins was outside
this run. In a fresh environment select the CPU PyTorch wheel and then
install the remaining pinned packages. Use the CUDA build only for a
separately authorized experiment with matching configuration.

```powershell
$FindKinPython = "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"
& $FindKinPython -m scripts.fetch_lfw_raw
& $FindKinPython scripts/prepare_lfw.py --root data/raw/lfw/lfw_funneled --plan configs/lfw-split-plan.json --output data/manifests/lfw-pilot.json
& $FindKinPython -m findkin.lfw_study --config configs/lfw-baseline.json --model-root outputs/lfw-reproduction --output results/lfw/reproduction --threads 4
& $FindKinPython -m pytest -q -p no:cacheprovider
```

The existing manifest and shift companion are reusable as-is. On the current
workspace, skip that preparation command if the manifest already exists.
If intentionally rebuilding the split for a provenance comparison, use a new
manifest filename and point a copied config to it. The study selects on
validation, saves the operating point and then evaluates clean test once.
Centroids, scores and the configuration in each bundle belong to that bundle.

## Demonstrate the selected checkpoint

```powershell
$Model = "outputs/lfw-study/baseline/seed-42"
& $FindKinPython app.py --model "$Model/findkin_embedding.pt" --gallery "$Model/gallery.npz" --operating-point results/lfw/study/operating-point.json
```

Open `http://127.0.0.1:7860`. For the LFW demo use an authorized query locally.
The validation gallery and cutoff are both bound to this model. Its empirical
rejection performance is poor. Use the synthetic example in the default app
if an authorized real query is unavailable at the demonstration.

The following locked command is for after separate approval. It has not been
run with the unlock flag on LFW. It pairs clean and doubly corrupted versions
of the same held-out views for an interpretable rank change.

```powershell
& $FindKinPython final_eval.py --model "$Model/findkin_embedding.pt" --operating-point results/lfw/study/operating-point.json --output results/lfw/study/final-shift.json --unlock-final-shift
```

The [IEEE report](../report/lfw-report.pdf) was compiled with Tectonic 0.17.0
and checked at four pages. The [executed notebook](../report/lfw-analysis.ipynb)
reads the saved study and shows the measured plots. The [learning
guide](FINDKIN_LEARNING_GUIDE.md) explains the code and math for the viva.
