# FindKin

FindKin is a local academic prototype with two separate workflows. A fictional case workspace supports reporting, private tracking, structured suggestions, and reviewer decisions. An image-retrieval research workspace demonstrates a PyTorch CNN, cosine ranking, Grad-CAM, and the limits of its LFW evaluation.

On the independent LFW cohort the frozen model reached **25% Rank-1**, correctly accepted **3 of 100** enrolled probes, and falsely accepted **9 of 150** unknown probes. Potential links and CNN scores are leads for human review. The system has no operational identification or emergency-response role.

## Run on Windows

Install 64-bit CPython 3.13, Node.js 22 or 24, npm, and Git. Run from the root of this repository in PowerShell.

```powershell
py -3.13 -m venv .venv
$Python = '.\.venv\Scripts\python.exe'
& $Python -m pip install --upgrade pip
& $Python -m pip install -r requirements-lfw.txt -r requirements-web.txt
npm.cmd --prefix web ci
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/start-findkin.ps1 -DemoCases -Rebuild
```

Open **http://127.0.0.1:8000**. Submit fictional found and missing reports from Home. Save the issued case ID and tracking token privately. Open **Reviewer workspace → Enter Reviewer Workspace** to see the authorized statistics, directories and connection cards. Approving a connection records a private notice and a simulated SMS. The demo database is isolated from the protected workspace, and startup leaves it empty until you file a report. The seed command is optional and intended only for a dedicated fictional demo workspace.

Case management and saved research analytics work without the private LFW bundle. Live LFW queries, gallery previews and Grad-CAM require the authorized files described below. Keep the app bound to localhost and use fictional records. [Architecture and API](docs/findkin-web.md) · [Case schema and privacy](docs/case-workspace.md) · [Instructor walkthrough](docs/findkin-demo-walkthrough.md)

## Run the included synthetic CNN

The archived synthetic state dict and gallery contain generated data only. Start the independent Gradio demo in a second PowerShell window, using the same Python environment.

```powershell
$Python = '.\.venv\Scripts\python.exe'
& $Python app.py --model artifacts/synthetic-demo/findkin_embedding.pt --gallery artifacts/synthetic-demo/gallery.npz
```

Open **http://127.0.0.1:7860**, choose **Load synthetic example**, and run retrieval. The synthetic generator produces shortcuts, and these scores are development evidence only.

## Tests and build

```powershell
$Python = '.\.venv\Scripts\python.exe'
& $Python -m pytest -q
npm.cmd --prefix web run build
```

Tests bound to the authorized face gallery skip if its bundle is absent. The full query and browser checks use an authorized local research copy and isolate fictional case test data. [Test and browser commands](docs/findkin-web.md)

## End-to-end testing with authorized images

Use the [testing runbook](docs/private-testing.md) to run the included generated
scenarios or assign your own authorized images to fictional reports. Run the
case suite in an isolated workspace and keep your photographs and test databases
private. See the [generated-fixture report](results/testing/framework-smoke.md)
for observed outcomes and local timings.


## Image-quality assessment

Open **Assess Image Quality** for local frozen R6 inference or **Image Quality Results** for the saved Flowers experiments. Follow the [redesign and launch guide](docs/product-redesign.md) and the [research supplement](TARGET_DRIVEN_DNN_RESEARCH/README.md) for model provenance, reproducibility and limitations.

## Evidence and reproduction

- [Public IEEE report](report/findkin-submission-audit.pdf), [analysis notebook](report/lfw-compliance-analysis.ipynb), [technical audit](docs/submission-technical-audit.md), and [model card](MODEL_CARD.md).
- [LFW aggregate evidence](results/lfw), [FEI and Flowers results](results/supplementary), and [paired statistical analysis](results/quality-paired-audit-2026-12-14.json).
- [Dataset acquisition, checkpoint restoration, and reproduction](docs/public-reproduction.md).
- [Learning guide](docs/FINDKIN_LEARNING_GUIDE.md) and [viva preparation](VIVA.md).

The MIT license covers the project code and documentation. Third-party datasets and weights retain their source terms. Public reports omit private student identifiers and face-derived illustrations. Notebook copies retain numerical evidence while omitting embedded figures. Restricted research assets and private case records remain in the authorized local workspace.

[Reviewer screenshot](docs/screenshots/findkin-review-dashboard.png) ? [Mobile screenshot](docs/screenshots/findkin-review-mobile.png)
