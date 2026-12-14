# FindKin localhost research workspace

## Install and start

Use the existing 64-bit CPython environment with the audited LFW dependencies in
[requirements-lfw.txt](../requirements-lfw.txt). The web pass was tested with
Python 3.13.7, CPU PyTorch, FastAPI 0.136.1, Uvicorn 0.46.0 and Node 24.11.1.
On a new environment install the [web requirements](../requirements-web.txt)
alongside the LFW requirements. Node 22.12+ or 24 can build the frontend.

From the project directory, install the locked frontend packages once.

```powershell
npm.cmd --prefix web ci
```

Start the application. The launcher builds if necessary and serves both the UI
and API on the same origin. Once packages are installed the launch needs no
internet connection.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/start-findkin.ps1
```

Open **http://127.0.0.1:8000**. Use `-Rebuild` after frontend edits, `-Port
8001` if port 8000 is occupied, or `-Python C:\path\to\python.exe` to
select a different installed environment. Ctrl+C stops the server.

For frontend development, leave the launcher running on port 8000 and use
`npm.cmd --prefix web run dev` in a second terminal. Vite serves
`http://127.0.0.1:5173` and proxies API requests to port 8000.

## Local architecture and scope

Live retrieval, live perturbations and cosine-targeted Grad-CAM load the pinned development bundle. Research Results separately shows saved LFW benchmarks and the first Flowers study. The [submission audit](submission-technical-audit.md) records the independent quality follow-up, grouped comparison and matching CLI validation result. The CLI respects the configured spatial pooling and the historical evaluator retains its pinned metric implementation.

The separate [private case workspace](case-workspace.md) adds fictional reporting,
SQLite tracking and metadata-based human review. It uses its own FastAPI router
and separate reporter and reviewer access. Its data stays outside Photo Search and its reference gallery.

| Path | Responsibility |
| --- | --- |
| `web/main.tsx`, `style.css` and `refinement.css` | Navigation, responsive shell, theme preferences, home, model information and About |
| `web/workspace.tsx` | Upload, ranking, gallery, attribution and live perturbations |
| `web/analytics.tsx` and `quality.tsx` | Lazy-loaded charts and accessible data tables from saved retrieval and quality metrics |
| `web/api.ts` and `components.tsx` | Typed request data and shared interface components |
| `findkin/web.py` | Model startup, hash verification, local API and production static hosting |
| `findkin/demo_inference.py` | Shared Gradio and web preprocessing, gallery validation and ranking |
| `findkin/web_evidence.py` | Saved metric subsets for charts |

Startup loads `outputs/lfw-tuning-v2/demo/findkin_embedding.pt`,
`gallery.npz`, `config.json` and `operating-point.json`. It checks the
freeze, checkpoint and gallery hashes and verifies the bundle against the
development manifest. The CNN uses 64 × 64 RGB bicubic inputs, projects
to an L2-normalized 128-D embedding and searches cached embeddings via cosine.
The winning reference for each identity is retained in rank order, and the
leading cosine is compared with cutoff `0.8194849491119385` at full precision.

The API serves original validation gallery thumbnails and eight identity-distinct
validation probes with generated session-independent IDs. Display thumbnails are
144 px. On prepared-example requests, model inputs come directly from the
source loader at 64 px so display thumbnails cannot change the score.
User uploads accept JPEG or PNG up to 8 MiB and 16 megapixels. Queries and
attributions are processed in memory. The browser holds the current query for
review until reset, replacement or reload. The service binds to loopback and
does not serve the raw dataset path. The frontend makes no third-party requests
during normal use. Keep identifiable LFW images within an authorized workstation.

Analytics uses existing experiment JSON, including the fresh evaluation and
previously saved paired shift. The charts do not open final or shifted test
images. Image-wise benchmark ranking and the app’s distinct-identity ranking
have different units. Live perturbations compare a single original validation
probe and do not constitute benchmark evidence.

## API

| Method and path | Response |
| --- | --- |
| GET `/api/health` | Model and evidence readiness |
| GET `/api/model` | Frozen model dimensions, checksum, cutoff and gallery counts |
| GET `/api/gallery` | Pseudonymous validation references and development examples |
| GET `/api/gallery/{row}` | Development reference thumbnail |
| GET `/api/examples/{id}` | Development example preview |
| POST `/api/inference` | Accepts raw image bytes and returns top five distinct candidates, cosine scores, the gate and CPU duration |
| POST `/api/examples/{id}/inference` | Same ranking for a prepared validation query |
| POST `/api/explain/{row}` | Accepts raw image bytes and returns query, heatmap and overlay for the target reference |
| POST `/api/examples/{id}/explain/{row}` | Same attribution for a prepared validation query |
| POST `/api/robustness/{id}` | Accepts JSON for brightness multiplier, box-blur kernel in pixels, JPEG quality and center mask side fraction |
| GET `/api/evidence` | Scope-separated saved metrics and chart data |

## Verification and troubleshooting

```powershell
$FindKinPython = "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"
npm.cmd --prefix web run build
& $FindKinPython -B -m pytest -q -p no:cacheprovider
& $FindKinPython -B scripts/smoke_findkin_browser.py
```

The optional browser check needs Microsoft Edge and `websocket-client==1.8.0`
in the test environment. Add `--screenshots docs/screenshots` to capture the
dashboard, analytics and mobile views. Browser testing uses a temporary profile
and a development reference solely to verify the uploaded-image path.
The verified build passed 28 Python tests and the eight-route Edge smoke run.
See the [fictional reviewer dashboard](screenshots/findkin-review-dashboard.png) and [mobile connection card](screenshots/findkin-review-mobile.png).

- If the page opens but reports **Model unavailable**, check the terminal
  for the missing or mismatched bundle asset or LFW development image. Keep the
  existing bundle and authorized manifest together. Saved charts remain available
  if their evidence files pass loading. No sample gallery is substituted.
- If a page is stale after a build, restart the launcher and reload the browser.
- If only the React build is unavailable, the Gradio fallback uses the same
  local checkpoint and cutoff.

```powershell
$FindKinPython = "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"
$FindKinDemo = "outputs/lfw-tuning-v2/demo"
& $FindKinPython -B app.py --model "$FindKinDemo/findkin_embedding.pt" --gallery "$FindKinDemo/gallery.npz" --operating-point "$FindKinDemo/operating-point.json"
```

Open `http://127.0.0.1:7860` and provide a distinct, authorized development
probe from the original validation role. [Instructor walkthrough](findkin-demo-walkthrough.md).
