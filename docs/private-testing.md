# Reproduce FindKin end-to-end tests

See the [generated-fixture verification report](../results/testing/framework-smoke.md) for results, timings and screenshots.

The case suite files fictional reports with generated attachments by default.
The monitor uses dates, locations, age and descriptions. An alert is a lead
for human review. The separate frozen CNN suite ranks authorized development
images in its fixed research gallery and reports cosine and threshold behavior.
It does not enroll case attachments.

## Windows quick start

After the README installation and frontend build, run from the repository root:

```powershell
$Python = '.\.venv\Scripts\python.exe'
& $Python -m scripts.run_private_testing --output-name generated-smoke.json
& $Python -m scripts.smoke_case_browser --screenshots data/private-testing/test-results/browser-generated
# Optional, with the authorized and checksum-pinned local LFW bundle in place
& $Python -m scripts.run_private_testing --research --output-name research-smoke.json
```

The public snapshot can run the full case suite without the frozen LFW bundle.
The research panel may report an unavailable model in this configuration.

The scenario runner uses a fresh temporary SQLite workspace for each scenario
and closes and reopens the app against that workspace to check persistence.
The browser script starts two localhost server processes on a temporary port
and verifies the full UI restart. It requires Microsoft Edge and
`websocket-client`; supply `--edge` if Edge is installed elsewhere. If needed,
install the browser dependency with `& $Python -m pip install websocket-client`.
Screenshots contain only generated fixtures. Use a fresh output name and screenshot
directory when preserving earlier evidence.

## Bring authorized images

Create these directories if they do not already exist:

```powershell
'missing','found','unrelated','robustness','test-results' |
  ForEach-Object { New-Item -ItemType Directory -Force "data/private-testing/$_" | Out-Null }
```

Use generated images or files you have permission to use for this test. Store
case photos in `missing/`, `found/`, or `unrelated/`. Store independent CNN
inputs in `robustness/`. Use still JPEG or PNG files under 4 MiB and 16
megapixels. Record the intended roles and pairs by filename in the ignored
`data/private-testing/scenarios.json`. Ground truth for each pair comes from
your test design. The runner does not infer who appears in a file.

```json
{
  "authorized": true,
  "scenarios": {
    "missing-first": {"missing": "missing-a.png", "found": "found-a.png"},
    "found-first": {"missing": "missing-b.png", "found": "found-b.png"},
    "unrelated-different": {"missing": "different-a.png", "found": "different-b.png"},
    "unrelated-similar": {"missing": "similar-a.png", "found": "similar-b.png"}
  },
  "robustness": []
}
```

Both files for an unrelated scenario go in `unrelated/`, even though one
plays the missing role and one the found role. If adding `robustness` filenames,
use `--research`. The entire private directory is Git-ignored.

```powershell
& $Python -m scripts.run_private_testing --private-plan --output-name authorized-cases.json
& $Python -m scripts.run_private_testing --private-plan --research --output-name authorized-full.json
```

When inspecting private attachments in a browser, use a separate session
with an environment override and port. Keep it open long enough to restart
against the same test database. Use a fresh directory for each independent run.

```powershell
$Session = Join-Path ([System.IO.Path]::GetTempPath()) ("findkin-manual-" + [guid]::NewGuid())
$PreviousCaseDir = $env:FINDKIN_CASE_DIR
try {
    $env:FINDKIN_CASE_DIR = $Session
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/start-findkin.ps1 -DemoCases -Port 8107
} finally {
    $env:FINDKIN_CASE_DIR = $PreviousCaseDir
}
```

Use `http://127.0.0.1:8107` for manual inspection. Keep any private screenshots
under `test-results/`. Never share receipt screens, contact fields, private
photographs, tracking tokens, or the manual session database.

## Expected outcomes and timing

- Either submission order yields one alert for a fictional pair with corresponding metadata. Review approval yields two separate reporter notices and simulated SMS records.
- Different metadata yields no alert. Distinct fictional people with deliberately matching metadata can be suggested. The suite checks that the reviewer can dismiss that false suggestion without reporter notifications.
- An authorized photo endpoint must return the right sanitized attachment for each case. The browser test exercises the two-column report cards, filters, tracking and responsive layout.
- Frozen CNN checks use approved development examples, a generated upload, optional authorized research-only uploads, and a corrupted payload. The app can score a non-face image. Scores and automatic suggestions cannot establish identity.
- The JSON report gives scenario-level expectations, actual results, status and elapsed time. Route timings use a local test transport and include request processing. The reported CNN timing covers model inference and gallery ranking. These timings do not measure production throughput.
- Publish only reviewed generated-fixture screenshots and sanitized aggregate reports. Keep private runs and their databases and inputs out of the public repo.
