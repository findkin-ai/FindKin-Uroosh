# Full development runbook

The full protocol is written before preparation and pins the training code,
pilot model implementation, source manifest and study plan. The approved
grid contains R0, R1, R5 and R6 at seeds 42, 123 and 2026. The run directory
is runs/full-development. Calibration and final source groups are excluded
from every training input, epoch metric and latency trial.

To resume an interrupted development fit, use the same CPU Python
environment, protocol and source code. Run the following from the repository
root and replace the arm and seed with the interrupted fit.

~~~powershell
$Quality = Join-Path (Get-Location).Path 'experiments\target-driven-improvement'
$QualityPython = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313\python.exe'
$env:TMP = Join-Path $Quality 'scratch'
$env:TEMP = $env:TMP
$env:TMPDIR = $env:TMP
$env:PYTHONDONTWRITEBYTECODE = '1'
& $QualityPython -B -X utf8 (Join-Path $Quality 'train_full.py') --arm R6 --seed 2026
~~~

Each completed epoch atomically saves the model, optimizer state, epoch
history, best selected weights and PyTorch RNG state in resume.pt. A
completed fit skips optimization after its checkpoint and predictions have
passed checksum checks. For the 128 px arms, the encoded corruption canvas
is downsampled. R6 retains the 192 px grid. All arms share the same canvas
content before model input preprocessing.

The complete analysis reads saved predictions and histories and runs the
native-image latency benchmark on model-selection groups only. It records
each completed latency measurement separately. To rebuild the explanatory
report from the completed analysis without inference, use report_full.py.
The reports interpret raw ECE before any calibration. Calibration and final
evaluation have separate approval gates.
