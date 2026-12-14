param(
    [string]$Python,
    [ValidateRange(1,65535)][int]$Port = 8000,
    [switch]$Rebuild,
    [switch]$DemoCases
)

$ErrorActionPreference = 'Stop'
$FindKinRoot = Split-Path -Parent $PSScriptRoot
$FindKinPreviousDemo = $env:FINDKIN_CASE_DEMO
$env:FINDKIN_CASE_DEMO = if ($DemoCases) { '1' } else { '0' }
Push-Location -LiteralPath $FindKinRoot
try {
    if (-not $Python) {
        $FindKinKnownPython = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313\python.exe'
        $Python = if (Test-Path -LiteralPath '.venv/Scripts/python.exe') {
            (Resolve-Path -LiteralPath '.venv/Scripts/python.exe').Path
        } elseif (Test-Path -LiteralPath $FindKinKnownPython) {
            $FindKinKnownPython
        } else {
            'python'
        }
    }
    & $Python -B -c "import uvicorn, fastapi, torch, PIL, numpy, sklearn, matplotlib, sqlalchemy"
    if ($LASTEXITCODE -ne 0) {
        throw 'Install requirements-web.txt in the FindKin Python environment or select it with -Python. See docs/findkin-web.md.'
    }
    if ($Rebuild -or -not (Test-Path -LiteralPath 'web/dist/index.html')) {
        if (-not (Test-Path -LiteralPath 'web/node_modules/.bin/vite.cmd')) {
            throw 'Install the locked frontend dependencies once with npm.cmd --prefix web ci.'
        }
        & npm.cmd --prefix web run build
        if ($LASTEXITCODE -ne 0) { throw 'The frontend build failed.' }
    }
    if ($DemoCases) { Write-Host "Fictional Demo Reviewer Mode uses a separate local database." }
    Write-Host "FindKin research workspace at http://127.0.0.1:$Port"
    & $Python -B -m uvicorn findkin.web:app --host 127.0.0.1 --port $Port --no-access-log
    if ($LASTEXITCODE -ne 0) { throw 'The local FindKin server stopped with an error.' }
} finally {
    $env:FINDKIN_CASE_DEMO = $FindKinPreviousDemo
    Pop-Location
}
