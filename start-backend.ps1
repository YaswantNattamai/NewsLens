$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw 'Missing local Python environment. See README.md.'
}
# Bound CPU parallelism keeps interactive laptop inference responsive.
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
& $python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
exit $LASTEXITCODE
