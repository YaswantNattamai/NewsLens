$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot 'frontend')
if (-not (Test-Path -LiteralPath 'node_modules\vite\bin\vite.js')) {
    throw 'Frontend dependencies are missing. Run npm install in frontend.'
}
& node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5173
exit $LASTEXITCODE
