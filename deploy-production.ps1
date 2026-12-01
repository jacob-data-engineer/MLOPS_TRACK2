[CmdletBinding()]
param([Parameter(Mandatory=$true)][string]$ImageTag, [switch]$IsolatedData)
$ErrorActionPreference = 'Stop'
$env:IMAGE_TAG = $ImageTag
$env:PORT = '8501'
$env:CONTAINER = 'ppe-pipeline-track2-test'
$env:APP_ROLE = 'stable'
$env:APP_BACKGROUND = 'on'
$env:TRACK2_RECORD_BACKEND = 'postgres'
$env:CATALOG_SCHEMA = if ($IsolatedData) { 'track2_prod' } else { 'track2_dev' }
$env:SHARE_DEV_DATA = if ($IsolatedData) { '0' } else { '1' }
$env:SKIP_LAMBDA = '1'
Push-Location $PSScriptRoot
try {
    & (Join-Path $env:ProgramFiles 'Git\bin\bash.exe') ./deploy.sh
    if ($LASTEXITCODE -ne 0) { throw "Production deployment failed (exit $LASTEXITCODE)." }
} finally { Pop-Location }
