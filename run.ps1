param(
    [Parameter(Mandatory, Position=0)]
    [ValidateSet("doctor","smoke","start","status","pause","resume","verify")]
    [string] $Command
)
$ErrorActionPreference = "Stop"
Push-Location -LiteralPath $PSScriptRoot
try {
    $Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $Python)) { throw "Set up the project environment using docs/RUNBOOK.md." }
    $env:PYTHONPATH = Join-Path $PSScriptRoot "src"
    $env:PYTHONUTF8 = "1"
    $env:HF_HUB_DISABLE_TELEMETRY = "1"
    $env:TOKENIZERS_PARALLELISM = "false"
    $env:HF_HUB_CACHE = Join-Path $PSScriptRoot ".local\hub"
    $env:TORCH_HOME = Join-Path $PSScriptRoot ".local\torch"
    & $Python -m distill.runner $Command
    $result = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $result
