[CmdletBinding()]
param(
    [string]$Python = 'C:\Users\pc\.conda\envs\Rcaide_vsp\python.exe',
    [string]$ExternalPython = 'D:\RA-LSBO\x57-baseline-py311\Scripts\python.exe',
    [string]$Physical = 'D:\RA-LSBO\x57-qualification-v1-final\physical-base',
    [string]$Runs = 'D:\RA-LSBO\runs',
    [ValidateSet(16, 32, 48, 64)][int]$Until = 64,
    [switch]$Run
)
$ErrorActionPreference = 'Stop'
foreach ($item in @($Python, $ExternalPython, $Physical)) {
    if (-not (Test-Path -LiteralPath $item)) { throw "Set the correct path for $item" }
}
$results = '27625f66eef2515ffb940103f5631e2fe28f33f1'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$entry = Join-Path $PSScriptRoot 'external20.py'
& git -C $root rev-parse --verify --quiet "$results^{commit}" | Out-Null
if ($LASTEXITCODE -ne 0) {
    & git -C $root fetch --no-tags --depth=1 origin $results
    if ($LASTEXITCODE -ne 0) { throw 'Could not fetch the pinned R9 results' }
}
$mode = if ($Run) { '--run' } else { '--check' }
& $Python -B -u $entry --physical $Physical --runs $Runs --external-python $ExternalPython --workers 90 --until $Until $mode
if ($LASTEXITCODE -ne 0) { throw 'R9 external comparison failed. Inspect the logs before resuming.' }
