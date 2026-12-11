param(
    [string]$OutputDir = (Join-Path (Split-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) -Parent) 'runs\aircraft-two-step-performance'),
    [switch]$Once
)
$stateFile = Join-Path $OutputDir 'progress.json'
do {
    $state = $null
    if (Test-Path -LiteralPath $stateFile) {
        try { $state = Get-Content -LiteralPath $stateFile -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop }
        catch { Write-Host 'Progress file temporarily unavailable.' }
    }
    if ($null -ne $state) {
        Write-Host ('{0:HH:mm:ss}  {1}  {2}/{3}  elapsed {4}s  worker limit {5}  {6}' -f (Get-Date), $state.status, $state.completed, $state.total, $state.elapsed_seconds, $state.workers, $state.detail)
        if ($state.status -in @('complete', 'failed')) { break }
    } else { Write-Host "Waiting for $stateFile" }
    if ($Once) { break }
    Start-Sleep -Seconds 60
} while ($true)
