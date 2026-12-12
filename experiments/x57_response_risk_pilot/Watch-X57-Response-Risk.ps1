param([string]$OutputDir, [switch]$Once)
$workspace = Split-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) -Parent
$active = Join-Path $workspace 'runs\x57-response-risk-pilot-active.json'
do {
    $batch = $null
    try { if (Test-Path -LiteralPath $active) { $batch = Get-Content -LiteralPath $active -Raw | ConvertFrom-Json } } catch {}
    $directory = if ($OutputDir) { $OutputDir } elseif ($batch) { $batch.output }
    $state = $null
    if ($directory) {
        $progress = Join-Path $directory 'progress.json'
        try { if (Test-Path -LiteralPath $progress) { $state = Get-Content -LiteralPath $progress -Raw | ConvertFrom-Json } } catch {}
    }
    if ($state) {
        $processes = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue)
        $live = @($processes | Where-Object {
            $_.CommandLine -and $_.CommandLine.Contains('--physical-worker') -and $_.CommandLine.Contains($directory)
        }).Count
        $eta = if ($null -eq $state.eta_seconds) { 'pending' } else { [TimeSpan]::FromSeconds($state.eta_seconds).ToString() }
        Write-Host ('{0:yyyy-MM-dd HH:mm:ss}  {1} | settled {2}/{3} | started {4} | physical workers {5}/{6} | failed {7}' -f `
            (Get-Date), $state.status, $state.settled, $state.planned, $state.started, $live, $state.workers, $state.failed)
        Write-Host ('  Elapsed {0} | ETA {1} | best Wh full={2} masked={3}' -f `
            [TimeSpan]::FromSeconds($state.elapsed_seconds), $eta, $state.best_Wh.response_full, $state.best_Wh.response_masked)
        if ($state.recent) {
            Write-Host ('  Last event: seed={0} arm={1} evaluation={2} {3}' -f $state.recent.seed, $state.recent.arm, $state.recent.evaluation, $state.recent.event)
        }
        if ($state.errors) { $state.errors.PSObject.Properties | ForEach-Object { Write-Host ('  {0}: {1}' -f $_.Name,$_.Value) } }
        $publication = Join-Path $directory 'published.json'
        if (Test-Path -LiteralPath $publication) {
            $result = Get-Content -LiteralPath $publication -Raw | ConvertFrom-Json
            Write-Host ('  GitHub {0} {1}' -f $result.branch, $result.sha)
            break
        }
        if ($state.status -in @('incomplete','paused')) { break }
        if ($batch -and $batch.output -eq $directory -and -not ($processes | Where-Object ProcessId -eq $batch.pid)) {
            Write-Host '  Coordinator stopped. Check launch logs or resume the batch.'
            break
        }
    } else { Write-Host 'Waiting for the X-57 response-risk batch to start.' }
    if ($Once) { break }
    Start-Sleep -Seconds 60
} while ($true)
