param([string]$OutputDir, [switch]$Once)
$workspace = Split-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) -Parent
$active = Join-Path $workspace 'runs\x57-cold-nested-four-active.json'
do {
    $directory = $OutputDir
    if (-not $directory -and (Test-Path -LiteralPath $active)) {
        try { $directory = (Get-Content -LiteralPath $active -Raw | ConvertFrom-Json).output } catch {}
    }
    $state = $null
    if ($directory) {
        $progress = Join-Path $directory 'progress.json'
        if (Test-Path -LiteralPath $progress) {
            try { $state = Get-Content -LiteralPath $progress -Raw | ConvertFrom-Json } catch {}
        }
    }
    if ($state) {
        $live = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue | Where-Object {
            $_.CommandLine -and $_.CommandLine.Contains('--physical-worker') -and $_.CommandLine.Contains($directory)
        }).Count
        Write-Host ('{0:yyyy-MM-dd HH:mm:ss}  {1} | settled {2}/{3} | started {4} | physical workers {5}/{6}' -f `
            (Get-Date), $state.status, $state.settled, $state.planned, $state.started, $live, $state.workers)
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
    } else { Write-Host 'Waiting for the X-57 four-arm batch to start.' }
    if ($Once) { break }
    Start-Sleep -Seconds 60
} while ($true)
