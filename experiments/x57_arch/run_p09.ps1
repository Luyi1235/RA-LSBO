# One entry for 48 P0.8 calls plus 648 P0.9 calls. All archives are keyed by code SHA.
param(
    [Parameter(Mandatory=$true)][ValidatePattern('^[0-9a-f]{40}$')][string]$ExpectedSha,
    [switch]$PrepareOnly
)
$ErrorActionPreference = 'Stop'
$py = 'C:\Users\pc\.conda\envs\Rcaide_vsp\python.exe'
$entry = 'experiments\x57_arch\run.py'
$homeRuns = 'D:\RA-LSBO\runs'
Push-Location -LiteralPath (Join-Path $PSScriptRoot '..\..')
try {
    $head = git rev-parse HEAD
    if ($LASTEXITCODE -or $head -ne $ExpectedSha) { throw 'Wrong P0.9 commit' }
    $status = git status --porcelain --untracked-files=no
    if ($LASTEXITCODE -or $status) { throw 'Expected clean worktree' }
    $short = $head.Substring(0,10)
    $prior = 'x57-arch-b-validation-d411c3a207'
    $earlier = git ls-remote origin "refs/heads/results/$prior-n48"
    if ($LASTEXITCODE) { throw 'Cannot check original P0.8 branch' }
    $oldTasks = Join-Path $homeRuns "$prior\tasks"
    $started = Get-ChildItem -Path "$oldTasks\*\*\*\started.json" -ErrorAction SilentlyContinue
    if ($started -and -not $earlier) { throw 'Original P0.8 already started. Resume it before running this bundle.' }
    $stages = @()
    foreach ($stage in @('validation','atlas')) {
        if ($stage -eq 'validation' -and $earlier) {
            Write-Output "Using existing P0.8 archive $earlier"
            continue
        }
        $n = if ($stage -eq 'validation') { 48 } else { 648 }
        $id = "x57-arch-b-$stage-$short"
        $ref = "refs/heads/results/$id-n$n"
        $remote = git ls-remote origin $ref
        if ($LASTEXITCODE) { throw 'Cannot inspect result branch' }
        if ($remote) {
            Write-Output "Already published $remote"
            continue
        }
        $stages += [pscustomobject]@{Name=$stage; Calls=$n; Id=$id; Ref=$ref; Root=(Join-Path $homeRuns $id)}
    }
    if (-not $stages.Count) { return }
    git fetch origin results/x57-arch-b-qualify-3c5895e559-n12 results/x57-arch-b-allocation-8a59299f38-n12 results/x57-arch-b-cost-80a2b64073-n12 results/x57-arch-b-current-4a867df438-n12 results/x57-arch-b-hardware-b971ee4912-n12 results/x57-arch-b-survey-b3c331425f-n36
    if ($LASTEXITCODE) { throw 'Missing historical results' }
    & $py -B -m unittest experiments.x57_arch.test_arch experiments.x57_arch.test_allocation experiments.x57_arch.test_cost experiments.x57_arch.test_nacelle experiments.x57_arch.test_drive_audit experiments.x57_arch.test_current experiments.x57_arch.test_hardware experiments.x57_arch.test_survey experiments.x57_arch.test_validation experiments.x57_arch.test_atlas
    if ($LASTEXITCODE) { throw 'Offline tests failed' }
    foreach ($job in $stages) {
        & $py -B -u $entry --case B --stage $job.Name --workers 12 --prepare-only
        if ($LASTEXITCODE) { throw 'Preparation failed' }
        $plan = Get-Content -LiteralPath (Join-Path $job.Root 'plan.json') -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($plan.code -ne $head -or $plan.stage -ne $job.Name -or $plan.expected_calls -ne $job.Calls -or
            $plan.direction -ne 'diagnostic' -or $plan.workers -ne 12) { throw 'Invalid experiment plan' }
        if ($job.Name -eq 'validation' -and ($plan.frozen.gate.Count -ne 6 -or
            $plan.frozen.predictors.Count -ne 144 -or $plan.rosters.'0'.points.Count -ne 48)) { throw 'Invalid P0.8 plan' }
        if ($job.Name -eq 'atlas' -and ($plan.slots.Count -ne 504 -or $plan.blocks.Count -ne 88 -or
            $plan.confirmation_pool.Count -ne 336 -or ($plan.checkpoints -join ',') -ne '216,504,648')) { throw 'Invalid P0.9 plan' }
    }
    if ($PrepareOnly) { return }
    foreach ($job in $stages) {
        Write-Output "Running $($job.Name) with budget $($job.Calls)"
        & $py -B -u $entry --case B --stage $job.Name --workers 12
        if ($LASTEXITCODE) { throw 'Inspect log and worker receipts before resuming' }
        $folder = Join-Path $job.Root ($job.Id + '-n' + $job.Calls)
        $receipt = Get-Content -LiteralPath "$folder\commit.json" -Raw -Encoding UTF8 | ConvertFrom-Json
        $remote = git ls-remote origin $job.Ref
        if ($LASTEXITCODE -or -not $remote -or ($remote -split '\s+')[0] -ne $receipt.sha) { throw 'Remote SHA mismatch' }
        $report = Get-Content -LiteralPath "$folder\report.json" -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($report.new_calls -ne $job.Calls -or $report.peak -gt 12) { throw 'Incorrect accounting' }
        Write-Output "$remote calls=$($report.new_calls) peak=$($report.peak) inspect=$($report.errors -join ',')"
    }
} finally {
    Pop-Location
}
