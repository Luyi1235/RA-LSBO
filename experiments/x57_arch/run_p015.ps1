# Run from the pinned P0.15 worktree. No qualification or BO dispatch.
param(
    [Parameter(Mandatory=$true)][ValidatePattern('^[0-9a-f]{40}$')][string]$ExpectedSha,
    [switch]$PrepareOnly
)
$ErrorActionPreference = 'Stop'
$py = 'C:\Users\pc\.conda\envs\Rcaide_vsp\python.exe'
$entry = 'experiments\x57_arch\run.py'
Push-Location -LiteralPath (Join-Path $PSScriptRoot '..\..')
try {
    foreach ($var in 'OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS') {
        Set-Item -Path "Env:$var" -Value '1'
    }
    $head = git rev-parse HEAD
    if ($LASTEXITCODE -or $head -ne $ExpectedSha) { throw 'Wrong P0.15 commit' }
    $status = git status --porcelain --untracked-files=no
    if ($LASTEXITCODE -or $status) { throw 'Expected clean worktree' }
    $id = 'x57-arch-b-area-' + $head.Substring(0,10)
    $root = Join-Path 'D:\RA-LSBO\runs' $id
    $ref = "refs/heads/results/${id}-n132"
    $remote = git ls-remote origin $ref
    if ($LASTEXITCODE) { throw 'Unable to check result branch' }
    if ($remote) {
        Write-Output "Existing result, no new dispatch. $remote"
        return
    }
    git fetch origin results/x57-arch-b-qualify-3c5895e559-n12 results/x57-arch-b-allocation-8a59299f38-n12 results/x57-arch-b-cost-80a2b64073-n12 results/x57-arch-b-current-4a867df438-n12 results/x57-arch-b-hardware-b971ee4912-n12 results/x57-arch-b-survey-b3c331425f-n36 results/x57-arch-b-atlas-098cee2ca1-n648 results/x57-arch-b-breadth-6ffb782956-n72 results/x57-arch-b-liftmap-a8b48d93e7-n72
    if ($LASTEXITCODE) { throw 'Missing historical results' }
    & $py -B -m unittest experiments.x57_arch.test_arch experiments.x57_arch.test_allocation experiments.x57_arch.test_cost experiments.x57_arch.test_nacelle experiments.x57_arch.test_drive_audit experiments.x57_arch.test_current experiments.x57_arch.test_hardware experiments.x57_arch.test_survey experiments.x57_arch.test_validation experiments.x57_arch.test_atlas experiments.x57_arch.test_exposure experiments.x57_arch.test_refinement experiments.x57_arch.test_lift_audit experiments.x57_arch.test_liftmap experiments.x57_arch.test_area_trade
    if ($LASTEXITCODE) { throw 'Offline tests failed' }
    & $py -B -u $entry --case B --stage area --workers 12 --prepare-only
    if ($LASTEXITCODE) { throw 'Preparation failed' }
    $plan = Get-Content -LiteralPath "$root\plan.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($plan.code -ne $head -or $plan.stage -ne 'area' -or $plan.expected_calls -ne 132 -or
        $plan.rosters.'0'.points.Count -ne 132 -or $plan.direction -ne 'diagnostic' -or
        $plan.refinement.exposure.auxiliary_exposed_fraction -ne 0.8 -or $plan.refinement.exposure.main_exposed_fraction -ne 0.8 -or
        $plan.refinement.exposure.wingtip_fraction -ne 1 -or $plan.refinement.exposure.leading_edge_fraction -ne 0.8 -or
        $plan.refinement.extra.Count -ne 2 -or $plan.refinement.variations.Count -ne 12 -or
        $plan.slots.Count -ne 132 -or $plan.workers -ne 12) { throw 'Invalid P0.15 plan' }
    if ($plan.reuse.Count -ne 12 -or $plan.blocks.Count -ne 16 -or
        ($plan.area_trade.anchors -join ',') -ne '22,34,40,66' -or
        $plan.area_trade.source -ne 'fc9cf90ba39f8f55af993c748d5ff5f83871f390' -or
        $plan.area_trade.payload_kg -ne 61.5 -or $plan.area_trade.controls.angles_deg.Count -ne 3 -or $plan.area_trade.controls.angles_deg[0] -ne 8 -or
        $plan.area_trade.controls.angles_deg[1] -ne 10 -or $plan.area_trade.controls.angles_deg[2] -ne 12 -or
        ($plan.area_trade.controls.added -join ',') -ne '40,22,34,54' -or
        $plan.area_trade.controls.grids.Count -ne 5 -or $plan.area_trade.controls.diagnostic_only -ne $true -or
        $plan.area_trade.controls.shares_optimizer_feedback -ne $false) { throw 'Invalid liftmap protocol' }
    if ($PrepareOnly) { return }
    & $py -B -u $entry --case B --stage area --workers 12
    if ($LASTEXITCODE) { throw 'Inspect log and worker receipts before resuming' }
    $folder = Join-Path $root ($id + '-n132')
    $receipt = Get-Content -LiteralPath "$folder\commit.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    $remote = git ls-remote origin $ref
    if ($LASTEXITCODE -or -not $remote -or ($remote -split '\s+')[0] -ne $receipt.sha) { throw 'Remote SHA mismatch' }
    $report = Get-Content -LiteralPath "$folder\report.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($report.code -ne $head -or $report.new_calls -ne 132 -or $report.peak -gt 12 -or
        $report.errors.Count -ne 0 -or $report.stage -ne 'area') { throw 'Review uploaded report' }
    if ($report.reused -ne 12 -or $report.total_designs -ne 144) { throw 'Wrong comparison panel' }
    if ($report.unresolved.Count) { Write-Warning 'Inspect unresolved comparisons before interpretation' }
    $remote
    Get-Content -LiteralPath "$folder\report.json" -Raw -Encoding UTF8
} finally {
    Pop-Location
}
