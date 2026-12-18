# Run from the pinned P0.12 worktree. No qualification or BO dispatch.
param(
    [Parameter(Mandatory=$true)][ValidatePattern('^[0-9a-f]{40}$')][string]$ExpectedSha,
    [switch]$PrepareOnly
)
$ErrorActionPreference = 'Stop'
$py = 'C:\Users\pc\.conda\envs\Rcaide_vsp\python.exe'
$entry = 'experiments\x57_arch\run.py'
Push-Location -LiteralPath (Join-Path $PSScriptRoot '..\..')
try {
    $head = git rev-parse HEAD
    if ($LASTEXITCODE -or $head -ne $ExpectedSha) { throw 'Wrong P0.12 commit' }
    $status = git status --porcelain --untracked-files=no
    if ($LASTEXITCODE -or $status) { throw 'Expected clean worktree' }
    $id = 'x57-arch-b-breadth-' + $head.Substring(0,10)
    $root = Join-Path 'D:\RA-LSBO\runs' $id
    $ref = "refs/heads/results/${id}-n72"
    $remote = git ls-remote origin $ref
    if ($LASTEXITCODE) { throw 'Unable to check result branch' }
    if ($remote) {
        Write-Output "Existing result, no new dispatch. $remote"
        return
    }
    git fetch origin results/x57-arch-b-qualify-3c5895e559-n12 results/x57-arch-b-allocation-8a59299f38-n12 results/x57-arch-b-cost-80a2b64073-n12 results/x57-arch-b-current-4a867df438-n12 results/x57-arch-b-hardware-b971ee4912-n12 results/x57-arch-b-survey-b3c331425f-n36 results/x57-arch-b-atlas-098cee2ca1-n648
    if ($LASTEXITCODE) { throw 'Missing historical results' }
    & $py -B -m unittest experiments.x57_arch.test_arch experiments.x57_arch.test_allocation experiments.x57_arch.test_cost experiments.x57_arch.test_nacelle experiments.x57_arch.test_drive_audit experiments.x57_arch.test_current experiments.x57_arch.test_hardware experiments.x57_arch.test_survey experiments.x57_arch.test_validation experiments.x57_arch.test_atlas experiments.x57_arch.test_exposure
    if ($LASTEXITCODE) { throw 'Offline tests failed' }
    & $py -B -u $entry --case B --stage breadth --workers 12 --prepare-only
    if ($LASTEXITCODE) { throw 'Preparation failed' }
    $plan = Get-Content -LiteralPath "$root\plan.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($plan.code -ne $head -or $plan.stage -ne 'breadth' -or $plan.expected_calls -ne 72 -or
        $plan.rosters.'0'.points.Count -ne 72 -or $plan.direction -ne 'diagnostic' -or
        $plan.exposure.auxiliary_exposed_fraction -ne 0.8 -or $plan.exposure.main_exposed_fraction -ne 0.8 -or
        $plan.exposure.wingtip_fraction -ne 1 -or $plan.exposure.leading_edge_fraction -ne 0.8 -or
        $plan.exposure.historical_rows -ne 216 -or $plan.exposure.variant -ne 'ref' -or
        $plan.slots.Count -ne 72 -or $plan.workers -ne 12) { throw 'Invalid P0.12 plan' }
    if ($PrepareOnly) { return }
    & $py -B -u $entry --case B --stage breadth --workers 12
    if ($LASTEXITCODE) { throw 'Inspect log and worker receipts before resuming' }
    $folder = Join-Path $root ($id + '-n72')
    $receipt = Get-Content -LiteralPath "$folder\commit.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    $remote = git ls-remote origin $ref
    if ($LASTEXITCODE -or -not $remote -or ($remote -split '\s+')[0] -ne $receipt.sha) { throw 'Remote SHA mismatch' }
    $remote
    Get-Content -LiteralPath "$folder\report.json" -Raw -Encoding UTF8
} finally {
    Pop-Location
}
