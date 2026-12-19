# Limited to the 12 new Case B diagnostic flights. No BO or qualification dispatch.
param(
    [Parameter(Mandatory=$true)][ValidatePattern('^[0-9a-f]{40}$')][string]$ExpectedSha,
    [switch]$PrepareOnly
)
$ErrorActionPreference = 'Stop'
$py = 'C:\Users\pc\.conda\envs\Rcaide_vsp\python.exe'
$entry = 'experiments\x57_arch\run.py'
Push-Location -LiteralPath (Join-Path $PSScriptRoot '..\..')
try {
    foreach ($var in 'OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS') {
        Set-Item -Path "Env:$var" -Value '1'
    }
    $head = git rev-parse HEAD
    if ($LASTEXITCODE -or $head -ne $ExpectedSha) { throw 'Wrong panel commit' }
    $status = git status --porcelain --untracked-files=no
    if ($LASTEXITCODE -or $status) { throw 'Expected clean worktree' }
    $id = 'x57-arch-b-r5panel-' + $head.Substring(0,10)
    $root = Join-Path 'D:\RA-LSBO\runs' $id
    $ref = "refs/heads/results/${id}-n12"
    $remote = git ls-remote origin $ref
    if ($LASTEXITCODE) { throw 'Unable to check result branch' }
    if ($remote) {
        Write-Output "Already published. No new dispatch. $remote"
        return
    }
    foreach ($src in 'x57-arch-b-r3panel-801eb27792-n12','x57-arch-b-ablation-de23d036b6-n8') {
        $source = $src -replace '-n\d+$',''
        if (-not (Test-Path -LiteralPath "D:\RA-LSBO\runs\$source\$src\calls.jsonl.gz")) {
            git fetch --no-tags origin "refs/heads/results/$src"
            if ($LASTEXITCODE) { throw "Missing archive $src" }
        }
    }
    & $py -B -m unittest experiments.x57_arch.test_r5 experiments.x57_arch.test_r4 experiments.x57_arch.test_failures
    if ($LASTEXITCODE) { throw 'R5 regression failed' }
    & $py -B -u $entry --case B --stage r5panel --workers 12 --prepare-only
    if ($LASTEXITCODE) { throw 'Panel preparation failed' }
    $plan = Get-Content -LiteralPath "$root\plan.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($plan.code -ne $head -or $plan.stage -ne 'r5panel' -or $plan.case -ne 'B' -or
        $plan.revision -ne 'case_b_r3' -or $plan.direction -ne 'diagnostic' -or
        $plan.expected_calls -ne 12 -or $plan.workers -ne 12 -or $plan.slots.Count -ne 12 -or
        $plan.rosters.'0'.points.Count -ne 12 -or $plan.arms.Count -ne 0 -or
        $plan.protocol -ne 'case_b_r5' -or $plan.panel.dispatch_cap_Wh -ne 45000 -or
        $plan.panel.start_commit -ne 'b2d14e18ad9a06513b1355d6f407cd9a0e3bbc33' -or
        $plan.panel.panel_commit -ne 'e54c7661dc316b83b8fafff485ba6cb13656b3a1' -or
        $plan.panel.installed_drag.reduction -ne 0.04 -or $plan.panel.installed_drag.calibrated -ne $false -or
        $plan.study.installed_drag.reduction -ne 0.04 -or $plan.panel.installed_drag.phases.Count -ne 5 -or
        $plan.dispatch_cap_Wh -ne 45000 -or $plan.low_speed.alpha_deg -ne 8 -or
        $plan.panel.diagnostic_only -ne $true) { throw 'Unexpected R5 panel plan' }
    if (@($plan.rosters.'0'.points | Where-Object { $_.discrete.prop_layout -ne 'tip_plus_lift' }).Count) {
        throw 'Unexpected non-dual point'
    }
    if ($PrepareOnly) { return }
    $old = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
        $_.CommandLine -match 'x57_arch[\\/]run\.py' -and
            $_.CommandLine -match '(--case\s+B\b|--worker.*x57-arch-b-|--service)'
    }
    if ($old) { throw 'Wait for previous Case B processes to exit' }
    & $py -B -u $entry --case B --stage r5panel --workers 12
    if ($LASTEXITCODE) { throw 'Inspect the panel log and receipts' }
    $folder = Join-Path $root ($id + '-n12')
    $receipt = Get-Content -LiteralPath "$folder\commit.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    $remote = git ls-remote origin $ref
    if ($LASTEXITCODE -or -not $remote -or ($remote -split '\s+')[0] -ne $receipt.sha) { throw 'Remote SHA mismatch' }
    $report = Get-Content -LiteralPath "$folder\report.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($report.code -ne $head -or $report.new_calls -ne 12 -or $report.replayed_calls -ne 0 -or
        $report.authorize_ablation -ne $false -or $report.autonomous_calls -ne 0 -or
        $report.protocol -ne 'case_b_r5' -or $report.peak -gt 12 -or $report.diagnostic_only -ne $true -or $report.stage -ne 'r5panel') {
        throw 'Review panel accounting'
    }
    $remote
    Get-Content -LiteralPath "$folder\report.json" -Raw -Encoding UTF8
} finally {
    Pop-Location
}
