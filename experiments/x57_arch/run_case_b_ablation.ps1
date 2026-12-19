# R9 / R10 paired ablations on the frozen R5 scenario. Default: 48 budgeted shared evaluations, no BO flights.
param(
    [Parameter(Mandatory=$true)][ValidatePattern('^[0-9a-f]{40}$')][string]$ExpectedSha,
    [ValidateSet('r9','r10')][string]$Variant = 'r10',
    [switch]$PrepareOnly,
    [switch]$SharedOnly,
    [switch]$RunAblation
)
$ErrorActionPreference = 'Stop'
if ($RunAblation -and ($SharedOnly -or $PrepareOnly)) { throw 'Conflicting modes' }
$py = 'C:\Users\pc\.conda\envs\Rcaide_vsp\python.exe'
$entry = 'experiments\x57_arch\run.py'
$Variant = $Variant.ToLowerInvariant()
$mode = '--' + $Variant
$study = 'x57-arch-b-ablation-' + $ExpectedSha.Substring(0,10) + '-' + $Variant
$runs = 'D:\RA-LSBO\runs'
$nodes = @(16,32,48,64)
$expected = @{8=48; 16=240; 32=624; 48=1008; 64=1392}
$panel = 'x57-arch-b-r3panel-801eb27792-n12'
$resultSha = 'e54c7661dc316b83b8fafff485ba6cb13656b3a1'

function Read-StudyJson([string]$path) {
    Get-Content -LiteralPath $path -Raw -Encoding UTF8 | ConvertFrom-Json
}

function Test-MarginModel($data) {
    if ($Variant -eq 'r9') { return ($null -eq $data.r10) }
    return ($data.r10.version -eq 'r10' -and $data.r10.engineering -eq 'loo_excess_variance' -and
            $data.study.engineering_uncertainty -eq $data.r10.engineering)
}

function Confirm-Archive([int]$node) {
    $name = "${study}-n${node}"
    $folder = Join-Path "$runs\$study" $name
    $ref = "refs/heads/results/$name"
    $remote = git ls-remote origin $ref
    if ($LASTEXITCODE) { throw "Cannot check $ref" }
    if (-not $remote) { return $false }
    $receipt = Read-StudyJson "$folder\commit.json"
    if (($remote -split '\s+')[0] -ne $receipt.sha) { throw "Archive mismatch $name" }
    $report = Read-StudyJson "$folder\report.json"
    if ($report.code -ne $ExpectedSha -or $report.case -ne 'B' -or $report.peak -gt 12 -or
        !(Test-MarginModel $report) -or
        $report.r9.version -ne 'r9' -or $report.r9.acquisition -ne 'logistic_standardized_improvement' -or
        $report.boundary.version -ne 'r8' -or $report.boundary.acquisition -ne 'grouped_bernoulli_variance' -or
        $report.stage -ne 'ablation' -or $report.checkpoint -ne $node -or
        $report.protocol -ne 'case_b_r5' -or $report.revision -ne 'case_b_r3' -or $report.replayed_calls -ne 0 -or
        $report.low_speed.dual -ne 'current' -or $report.new_calls -ne $expected[$node] -or
        $report.evaluations -ne $expected[$node]) { throw "Wrong archive $name" }
    if ($node -eq 8) {
        if ($report.initial_only -ne $true -or $report.autonomous_evaluations -ne 0 -or
            $report.preview_count -ne 24 -or $report.panel_audit.panel_commit -ne $resultSha) {
            throw 'Wrong shared start'
        }
        if ($report.instrumentation_ready -ne $true) {
            Write-Warning 'Review missing physical observations. No autonomous calls.'
            if ($RunAblation) { throw 'Incomplete instrumentation' }
        }
    } elseif (@($report.summary | Where-Object { $_.arm -ceq 'RA-LSBO' -and $_.n -eq $node }).Count -ne 6) {
        throw "Missing paired report $name"
    }
    Write-Host "Verified $name $($receipt.sha)"
    return $true
}

Push-Location -LiteralPath (Join-Path $PSScriptRoot '..\..')
try {
    foreach ($var in 'OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS') {
        Set-Item -Path "Env:$var" -Value '1'
    }
    $head = git rev-parse HEAD
    if ($LASTEXITCODE -or $head -ne $ExpectedSha) { throw 'Wrong Case B commit' }
    $status = git status --porcelain --untracked-files=no
    if ($LASTEXITCODE -or $status) { throw 'Expected clean tracked files' }
    $old = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
        $_.CommandLine -match 'x57_arch[\\/]run\.py' -and
            $_.CommandLine -match '(--case\s+B\b|--worker.*x57-arch-b-|--service)'
    }
    if ($old) { throw 'Wait for previous Case B processes to exit' }
    $started = Confirm-Archive 8
    if ($started -and !$RunAblation -and !$PrepareOnly) { Write-Host 'Shared starts already published'; return }
    if ($RunAblation -and !$started) { throw 'Review shared starts first' }
    if ($RunAblation) {
        $complete = $true
        foreach ($node in $nodes) {
            if (!(Confirm-Archive $node)) { $complete = $false }
        }
        if ($complete) { Write-Host 'All four checkpoints already published'; return }
    }
    git fetch --no-tags origin "results/$panel" results/x57-arch-b-ablation-de23d036b6-n8 results/x57-arch-b-qualify-3c5895e559-n12 results/x57-arch-b-breadth-6ffb782956-n72
    if ($LASTEXITCODE) { throw 'Missing test or audit data' }
    & $py -B -m unittest experiments.x57_arch.test_arch experiments.x57_arch.test_case_b experiments.x57_arch.test_current_feedback experiments.x57_arch.test_case_b_r2 experiments.x57_arch.test_case_b_r3 experiments.x57_arch.test_r3_start experiments.x57_arch.test_r4 experiments.x57_arch.test_r5 experiments.x57_arch.test_failures experiments.x57_arch.test_speed_review experiments.x57_arch.test_r6 experiments.x57_arch.test_r7 experiments.x57_arch.test_r8 experiments.x57_arch.test_r9 experiments.x57_arch.test_r10
    if ($LASTEXITCODE) { throw 'Case B tests failed' }
    & $py -B -u $entry --case B --stage ablation $mode --workers 12 --until 64 --prepare-only
    if ($LASTEXITCODE) { throw 'Ablation preparation failed' }
    $plan = Read-StudyJson "$runs\$study\plan.json"
    if ($plan.code -ne $head -or $plan.revision -ne 'case_b_r3' -or
        $plan.roster_design -ne 'balanced_screened_lhs' -or $plan.protocol -ne 'case_b_r5' -or
        $plan.performance_prior -ne 'constant_rms_matern52' -or $plan.units -ne 'transport_utility' -or
        $plan.study.installed_drag.reduction -ne 0.04 -or $plan.study.energy_model -ne 'verified_prefix_gp' -or
        $plan.study.dual_credit_cap -ne 0.02 -or
        $plan.study.failure_policy -ne 'case_b_point_rejection_v1' -or
        $plan.shared_start.commit -ne $resultSha -or $plan.shared_start.shared_only -ne 48 -or
        $plan.dispatch_cap_Wh -ne 45000 -or $plan.low_speed.alpha_deg -ne 8 -or
        $plan.search.strategy -ne 'alternating_axial_escape_v2' -or
        $plan.case_b_installation.total_from -ne 'lift_total_N' -or
        !(Test-MarginModel $plan) -or
        $plan.r9.version -ne 'r9' -or $plan.r9.acquisition -ne 'logistic_standardized_improvement' -or
        $plan.boundary.version -ne 'r8' -or $plan.boundary.acquisition -ne 'grouped_bernoulli_variance' -or
        $plan.stage -ne 'ablation' -or $plan.case -ne 'B' -or $plan.workers -ne 12 -or
        $plan.low_speed.dual -ne 'current' -or $plan.total_budget -ne 64 -or
        $plan.initial -ne 8 -or $plan.expected_calls -ne 1392 -or
        ($plan.seeds -join ',') -ne '104729,130363,155921,196613,230003,262147' -or
        ($plan.checkpoints -join ',') -ne '16,32,48,64' -or
        ($plan.arms -join ',') -cne 'RA-LSBO,no_partial_energy,local_risk,no_risk_head') {
        throw 'Unexpected protocol'
    }
    if ($PrepareOnly) { return }
    if (!$RunAblation) {
        & $py -B -u $entry --case B --stage ablation $mode --workers 12 --shared-only
        if ($LASTEXITCODE -or !(Confirm-Archive 8)) { throw 'Inspect the shared archive' }
        Write-Host 'VERIFIED_SHARED_ONLY 48 calls and 24 proposal previews. No BO flights.'
        return
    }
    & $py -B -u $entry --case B --stage ablation $mode --workers 12 --until 64
    if ($LASTEXITCODE) { throw 'Check isolated.json, progress and worker receipts. Healthy trajectories may have finished.' }
    foreach ($node in $nodes) {
        if (!(Confirm-Archive $node)) { throw "Missing archive n$node" }
    }
    Write-Host 'VERIFIED_CASE_B_ABLATION 16 32 48 64'
} finally {
    Pop-Location
}
