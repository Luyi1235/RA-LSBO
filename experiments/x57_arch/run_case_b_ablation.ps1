# R3 defaults to qualification only. A separate explicit run uses one continuous 64-point horizon.
param(
    [Parameter(Mandatory=$true)][ValidatePattern('^[0-9a-f]{40}$')][string]$ExpectedSha,
    [switch]$PrepareOnly,
    [switch]$QualifyOnly,
    [switch]$RunAblation
)
$ErrorActionPreference = 'Stop'
$py = 'C:\Users\pc\.conda\envs\Rcaide_vsp\python.exe'
$entry = 'experiments\x57_arch\run.py'
$prefix = $ExpectedSha.Substring(0,10)
$qual = "x57-arch-b-qualify-$prefix"
$study = "x57-arch-b-ablation-$prefix"
$runs = 'D:\RA-LSBO\runs'
$nodes = @(16,32,48,64)
$expected = @{16=240; 32=624; 48=1008; 64=1392}

function Read-StudyJson([string]$path) {
    Get-Content -LiteralPath $path -Raw -Encoding UTF8 | ConvertFrom-Json
}

function Confirm-Archive([string]$id, [int]$node) {
    $name = "${id}-n${node}"
    $folder = Join-Path "$runs\$id" $name
    $ref = "refs/heads/results/$name"
    $remote = git ls-remote origin $ref
    if ($LASTEXITCODE) { throw "Cannot check $ref" }
    if (-not $remote) { return $false }
    $receipt = Read-StudyJson "$folder\commit.json"
    if (($remote -split '\s+')[0] -ne $receipt.sha) { throw "Archive mismatch $name" }
    $report = Read-StudyJson "$folder\report.json"
    if ($report.code -ne $ExpectedSha -or $report.case -ne 'B' -or $report.peak -gt 12) {
        throw "Wrong run in $name"
    }
    if ($report.revision -ne 'case_b_r3' -or $report.replayed_calls -ne 0 -or
        $report.low_speed.dual -ne 'current' -or ($report.new_calls + $report.replayed_calls) -ne $report.evaluations) {
        throw "Wrong feedback policy or replay count in $name"
    }
    if ($id -eq $qual) {
        if ($report.stage -ne 'qualify' -or $report.qualified -ne $true -or
            $report.evaluations -ne 12 -or $report.reused_calls -ne 0 -or
            $report.complete_by_layout.paired_current -ne $true) { throw 'Physical gate failed' }
    } elseif ($report.stage -ne 'ablation' -or $report.checkpoint -ne $node -or
              $report.evaluations -ne $expected[$node] -or
              @($report.summary | Where-Object { $_.arm -ceq 'RA-LSBO' -and $_.n -eq $node }).Count -ne 6) {
        throw "Check ablation accounting $name"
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
    if ($old) { throw 'Wait for the previous Case B processes to exit before starting R3' }
    $complete = $true
    foreach ($node in $nodes) {
        if (!(Confirm-Archive $study $node)) { $complete = $false }
    }
    if ($complete) { Write-Host 'All four checkpoints already published'; return }
    $qualified = Confirm-Archive $qual 12
    git fetch origin results/x57-arch-b-qualify-3c5895e559-n12 results/x57-arch-b-breadth-6ffb782956-n72
    if ($LASTEXITCODE) { throw 'Missing P0 or P0.12 archive' }
    & $py -B -m unittest experiments.x57_arch.test_arch experiments.x57_arch.test_case_b experiments.x57_arch.test_current_feedback experiments.x57_arch.test_case_b_r2 experiments.x57_arch.test_case_b_r3
    if ($LASTEXITCODE) { throw 'Case B tests failed' }
    foreach ($stage in 'qualify','ablation') {
        & $py -B -u $entry --case B --stage $stage --workers 12 --until 64 --prepare-only
        if ($LASTEXITCODE) { throw "Preparation failed for $stage" }
    }
    $gate = Read-StudyJson "$runs\$qual\plan.json"
    $plan = Read-StudyJson "$runs\$study\plan.json"
    if ($gate.code -ne $head -or $gate.expected_calls -ne 12 -or $plan.code -ne $head -or
        $gate.revision -ne 'case_b_r3' -or $plan.revision -ne 'case_b_r3' -or
        $plan.dispatch_cap_Wh -ne 45000 -or $gate.dispatch_cap_Wh -ne 45000 -or
        $plan.search.strategy -ne 'alternating_feasible_neighbourhood_v1' -or
        $plan.case_b_installation.total_from -ne 'lift_total_N' -or
        $plan.stage -ne 'ablation' -or $plan.case -ne 'B' -or $plan.workers -ne 12 -or
        $plan.low_speed.dual -ne 'current' -or $gate.low_speed.dual -ne 'current' -or
        $plan.total_budget -ne 64 -or $plan.initial -ne 8 -or $plan.expected_calls -ne 1392 -or
        ($plan.seeds -join ',') -ne '104729,130363,155921,196613,230003,262147' -or
        ($plan.checkpoints -join ',') -ne '16,32,48,64' -or
        ($plan.arms -join ',') -cne 'RA-LSBO,no_partial_energy,local_risk,no_risk_head') {
        throw 'Unexpected protocol'
    }
    if ($PrepareOnly) { return }
    if (!$qualified) {
        & $py -B -u $entry --case B --stage qualify --workers 12
        if ($LASTEXITCODE -or !(Confirm-Archive $qual 12)) { throw 'Inspect qualification results' }
    }
    if ($QualifyOnly -or !$RunAblation) { Write-Host "VERIFIED_CASE_B_R3_QUALIFICATION_ONLY"; return }
    # The coordinator publishes cumulative archives within this single invocation.
    & $py -B -u $entry --case B --stage ablation --workers 12 --until 64
    if ($LASTEXITCODE) { throw 'Inspect progress, optimizer logs and receipts before resuming' }
    foreach ($node in $nodes) {
        if (!(Confirm-Archive $study $node)) { throw "Missing archive n$node" }
    }
    Write-Host 'VERIFIED_CASE_B_ABLATION 16 32 48 64'
} finally {
    Pop-Location
}
