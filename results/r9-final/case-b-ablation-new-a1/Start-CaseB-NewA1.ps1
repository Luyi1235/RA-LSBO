& {
    $ErrorActionPreference = 'Stop'
    $sha = 'f9e1f21e738996c2fc6c2ec4821646863bdd713d'
    $py = 'C:\Users\pc\.conda\envs\Rcaide_vsp\python.exe'
    $work = 'D:\RA-LSBO\case-b-new-a1-' + $sha.Substring(0,10)
    if (!(Test-Path -LiteralPath $py)) { throw "Missing Rcaide_vsp interpreter $py" }
    if (!(Test-Path -LiteralPath $work)) {
        git fetch --no-tags origin refs/heads/dev/r9-case-b-new-a1-w6
        if ($LASTEXITCODE) { throw 'Fetch failed' }
        $tip = git rev-parse FETCH_HEAD
        if ($LASTEXITCODE -or $tip -ne $sha) { throw 'Unexpected supplement version' }
        git -c core.autocrlf=false worktree add --detach $work $sha
        if ($LASTEXITCODE) { throw 'Cannot create the isolated worktree' }
    }
    $head = git -C $work rev-parse HEAD
    if ($LASTEXITCODE -or $head -ne $sha) { throw 'Wrong worktree version' }
    Push-Location -LiteralPath $work
    try {
        & $py -B -u experiments\x57_arch\case_b_new_a1.py --run --until 64
        if ($LASTEXITCODE) { throw 'Inspect new A1 logs and receipts before resuming' }
    } finally {
        Pop-Location
    }
}
