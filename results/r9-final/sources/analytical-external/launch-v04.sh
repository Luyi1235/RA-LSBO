#!/usr/bin/env bash
set -Eeuo pipefail
root=/mnt/sda/work/ra-lsbo-analytical-v04
cd "$root"
exec >>"$root/logs/launcher.log" 2>&1
exec 9>"$root/launch.lock"
flock -n 9
trap 'rc=$?; printf "FAILED %s at %s\n" "$rc" "$(date -Is)"; exit "$rc"' ERR
sha=1617d34f1171bd636ba2cb807d95a801a7f482e9
cd "$root/checkout"
test "$(git rev-parse HEAD)" = "$sha"
git -c core.filemode=false diff --exit-code HEAD -- experiments/analytical_v04_external results/r9-final/analytical-v04
export LC_ALL=C
export R9_EXTERNAL="$root/env-main-py312/bin/python"
export CBO_HOME=/mnt/sda/work/ra-lsbo-cbo20
export BECBO_PYTHON="$root/env-becbo/bin/python"
export V04_RUNS="$root/external20"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
entry=experiments/analytical_v04_external/start.sh
arms=(archsbo_kpls_gate_random100 becbo cbob logcei_screened_online scbo_screened_online mixed_variable_ga random_search)
V04_CPUS=$(python3 - "$root/affinity.json" <<'PY'
import json,sys
p=json.load(open(sys.argv[1]));c=p['cpus']
assert len(c)==len(set(c))==len({(r['socket'],r['core']) for r in p['cores']})==40
print(','.join(map(str,c)))
PY
)
printf 'PLAN %s SHA=%s CPUs=%s\n' "$(date -Is)" "$sha" "$V04_CPUS"
taskset -c "$V04_CPUS" bash "$entry" --plan --arms "${arms[@]}" | tee "$root/logs/plan.log"
printf 'PREFLIGHT_STARTED %s\n' "$(date -Is)"
taskset -c "$V04_CPUS" bash "$entry" --check --cpus "$V04_CPUS" --arms "${arms[@]}" >"$root/logs/preflight.log" 2>&1
"$R9_EXTERNAL" -B experiments/analytical_v04_external/check_table.py
python3 - "$V04_RUNS/preflight.csv" "$root/logs/preflight.log" "$root/logs/preflight-summary.json" <<'PY'
import csv,json,sys
from collections import Counter
from pathlib import Path
summary=json.loads(Path(sys.argv[2]).read_text().splitlines()[-1])
assert summary=={'tasks':140,'isolated':[],'mode':'check'},summary
rows=list(csv.DictReader(open(sys.argv[1])))
counts=Counter(r['arm'] for r in rows)
assert len(rows)==len({(r['seed'],r['arm']) for r in rows})==140 and sorted(counts.values())==[20]*7
res={a:dict(Counter(r['result'] for r in rows if r['arm']==a)) for a in counts}
Path(sys.argv[3]).write_text(json.dumps(res,indent=2)+'\n')
print('PREFLIGHT_VERIFIED',json.dumps(res),flush=True)
PY
python3 - "$root/affinity.json" <<'PY'
import json,os,sys
from pathlib import Path
p=json.load(open(sys.argv[1])); busy={i for r in p['cores'] for i in r['siblings']}
base=os.sched_getaffinity(0)
conflicts=[]
for proc in Path('/proc').glob('[0-9]*'):
    try:
        args=(proc/'cmdline').read_bytes().split(b'\0')
        if not args[0] or any(b'ra-lsbo-analytical-v04' in x for x in args): continue
        m=os.sched_getaffinity(int(proc.name))
        if 0<len(m)<len(base) and busy & m:
            conflicts.append((proc.name,sorted(busy&m)))
    except OSError: pass
if conflicts: raise SystemExit(f'An unrelated restricted process has claimed a selected or sibling CPU: {conflicts}')
print('BINDINGS_RECHECKED',len(p['cpus']),flush=True)
PY
printf 'FORMAL_STARTED %s\n' "$(date -Is)" | tee "$root/logs/formal-started.txt"
set +e
taskset -c "$V04_CPUS" bash "$entry" --run --cpus "$V04_CPUS" --until 64 --arms "${arms[@]}" >"$root/logs/formal.log" 2>&1
run_status=$?
set -e
# Preserve per-trajectory errors; the upstream summarizer reports only whole cohorts.
taskset -c "${V04_CPUS%%,*}" bash "$entry" --summarize >"$root/logs/summary.log" 2>&1
printf 'FORMAL_EXIT %s %s\n' "$run_status" "$(date -Is)"
exit "$run_status"
