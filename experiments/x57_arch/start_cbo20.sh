#!/usr/bin/env bash
# Offline by default. Only --run can reach the physical dispatcher.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
work=${R9_WORK:-/mnt/sda/work}
home=${CBO_HOME:-"$work/ra-lsbo-cbo20"}
py=${R9_PYTHON:-"$work/ra-lsbo-r9-server/envs/physical/bin/python"}
export X57_R9_PHYSICAL=${X57_R9_PHYSICAL:-"$work/ra-lsbo-r9-server/assets-8adc68bb/physical-base"}
export CBO_RUNS=${CBO_RUNS:-"$home/runs"}
export CBO_ARCHIVE_REPO=${CBO_ARCHIVE_REPO:-"$work/ra-lsbo-archsbo-kpls40/checkout"}
export CBOB_PYTHON=${CBOB_PYTHON:-"$home/envs/cbob/bin/python"}
export BECBO_PYTHON=${BECBO_PYTHON:-"$home/envs/becbo/bin/python"}
export CBOB_SOURCE=${CBOB_SOURCE:-"$home/upstream/CBOB"}
export BECBO_SOURCE=${BECBO_SOURCE:-"$home/upstream/BE-CBO"}
export PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
unset PYTHONPATH
if (( !$# )); then set -- --plan; fi
case "$1" in
  --plan|--summarize) ;;
  --check|--run) : "${CBO_CPUS:?Set CBO_CPUS to a comma-separated list of reserved CPU IDs}" ;;
  *) echo "Expected --plan, --check, --run or --summarize" >&2; exit 2 ;;
esac
exec "$py" -B -u experiments/x57_arch/cbo20.py "$@"
