#!/usr/bin/env bash
# One coordinator for Case A + B. Only --run can launch a solver.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
work=${R9_WORK:-/mnt/sda/work}
py=${R9_PYTHON:-"$work/ra-lsbo-r9-server/envs/physical/bin/python"}
assets=${X57_R9_PHYSICAL:-"$work/ra-lsbo-r9-server/assets-8adc68bb/physical-base"}
runs=${A3_RUNS:-"$work/ra-lsbo-a3-process20/runs"}
repo=${A3_ARCHIVE_REPO:-"${ABLATION14_ARCHIVE_REPO:-$work/ra-lsbo-archsbo-kpls40/checkout}"}
mode=${1:---plan}
if (( $# )); then shift; fi
case "$mode" in
  --plan|--check|--run|--summarize) ;;
  *) echo "Use --plan, --check, --run or --summarize" >&2; exit 2 ;;
esac
if (( $# )) && [[ ! ( $# == 2 && $1 == --until && $2 =~ ^(16|32|48|64)$ ) ]]; then
  echo "Only --until 16|32|48|64 may follow the mode" >&2; exit 2
fi
export PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
exec "$py" -B -u experiments/x57_arch/a3_process20.py "$mode" "$@" \
  --physical "$assets" --runs "$runs" --repository "$repo"
