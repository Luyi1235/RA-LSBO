#!/usr/bin/env bash
# Linux server, one launch for both cases. No downloads or automatic uploads.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
work=${R9_WORK:-/mnt/sda/work}
arch="$work/ra-lsbo-archsbo-kpls40"
py=${R9_PYTHON:-"$work/ra-lsbo-r9-server/envs/physical/bin/python"}
assets=${X57_R9_PHYSICAL:-"$work/ra-lsbo-r9-server/assets-8adc68bb/physical-base"}
runs=${ABLATION14_RUNS:-"$work/ra-lsbo-ablation14/runs"}
repo=${ABLATION14_ARCHIVE_REPO:-"${KPLS40_ARCHIVE_REPO:-$arch/checkout}"}
six=${ABLATION14_SIX_REPO:-"$repo"}
map=${ABLATION14_AFFINITY:-"$work/R9-ablation14-server-affinity84.csv"}
reserved=${ARCHSBO_AFFINITY:-"${KPLS40_RUNS:-$arch/runs}/x57-r9-archsbo-kpls40-c02e4d3345/affinity.json"}
mode=${1:---plan}
if (( $# )); then shift; fi
case "$mode" in
  --plan|--check|--run|--summarize|--merge) ;;
  *) echo "Expected --plan, --check, --run, --summarize or --merge" >&2; exit 2 ;;
esac
if (( $# )) && [[ ! ( $# == 2 && $1 == --until && $2 =~ ^(16|32|48|64)$ ) ]]; then
  echo "Only --until 16|32|48|64 may follow the mode" >&2; exit 2
fi
if [[ "$mode" == --check || "$mode" == --run ]]; then
  for f in "$map" "$reserved"; do
    [[ -r "$f" ]] || { echo "Missing CPU map: $f" >&2; exit 1; }
  done
fi
export PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
exec "$py" -B -u experiments/x57_arch/ablation14.py "$mode" "$@" \
  --physical "$assets" --runs "$runs" --affinity "$map" --reserved "$reserved" \
  --repository "$repo" --six-repository "$six"
