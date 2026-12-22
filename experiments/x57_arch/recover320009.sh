#!/usr/bin/env bash
# Run on the R9 Linux server. All paths may be overridden for a relocated installation.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
root=$PWD
work=${R9_WORK:-/mnt/sda/work}
physical_python=${R9_PYTHON:-"$work/ra-lsbo-r9-server/envs/physical/bin/python"}
optimizer=${R9_EXTERNAL:-"$work/ra-lsbo-external20-9b79a77e51/external/bin/python"}
assets=${X57_R9_PHYSICAL:-"$work/ra-lsbo-r9-server/assets-8adc68bb/physical-base"}
runs=${KPLS40_RUNS:-"$work/ra-lsbo-archsbo-kpls40/runs"}
repository=${KPLS40_ARCHIVE_REPO:-"$root"}
five=f6f582362ca0001181a720e7e46dc86a7a7c3f71
mode=${1:---check}
case "$mode" in
  --run|--check|--merge) ;;
  *) echo "Expected --check, --run or --merge" >&2; exit 2 ;;
esac
if (( $# )); then shift; fi
if (( $# )) && [[ ! ( $# == 2 && $1 == --until && $2 =~ ^(16|32|48|64)$ ) ]]; then
  echo "Only --until 16|32|48|64 may follow the mode" >&2; exit 2
fi
for py in "$physical_python" "$optimizer"; do
  [[ -x "$py" ]] || { echo "Missing Python $py" >&2; exit 1; }
done
[[ -d "$assets" ]] || { echo "Missing physical base $assets" >&2; exit 1; }
if ! git -C "$repository" cat-file -e "$five:results/r9-external20-five-n64-9b79a77e51/SHA256SUMS.txt" 2>/dev/null; then
  echo "Set KPLS40_ARCHIVE_REPO to the old checkout with the five-method commit (offline)." >&2
  exit 1
fi
export PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
exec "$physical_python" -B -u "$root/experiments/x57_arch/recover320009.py" "$mode" "$@" \
  --repository "$repository" --external-python "$optimizer" --physical "$assets" --runs "$runs"
