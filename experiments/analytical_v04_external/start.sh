#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
work=${R9_WORK:-/mnt/sda/work}
home=${CBO_HOME:-"$work/ra-lsbo-cbo20"}
export CBOB_PYTHON=${CBOB_PYTHON:-"$home/envs/cbob/bin/python"}
export BECBO_PYTHON=${BECBO_PYTHON:-"$home/envs/becbo/bin/python"}
export CBOB_SOURCE=${CBOB_SOURCE:-"$home/upstream/CBOB"}
export BECBO_SOURCE=${BECBO_SOURCE:-"$home/upstream/BE-CBO"}
export V04_RUNS=${V04_RUNS:-"$work/ra-lsbo-analytical-v04/external20"}
export PYTHONHASHSEED=0 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
unset PYTHONPATH
py=${R9_EXTERNAL:-"$work/ra-lsbo-external20-9b79a77e51/external/bin/python"}
exec "$py" -B -u run.py "$@"
