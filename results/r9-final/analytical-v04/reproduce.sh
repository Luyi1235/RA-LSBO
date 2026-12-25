#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for m in pilot.sha256 frozen.sha256 v04.lock reference.lock;do sha256sum -c "$m";done
python build.py
bash stage.sh
if [[ "${1:-check}" == run ]];then
  python prior.py |tee prior.log
  python design_space.py |tee design_space.log
  python ref03/campaign.py setup
  python campaign.py setup
  sha256sum -c v04.lock
  sha256sum -c reference.lock
  python ref03/campaign.py run 2>&1 |tee ref03/run.log
  python campaign.py run 2>&1 |tee run.log
  python prediction.py 2>&1 |tee prediction.log
else
  python -c 'from prior import compile_variants;compile_variants()'
fi
python analyse.py |tee outcome.log
python verify.py |tee verify.log
python extra.py |tee extra.log
python figures.py
