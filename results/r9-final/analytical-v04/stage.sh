set -euo pipefail
mkdir -p ref03/{core,frozen,logs}
cp core/*.py ref03/core/
cp reference/{model.py,baseline.py,engine.cpp,MODEL.md} ref03/frozen/
cp protocol.json trial.py build.py domain.py pilot.sha256 rapid.py study.py campaign.py ref03/
(cd ref03; sha256sum -c pilot.sha256; sha256sum frozen/*py frozen/engine.cpp frozen/MODEL.md >frozen.sha256; python build.py)
