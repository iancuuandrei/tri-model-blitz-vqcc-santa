#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run from this island. Keep the final directory separate from the search.
set -euo pipefail
source ./env.sh
source_dir=${1:-runs/six}
test -s "runs/${source_dir##*/}-circuits.json"
test -s "$source_dir/submission.npz"
if [[ ! -d submission_astra_femoco ]]; then
    mkdir submission_astra_femoco
fi
python - "$source_dir" <<'PY'
from pathlib import Path
import sys,shutil,json
p=Path(sys.argv[1])
dest=Path("submission_astra_femoco")
log=Path("runs",p.name+"-circuits.json")
stats=json.loads(log.read_text())
files={"submission.npz",*(f"angle_k_{i}.kmb" for i in range(len(stats)))}
assert files=={x.name for x in p.iterdir()}
assert not {x.name for x in dest.iterdir()}-files
for name in files:
    path=dest/name
    if path.exists() and path.read_bytes()!=(p/name).read_bytes():
        raise FileExistsError(f"Different file already exists at {path}")
for name in files:
    shutil.copyfile(p/name,dest/name)
shutil.copyfile(log,Path("runs/submission_astra_femoco-circuits.json"))
PY
python "$VERIFY" submission_astra_femoco | tee runs/verified.json
python audit.py
