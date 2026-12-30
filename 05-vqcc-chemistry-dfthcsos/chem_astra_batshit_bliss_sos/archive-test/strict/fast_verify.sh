#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Modified for a configurable official data root.
# Keep the many small FCIDUMP reads on a private RAM filesystem. The mount
# disappears when this process exits. No global mounts or verifier edits.
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1:-}" != --inside ]]; then
    mkdir -p .verification-ram
    exec unshare --user --map-root-user --mount --fork bash "$0" --inside "$@"
fi
shift
dest="$PWD/.verification-ram"
mount -n -t tmpfs -o size=256m,mode=755 tmpfs "$dest"
export PYTHONPATH="$dest/verifiers:$dest/kickmix"
python_exe="${VQ_PYTHON:-$HOME/opus55_venv/bin/python}"
"$python_exe" -u - <<'PY'
from pathlib import Path
import hashlib,json
import os
s=Path(os.environ['PROJECT'])/'data/official'
dest=Path('.verification-ram')
v=s/'verifiers/dfthcsos'
paths=sorted(v.glob('*.py'))+sorted((v/'scoreinfra').glob('*.py'))+[v/'FeMoCo76o113e.fixed_shifts.npz',v/'FeMoCo76o113e.fcidump',s/'kickmix/kickmix.so']
report={}
for p in paths:
    out=dest/p.relative_to(s)
    out.parent.mkdir(parents=True,exist_ok=True)
    data=p.read_bytes()
    out.write_bytes(data)
    expected=hashlib.sha256(data).hexdigest()
    assert out.read_bytes()==data
    print(str(p),expected,flush=True)
    report[str(p.relative_to(s))]=expected
Path('official-inputs.json').write_text(json.dumps(report,indent=2)+'\n')
PY
exec "$python_exe" -u "$@"
