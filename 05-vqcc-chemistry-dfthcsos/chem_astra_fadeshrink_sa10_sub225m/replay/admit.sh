#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run in a private mount namespace so the checked verifier and FCIDUMP
# can be read from RAM. Use separate processes for all official calls.
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1:-}" != --inside ]]; then
    export VQ_PYTHON="${VQ_PYTHON:-$HOME/opus55_venv/bin/python}"
    if ! test -x "$VQ_PYTHON"; then export VQ_PYTHON="$(cd ../.. && pwd)/.venv/bin/python"; fi
    mkdir -p .verification-ram
    exec unshare --user --map-root-user --mount --fork bash "$0" --inside "$@"
fi
shift
source env.sh
# Restrict process affinity as this verify.py has no --threads argument.
cores=$("$VQ_PYTHON" -c 'import os; print(",".join(map(str,(sorted(os.sched_getaffinity(0))[14:16] or sorted(os.sched_getaffinity(0))[:2]))))')
taskset -pc "$cores" "$BASHPID"
export KICKMIX_NUM_THREADS=2
dest="$PWD/.verification-ram"
mount -n -t tmpfs -o size=160m,mode=755 tmpfs "$dest"
export PYTHONPATH="$dest/verifiers:$dest/kickmix"
ulimit -v 2936012
"$VQ_PYTHON" -u - <<'PY'
from pathlib import Path
import os,json,hashlib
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
    assert out.read_bytes()==data
    report[str(p.relative_to(s))]=hashlib.sha256(data).hexdigest()
Path('official-inputs.json').write_text(json.dumps(report,indent=2)+'\n')
PY
dir="${1:-best}"
if [[ "${2:-}" != "verify" ]]; then
    "$VQ_PYTHON" -u rom.py "$dir"
    "$VQ_PYTHON" -u prove.py "$dir"
    g++ -O3 -std=c++20 -mavx512f avxproof.cc -o avxproof
    "$VQ_PYTHON" -u avxproof.py "$dir"
fi
if [[ "${2:-}" != "build" ]]; then
    for salt in default fade-76-a-13fb fade-76-b-719c; do
        echo "Official call $salt"
        "$VQ_PYTHON" -u validate.py "$dir" "$salt"
    done
    "$VQ_PYTHON" -u archive.py "$dir"
fi
