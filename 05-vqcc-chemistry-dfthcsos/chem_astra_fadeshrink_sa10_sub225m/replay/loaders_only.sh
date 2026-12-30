#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Run from the replay directory. Recompile all 15 files with no original KMB as input.
set -euo pipefail
cd "$(dirname "$0")"
export PROJECT="$(cd ../../.. && pwd)"
if test -x "$HOME/opus55_venv/bin/python"; then export VQ_PYTHON="$HOME/opus55_venv/bin/python"; fi
source env.sh
ulimit -v 2936012
cores=$("$VQ_PYTHON" -c 'import os; print(",".join(map(str,(sorted(os.sched_getaffinity(0))[20:22] or sorted(os.sched_getaffinity(0))[:2]))))')
taskset -pc "$cores" "$BASHPID"
"$VQ_PYTHON" -B -u rom.py best
"$VQ_PYTHON" -B -u - <<'PY'
from archive import *
from repack import check
import ast
spec=json.loads(Path('expected.json').read_text())
assert spec['training']==json.loads(Path('trained.json').read_text())
names=['submission.npz']+[f'angle_k_{i}.kmb' for i in range(15)]
assert all(sha(Path('best')/n)==spec['members'][n] for n in names)
bundle('best.zip',[('dfthcsos/'+n,Path('best')/n) for n in names])
control=Path('../best.zip')
if control.is_file() and sha(control)==sha('best.zip'):
    spec['best_zip']=sha(control)
else:
    bundle('before.zip',[('dfthcsos/'+n,Path('../best')/n) for n in names])
    spec['best_zip']=sha('before.zip')
Path('expected.json').write_text(json.dumps(spec,indent=2)+'\n')
check()
for path in Path('.').glob('*.py'):
    ast.parse(path.read_text())
print('recompiled files and package checked')
PY
