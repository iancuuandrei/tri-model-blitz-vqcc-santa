#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export VQ_PYTHON="${VQ_PYTHON:-$HOME/opus55_venv/bin/python}"
if ! test -x "$VQ_PYTHON"; then export VQ_PYTHON="$(cd ../.. && pwd)/.venv/bin/python"; fi
source env.sh
ulimit -v 2936012
"$VQ_PYTHON" -u - <<'PY'
from pathlib import Path
import zipfile,shutil
p=Path('recompile')
p.mkdir(exist_ok=True)
with zipfile.ZipFile('source.zip') as z:
    assert z.testzip() is None
    for f in z.namelist():
        if '/' not in f and f.endswith('.py'):
            compile(z.read(f),f,'exec')
            (p/f).write_bytes(z.read(f))
        assert not f.endswith(('.npz','.npy','.plan','.kmb','.dll'))
(p/'best').mkdir(exist_ok=True)
shutil.copyfile('best/submission.npz',p/'best'/'submission.npz')
PY
cd recompile
"$VQ_PYTHON" -u compile_xor.py best
"$VQ_PYTHON" -u - <<'PY'
from pathlib import Path
from archive import bundle,sha
import json
receipt=json.loads(Path('../best.receipt.json').read_text())
files=[Path('best')/f for f in receipt['sha256']]
assert all(sha(f)==receipt['sha256'][f.name] for f in files)
bundle(Path('recompiled.zip'),[('dfthcsos/'+f.name,f) for f in files])
assert sha('recompiled.zip')==receipt['zip_sha256']
report=dict(files_matching=len(files),compiled_kmb_matching=len(files)-1,
  compiled_input_sha256=sha('best/submission.npz'),zip_sha256=sha('recompiled.zip'),
  sources={p.name:sha(p) for p in Path('.').glob('*.py')})
Path('comparison.json').write_text(json.dumps(report,indent=2)+'\n')
print(report,flush=True)
PY
