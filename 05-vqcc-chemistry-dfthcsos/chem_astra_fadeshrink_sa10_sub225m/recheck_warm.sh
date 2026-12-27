#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
bash -n admit.sh
if test -x "$HOME/opus55_venv/bin/python"; then export VQ_PYTHON="$HOME/opus55_venv/bin/python"; fi
source env.sh
ulimit -v 2936012
"$VQ_PYTHON" -B - <<'PY'
from archive import *
import platform, numpy, scipy,zlib
print(platform.python_version(), numpy.__version__,scipy.__version__,zlib.ZLIB_RUNTIME_VERSION)
old=sha('exploratory.zip')
receipt=json.loads(Path('exploratory.receipt.json').read_text())
for tag,run in zip(('default','fade-76-a-13fb','fade-76-b-719c'),receipt['runs']):
    assert sha('exploratory.'+tag+'.json')==run['receipt_sha256']
    assert json.loads(Path('exploratory.'+tag+'.json').read_text())['status']=='PASS'
assert len({r['derived_seed'] for r in receipt['runs']})==3
archive('exploratory')
assert sha('exploratory.zip')==old
print('CONTROL ARCHIVE RECHECK PASSED',old)
PY
g++ --version | head -n 1
