#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Clean isolated rebuild of chem_astra_break_251m_fullxor from its source archive.
# usage: rebuild_chem_break.sh MODE ARCHIVE [VQ_PYTHON]
#   MODE    = solve (winner, needs spaces.json) | strict
#   ARCHIVE = source.zip | strict-source.zip
# The documented command `bash rebuild.sh MODE` runs in a fresh ext4 directory with no caches.
set -euo pipefail
MODE=$1; ARCH=$2; VQP=${3:-/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python}
A=/mnt/d/tri-model-blitz/00-alphaevolve-arena/vqcc_audit_v6
SRC=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_break_251m_fullxor
TAG=chem_${MODE}_$(basename "$ARCH" .zip)_np$("$VQP" -c 'import numpy;print(numpy.__version__)')
W=$HOME/vqcc_audit_v6/$TAG
OUT=$A/clean_rebuilds/$TAG
rm -rf "$W"; mkdir -p "$W/run" "$OUT"
cp "$SRC/$ARCH" "$W/"
"$VQP" -I -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$W/$ARCH" "$W/run"
cd "$W/run"
echo "archive $ARCH sha256 $(sha256sum ../$ARCH | cut -d' ' -f1)"
echo "binary/circuit inputs in extraction: $(find . -name '*.km[bx]' -o -name '*.so' -o -name 'erase' -o -name 'relation' | wc -l)"
export PROJECT=/mnt/d/tri-model-blitz/04-google-quantum-vqcc VQ_PYTHON=$VQP
T0=$(date +%s)
set +e
taskset -c 7 bash rebuild.sh "$MODE" > "$OUT/rebuild.log" 2>&1
RC=$?
set -e
T1=$(date +%s)
tail -5 "$OUT/rebuild.log"
"$VQP" -B - "$OUT/rebuild_receipt.json" "$MODE" "$ARCH" "$RC" "$((T1-T0))" "$VQP" <<'PY'
import hashlib, json, sys, glob, os
from pathlib import Path
out, mode, arch, rc, secs, vqp = sys.argv[1:]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
d = 'rebuilt' if mode == 'solve' else 'rebuilt-strict'
ref = json.load(open('winner.receipt.json' if mode == 'solve' else 'strict.receipt.json'))
exp = ref.get('sha256') or ref.get('files') or {}
got = {Path(p).name: sha(p) for p in sorted(glob.glob(f'{d}/*')) if Path(p).suffix in ('.kmb', '.npz')}
rec = dict(champion='chem_astra_break_251m_fullxor', mode=mode, archive=arch, archive_sha256=sha('../' + arch),
           exit_code=int(rc), build_seconds=int(secs), python=vqp,
           expected=exp, rebuilt=got,
           byte_identical={k: got.get(k) == v for k, v in exp.items()} if exp else None)
rec['all_identical'] = bool(exp) and all(rec['byte_identical'].values()) and len(got) == len(exp)
json.dump(rec, open(out, 'w'), indent=2)
print(json.dumps({k: rec[k] for k in ('mode', 'exit_code', 'build_seconds', 'all_identical')}))
PY
