#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Isolated rebuild of chem_neon_qromplan_sub243m/best.zip from its source.zip.
# The archive's own certify_final.sh is hard-wired to the champion folder (it copies plans from
# coded_best_mega/ and uncoded_best_mega/, which are not in the archive, and rm -rf's $WORK/best),
# so it cannot be run without touching the champion. Its STEP 1 (emit from the archived plans) is
# run here on a fresh extraction instead. The plan search itself is not replayed.
set -euo pipefail
A=/mnt/d/tri-model-blitz/00-alphaevolve-arena/vqcc_audit_v6
SRC=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m
PROJ=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
PY=${1:-$PROJ/.venv/bin/python}
TAG=chem_neon_np$("$PY" -c 'import numpy;print(numpy.__version__)')
W=$HOME/vqcc_audit_v6/$TAG
OUT=$A/clean_rebuilds/$TAG
rm -rf "$W"; mkdir -p "$W/run" "$OUT"
cp "$SRC/source.zip" "$W/"
"$PY" -I -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$W/source.zip" "$W/run"
cd "$W/run"
echo "archive sha256 $(sha256sum ../source.zip | cut -d' ' -f1)"
export PYTHONPATH=$PROJ/data/official/kickmix:$PROJ/data/official/verifiers OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
T0=$(date +%s)
set +e
taskset -c 12 "$PY" -u src/emit.py final_plans/factor.npz rebuilt final_plans > "$OUT/emit.log" 2>&1
RC=$?
set -e
T1=$(date +%s)
tail -4 "$OUT/emit.log"
"$PY" -B - "$OUT/rebuild_receipt.json" "$RC" "$((T1-T0))" "$SRC/best.zip" <<'PY'
import hashlib, json, sys, glob, zipfile
from pathlib import Path
out, rc, secs, bz = sys.argv[1:]
def sha(b): return hashlib.sha256(b).hexdigest()
z = zipfile.ZipFile(bz)
exp = {Path(n).name: sha(z.read(n)) for n in z.namelist() if not n.endswith('/')}
got = {Path(p).name: sha(Path(p).read_bytes()) for p in sorted(glob.glob('rebuilt/*')) if Path(p).suffix in ('.kmb', '.npz')}
rec = dict(champion='chem_neon_qromplan_sub243m', scope='emission from archived plans only (search not replayed)',
           archive_sha256=sha(Path('../source.zip').read_bytes()), exit_code=int(rc), build_seconds=int(secs),
           expected=exp, rebuilt=got, byte_identical={k: got.get(k) == v for k, v in exp.items()})
rec['all_identical'] = all(rec['byte_identical'].values()) and len(got) == len(exp)
json.dump(rec, open(out, 'w'), indent=2); print(json.dumps({k: rec[k] for k in ('exit_code', 'build_seconds', 'all_identical')}))
PY
