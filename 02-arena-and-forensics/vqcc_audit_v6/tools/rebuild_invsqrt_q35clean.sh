#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Clean isolated rebuild of invsqrt_astra_q35_clean (62,965.17 / Q39) from invsqrt_source_and_evidence.zip.
# All KMB/KMX evidence files are deleted from the extraction before building, to prove none is an input.
set -euo pipefail
A=/mnt/d/tri-model-blitz/00-alphaevolve-arena/vqcc_audit_v6
SRC=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_q35_clean
PROJ=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
PY=$PROJ/.venv/bin/python
W=$HOME/vqcc_audit_v6/invsqrt_q35clean
OUT=$A/clean_rebuilds/invsqrt_q35clean
rm -rf "$W"; mkdir -p "$W/pkg" "$OUT"
cp "$SRC/invsqrt_source_and_evidence.zip" "$W/"
"$PY" -I -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$W/invsqrt_source_and_evidence.zip" "$W/pkg"
cd "$W/pkg"
echo "archive sha256 $(sha256sum ../invsqrt_source_and_evidence.zip | cut -d' ' -f1)"
echo "deleting evidence circuits before build:"; find . \( -name '*.kmb' -o -name '*.kmx' \) -print -delete
export VQCC_OFFICIAL=$PROJ/data/official VQCC_PYTHON=$PY OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
T0=$(date +%s)
set +e
taskset -c 8,9,10 "$PY" -B build.py --workspace reproduction > "$OUT/build.log" 2>&1
RC=$?
set -e
T1=$(date +%s)
tail -5 "$OUT/build.log"
"$PY" -B - "$OUT/rebuild_receipt.json" "$RC" "$((T1-T0))" <<'PY'
import hashlib, json, sys
from pathlib import Path
def sha(p):
    p = Path(p); return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
exp = {'reproduction/v155/invsqrt.kmb (upstream V155 parent)': 'b4ba2126a1ac435af2ab4e8e8394eb79bdf9dfae1ccb2aad06e5fad177e47608',
       'reproduction/output/invsqrt.kmb (matched control)': '1505a5dc64f6ff1a759040a28265dc5c901ac715ec12abf063d90afcf415146b',
       'reproduction/best/output/invsqrt.kmb (champion 62,965.17)': 'acc44a886394ba289d5e333551f458a53f42348a195d284d63db58b408b3aed7'}
got = {k: sha(k.split(' ')[0]) for k in exp}
rec = dict(champion='invsqrt_astra_q35_clean', archive_sha256=sha('../invsqrt_source_and_evidence.zip'),
           exit_code=int(sys.argv[2]), build_seconds=int(sys.argv[3]), expected=exp, rebuilt=got,
           byte_identical={k: got[k] == v for k, v in exp.items()})
rec['all_identical'] = all(rec['byte_identical'].values())
json.dump(rec, open(sys.argv[1], 'w'), indent=2); print(json.dumps(rec, indent=2))
PY
[ -f reproduction/best/output/invsqrt.kmb ] && cp reproduction/best/output/invsqrt.kmb "$OUT/invsqrt_q39.kmb" || true
[ -f reproduction/best/output/build.json ] && cp reproduction/best/output/build.json "$OUT/build_best.json" || true
