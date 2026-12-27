#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Clean isolated rebuild of the Q36 (and Q35b) invsqrt circuits from invsqrt_source.zip only.
# Fresh ext4 directory, no caches, no KMX/KMB inputs. Compares against the champion's pinned digests.
set -euo pipefail
A=/mnt/d/tri-model-blitz/00-alphaevolve-arena/vqcc_audit_v6
SRC=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_q36_cleanroom_sub58k
PROJ=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
PY=$PROJ/.venv/bin/python
W=$HOME/vqcc_audit_v6/invsqrt_q36
OUT=$A/clean_rebuilds/invsqrt_q36
rm -rf "$W"; mkdir -p "$W/src" "$OUT"
cp "$SRC/invsqrt_source.zip" "$W/"
echo "source_zip_sha256 $(sha256sum "$W/invsqrt_source.zip" | cut -d' ' -f1)"
cd "$W/src" && "$PY" -I -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall('.')" ../invsqrt_source.zip
echo "kmb/kmx files in extraction: $(find . -name '*.km[bx]' | wc -l)"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$W/src/tmp
mkdir -p tmp
T0=$(date +%s)
taskset -c 6 "$PY" -B build.py 2>&1 | tail -5
taskset -c 6 "$PY" -B narrow35.py q35b 2>&1 | tail -3
T1=$(date +%s)
# kmx -> kmb with the official kickmix only (same conversion as the champion's check.sh)
PYTHONPATH=$PROJ/data/official/kickmix "$PY" -B - <<'PY'
import hashlib, kickmix, json
from pathlib import Path
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(kickmix.__file__) == 'c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
for f in ('output', 'q35b'):
    c = kickmix.Circuit.from_file(f'{f}/invsqrt.kmx', format='kmx')
    c.to_file(f'{f}/invsqrt.kmb', format='kmb')
    assert c == kickmix.Circuit.from_file(f'{f}/invsqrt.kmb', format='kmb')
    print(f, 'Q', c.num_qubits, 'ops', len(c))
PY
"$PY" -B - "$OUT/rebuild_receipt.json" "$((T1-T0))" <<'PY'
import hashlib, json, sys
from pathlib import Path
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
exp = {'output/invsqrt.kmx': '239e989a78efdb6bb033ffcfd834af9740986a1aba78db469cfa459a71a38fca',
       'output/invsqrt.kmb': '8eda6bda4545fbb0251e53541eebaa1bd211a3e4521c79a4897a803260201505',
       'q35b/invsqrt.kmx':   'b7fb0780c0306faa6eb0e135ea26689b310f136e2ad3caf719ec586d08933c3f',
       'q35b/invsqrt.kmb':   '0131e21695663ea3d963e5407d01d6bd0ab678b775fb25097281f1aa567a35d9'}
got = {k: sha(k) for k in exp}
rec = dict(champion='invsqrt_astra_q36_cleanroom_sub58k', source_zip_sha256=sha('../invsqrt_source.zip'),
           build_seconds=int(sys.argv[2]), expected=exp, rebuilt=got,
           byte_identical={k: got[k] == exp[k] for k in exp}, all_identical=got == exp)
json.dump(rec, open(sys.argv[1], 'w'), indent=2); print(json.dumps(rec, indent=2))
PY
cp output/invsqrt.kmb "$OUT/invsqrt_q36.kmb"; cp q35b/invsqrt.kmb "$OUT/invsqrt_q35b.kmb"
cp output/build.json "$OUT/build_q36.json"; cp q35b/build.json "$OUT/build_q35b.json"
