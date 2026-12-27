#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Isolated rebuild of the 311.579B DQI wave2 circuit (qv2_neon_wave2_q889.kmb, SHA-256 8f4c8028...).
# The generator hard-codes absolute paths:
#   WAVE2_DIR = .../dqi_neon_infotheory_adaptive/wave2   (imports wave2_kernels.py from there)
#   DQI5_ROOT = .../dqi_neon_clean_q890                  (clean_src_bundle.zip + kernels/: NOT in source.zip)
#   FAST_TMP  = /tmp/neon_q890_run  (reused without any hash check if it already exists)
#   WORK_TMP  = /tmp/dqi_neon_wave2
# To rebuild from the archive without touching any champion folder or shared cache, the run happens
# in a private user+mount namespace where
#   /tmp       <- bind of an empty ext4 directory (fresh cache, nothing shared with sibling jobs)
#   WAVE2_DIR  <- bind of a fresh extraction of wave2/source.zip
#   DQI5_ROOT  <- bind of a fresh copy of clean_src_bundle.zip + kernels/*.py,*.json (hashes recorded)
set -euo pipefail
A=/mnt/d/tri-model-blitz/00-alphaevolve-arena/vqcc_audit_v6
S=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike
PROJ=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
PY=$PROJ/.venv/bin/python
W=$HOME/vqcc_audit_v6/dqi_wave2
OUT=$A/clean_rebuilds/dqi_wave2
rm -rf "$W"; mkdir -p "$W/src" "$W/dqi5" "$W/tmp" "$OUT"
cp "$S/dqi_neon_infotheory_adaptive/wave2/source.zip" "$W/"
"$PY" -I -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$W/source.zip" "$W/src"
cp -p "$S/dqi_neon_clean_q890/clean_src_bundle.zip" "$W/dqi5/"
mkdir -p "$W/dqi5/kernels"; cp -p "$S"/dqi_neon_clean_q890/kernels/*.py "$S"/dqi_neon_clean_q890/kernels/*.json "$W/dqi5/kernels/"
( cd "$W" && sha256sum source.zip dqi5/clean_src_bundle.zip dqi5/kernels/* > "$OUT/inputs.sha256" )
cat "$OUT/inputs.sha256"
echo "kmb/kmx in inputs: $(find "$W/src" "$W/dqi5" -name '*.km[bx]' | wc -l)"
export PYTHONPATH=$PROJ/data/official/kickmix OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 RAYON_NUM_THREADS=3
T0=$(date +%s)
set +e
unshare -rm bash -c '
  set -e
  mount --bind "$1/tmp" /tmp
  mount --bind "$1/src" "$2/dqi_neon_infotheory_adaptive/wave2"
  mount --bind "$1/dqi5" "$2/dqi_neon_clean_q890"
  cd /tmp
  exec taskset -c 13,14,15 "$3" -u "$2/dqi_neon_infotheory_adaptive/wave2/build_qv2_neon_wave2_q889.py" --build \
       --work-dir /tmp/dqi_neon_wave2/build --out /tmp/out/qv2_neon_wave2_q889.kmb
' _ "$W" "$S" "$PY" > "$OUT/build.log" 2>&1
RC=$?
set -e
T1=$(date +%s)
tail -6 "$OUT/build.log"
cp "$W/tmp/out/qv2_neon_wave2_q889.build_report.json" "$OUT/" 2>/dev/null || true
"$PY" -B - "$OUT/rebuild_receipt.json" "$RC" "$((T1-T0))" "$W/tmp/out/qv2_neon_wave2_q889.kmb" <<'PY'
import hashlib, json, sys
from pathlib import Path
out, rc, secs, kmb = sys.argv[1:]
def sha(p):
    p = Path(p)
    if not p.exists(): return None
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
exp = '8f4c802824a7fbb83a2e37cb880c28451377cc7014df7dd49e0125e1233d1991'
raw_exp = 'c04086c997c0a079b2256ad58fa0ffcd5cbd2e1e2311cb194d5f2035db4a4f9a'
rep = {}
try: rep = json.load(open(Path(kmb).with_suffix('.build_report.json')))
except Exception: pass
rec = dict(champion='dqi_neon_infotheory_adaptive/wave2', exit_code=int(rc), build_seconds=int(secs),
           expected_final=exp, rebuilt_final=sha(kmb), expected_raw=raw_exp, rebuilt_raw=rep.get('raw_sha256'),
           final_identical=sha(kmb) == exp, raw_identical=rep.get('raw_sha256') == raw_exp)
rec['all_identical'] = rec['final_identical']
json.dump(rec, open(out, 'w'), indent=2); print(json.dumps(rec, indent=2))
PY
