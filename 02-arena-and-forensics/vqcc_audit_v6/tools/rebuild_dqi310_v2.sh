#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Isolated rebuild attempt of the 310.896B DQI circuit (dqi_neon_elliptic_sub300b, wave3 v1,
# SHA-256 2ce1b507...99ba). There is NO source archive for this circuit, so the build uses the
# folder's current top-level source files, copied into a fresh ext4 tree that mirrors the expected
# layout (<arena>/04-google-quantum-vqcc/sota_strike/<name>, data -> official data, sota_repos ->
# upstream archives). Build order reconstructed from stack.ps1 + wave3_config.py + local_lower.py:
#   prepare.py stack --early; init_stack.py stack; stack_config.py; wave3_config.py; jet_macros.py;
#   test_phase6.py; stack/run.py (emission); local_lower.py stack (lowering) -> stack/local/first.kmb
# v2: keeps logs in the audit folder (env.sh of the experiment overwrites $OUT, so the audit path is $AOUT).
# usage: rebuild_dqi310_v2.sh prep|emit|lower|all
set -euo pipefail
PHASE=${1:-all}
A=/mnt/d/tri-model-blitz/00-alphaevolve-arena/vqcc_audit_v6
CH=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_elliptic_sub300b
T=$HOME/vqcc_audit_v6/dqi310/T
X=$T/04-google-quantum-vqcc/sota_strike/dqi_neon_elliptic_sub300b
AOUT=$A/clean_rebuilds/dqi310896
mkdir -p "$AOUT"
log() { echo "=== $(date -Is) $*" | tee -a "$AOUT/steps.log"; }
if [[ $PHASE == prep || $PHASE == all ]]; then
  rm -rf "$HOME/vqcc_audit_v6/dqi310"
  mkdir -p "$X" "$T/00-alphaevolve-arena/research"
  ln -s /mnt/d/tri-model-blitz/04-google-quantum-vqcc/data "$T/04-google-quantum-vqcc/data"
  ln -s /mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv "$T/04-google-quantum-vqcc/.venv"
  ln -s /mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos "$T/00-alphaevolve-arena/research/sota_repos"
  # top-level source files only (no stack/, jet/, receipts/, v1_certified_*/, tmp/, __pycache__/, research_probes/)
  find "$CH" -maxdepth 1 -type f -exec cp -p {} "$X/" \;
  cp -rp "$CH/notices" "$X/notices"; mkdir -p "$X/qhdl" "$X/tmp" "$X/receipts"
  ( cd "$X" && sha256sum $(find . -maxdepth 1 -type f | sort) > "$AOUT/source_snapshot.sha256" )
  log "copied $(wc -l < "$AOUT/source_snapshot.sha256") top-level files; no KMB/KMX: $(find "$X" -name '*.km[bx]' | wc -l)"
fi
cd "$X"
source env.sh
export WIDTH=889 MKL_DYNAMIC=FALSE OMP_THREAD_LIMIT=1
PY=$PROJ/.venv/bin/python
run() { local name=$1; shift; log "start $name"; local t0=$(date +%s); "$@" > "$AOUT/$name.log" 2>&1 || { log "FAILED $name rc=$? ($(( $(date +%s)-t0 ))s)"; tail -20 "$AOUT/$name.log"; exit 3; }; log "done $name ($(( $(date +%s)-t0 ))s)"; }
if [[ $PHASE == prep || $PHASE == all ]]; then
  run prepare      taskset -c 13 "$PY" -B prepare.py stack --early
  run init_stack   taskset -c 13 "$PY" -B init_stack.py stack
  run stack_config taskset -c 13 "$PY" -B stack_config.py
  run wave3_config taskset -c 13 "$PY" -B wave3_config.py
  run jet_macros   taskset -c 13 "$PY" -B jet_macros.py
  run test_phase6  taskset -c 13 "$PY" -uB test_phase6.py
  diff <(cd "$CH/jet" && sha256sum *.kmb interfaces.json) <(cd jet && sha256sum *.kmb interfaces.json) > "$AOUT/jet_macro_diff.txt" && log "jet macros identical to champion's jet/" || log "jet macros DIFFER from champion's jet/ (see jet_macro_diff.txt)"
fi
if [[ $PHASE == emit || $PHASE == all ]]; then
  run emission taskset -c 13 "$PY" -uB stack/run.py
  cp stack/emission.log "$AOUT/stack_emission.log" 2>/dev/null || true
  cp stack/fusion_counts.json "$AOUT/fusion_counts.json"
  sha256sum stack/full.kmb | tee -a "$AOUT/steps.log"
fi
if [[ $PHASE == lower || $PHASE == all ]]; then
  run lowering taskset -c 13 "$PY" -Bu local_lower.py stack
  cp stack/lowering.json "$AOUT/lowering.json"
  "$PY" -B - "$AOUT/rebuild_receipt.json" <<'PY'
import hashlib, json, sys
from pathlib import Path
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
exp = {'stack/full.kmb': '539eeb30e954fb072218700335a3b8c0d92f8335bd1ba5ee44587f938ec11166',       # champion stack/full.kmb
       'stack/local/jet.kmb': '8b478a8c7db52d7183b512b3819e2583cbdec9530bd4b0e7695542a4367d5464',  # lowering.json "source"
       'stack/local/first.kmb': '2ce1b507b6514e9b48a4c727b4fc7963f193e63e089a3f1e10592933016699ba'}
got = {k: sha(k) if Path(k).exists() else None for k in exp}
champ = json.load(open('/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_elliptic_sub300b/v1_certified_310.896b/fusion_counts.json'))
mine = json.load(open('stack/fusion_counts.json'))
rec = dict(champion='dqi_neon_elliptic_sub300b v1_certified_310.896b', expected=exp, rebuilt=got,
           byte_identical={k: got[k] == v for k, v in exp.items()},
           fusion_counts_identical=champ == mine,
           fusion_count_diff={k: (champ.get(k), mine.get(k)) for k in set(champ) | set(mine) if champ.get(k) != mine.get(k)})
rec['all_identical'] = all(rec['byte_identical'].values())
json.dump(rec, open(sys.argv[1], 'w'), indent=2); print(json.dumps(rec, indent=2))
PY
fi
