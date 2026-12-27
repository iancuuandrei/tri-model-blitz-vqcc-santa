#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run in a new directory containing this evidence bundle. All generated files stay local.
set -euo pipefail
cd "$(dirname "$0")"
work="$PWD"
: "${BASE67:=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra_council5_build55_q889/source.zip}"
: "${PY:=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python}"
: "${OFFICIAL:=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official}"
export BASE67 PY OFFICIAL
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 WIDTH=889 SCAN55=Clean DQI_BASE=0 MODE_SCAN=1
export TMPDIR="$PWD"
ulimit -v 480000
taskset -pc "${CPU67:-10}" $$ >/dev/null
for folder in src patched; do
    if ! test -f "$folder/stack/code/component.py"; then
        "$PY" -B - "$folder" <<'PY'
from pathlib import Path
import sys,hashlib,os,zipfile
p=Path(os.environ['BASE67'])
with p.open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest()=='78150f52e86e1bb5cb3a18d8fab667d700d7fc1b48694cce0aff39761c69f387'
with zipfile.ZipFile(p) as z:
    z.extractall(sys.argv[1])
PY
        if test "$folder" = patched; then
            git -C "$folder" -c core.autocrlf=false apply --whitespace=error "$work/s2_terminal_patch.diff"
            git -C "$folder" -c core.autocrlf=false apply --whitespace=error "$work/standalone_accounting.diff"
        fi
        "$PY" -B "$folder/inputs.py"
        "$PY" -B "$folder/provision.py" "$OFFICIAL"
    fi
done
export TMPDIR="$PWD/src/tmp"
"$PY" -uB "$work/patched/test_terminal67.py"
"$PY" -uB "$work/joint67.py"
"$PY" -uB "$work/pair67_trial.py"
for name in control final67; do
    SHOTS=51200 COUNT=0 LOCAL=0 PROFILE=1 "$PY" -uB "$work/profile67.py" "$name"
    SHOTS=1024 "$PY" -uB "$work/full67.py" "$name"
done
"$PY" -B "$work/audit67.py"
"$PY" -B "$work/results67.py"
"$PY" -B "$work/report67.py"
