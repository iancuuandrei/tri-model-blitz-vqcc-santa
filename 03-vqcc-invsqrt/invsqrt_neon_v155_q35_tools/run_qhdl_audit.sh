#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
PY="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python"
QHDL="/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts/qhdl.py"
WORK="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_v155_q35_tools"
export QHDL_WORK="$WORK/qhdl_work"
mkdir -p "$QHDL_WORK"
KMB="$WORK/v155_cap39_relabel.kmb"
LOG="$WORK/qhdl_audit.log"

{
  echo "=== QHDL OPEN ==="
  "$PY" "$QHDL" open -c "$KMB" || true
  echo ""
  echo "=== QHDL PEAK ==="
  "$PY" "$QHDL" peak -c "$KMB" --show regions || true
  echo ""
  echo "=== QHDL SCHEDULE PLATEAUS ==="
  "$PY" "$QHDL" schedule plateaus -c "$KMB" || true
  echo ""
  echo "=== QHDL SCHEDULE REPAIRS ==="
  "$PY" "$QHDL" schedule repairs -c "$KMB" --no-exec || true
  echo ""
  echo "=== QHDL MEASURE-FIRST ==="
  "$PY" "$QHDL" measure-first -c "$KMB" || true
  echo ""
  echo "=== QHDL MEASURE-OUT DRY-RUN ==="
  "$PY" "$QHDL" measure-out -c "$KMB" --dry-run || true
  echo ""
  echo "=== QHDL RETAIN ==="
  "$PY" "$QHDL" retain -c "$KMB" --top 15 || true
  echo ""
  echo "=== QHDL RECOLOUR ==="
  "$PY" "$QHDL" recolour -c "$KMB" || true
} > "$LOG" 2>&1
echo "DONE exit=$?"
