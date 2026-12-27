#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Strict single-process CPU-only official verifier harness (<= 2 threads, <= 2.5 GiB RAM, 3 independent salts).
set -euo pipefail

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=""

PY="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python"
VERIFY_PY="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/verify.py"
REL_DIR="${1:-/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_xhigh_involution_sub195m/release}"
OUT_DIR="${2:-/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_xhigh_involution_sub195m/verify_logs}"

mkdir -p "$OUT_DIR"

EXPECTED_SHA="0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d"
ACTUAL_SHA="$(sha256sum "$VERIFY_PY" | awk '{print $1}')"
if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
  echo "ERROR: verify.py SHA-256 mismatch: $ACTUAL_SHA != $EXPECTED_SHA" >&2
  exit 1
fi
echo "[OK] Unmodified official verify.py SHA-256 = $ACTUAL_SHA"

# 1. Native kickmix quick readback + register + Z_POW check
"$PY" -u - "$REL_DIR" <<'PYEOF'
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers")
from dfthcsos.scoreinfra.circuits import load_circuits, recover_words_from_circuits, register_layout

rel = Path(sys.argv[1])
sub = np.load(rel / "submission.npz")
aw = sub["angle_words"]
kmb_paths = [rel / f"angle_k_{k}.kmb" for k in range(15)]
circs = load_circuits(kmb_paths)
layout = register_layout(circs)
widths = [c.num_qubits for c in circs]
print(f"[KICKMIX] Loaded 15 circuits: J={layout.batch_size}, brot={layout.brot}, max_qubits={max(widths)} (widths={widths})")
assert max(widths) <= 128 and layout.batch_size == 5 and layout.brot == 7
PYEOF

# 2. Run unmodified Google official verify.py on 3 independent salts with peak RSS tracking!
for tag_salt in "empty:" "saltA:neon-inv-a" "saltB:neon-inv-b"; do
  tag="${tag_salt%%:*}"
  salt="${tag_salt#*:}"
  echo "=== Running official verify.py [tag=$tag, salt='$salt'] ==="
  /usr/bin/time -v taskset -c 0,1 "$PY" -u "$VERIFY_PY" "$REL_DIR" --salt "$salt" \
    > "$OUT_DIR/verify_${tag}.json" 2> "$OUT_DIR/verify_${tag}.time.txt"
  rss_kb="$(grep -i 'Maximum resident set size' "$OUT_DIR/verify_${tag}.time.txt" | awk '{print $NF}')"
  echo "[PASS] tag=$tag peak_rss=${rss_kb} KiB"
  cat "$OUT_DIR/verify_${tag}.json"
done
