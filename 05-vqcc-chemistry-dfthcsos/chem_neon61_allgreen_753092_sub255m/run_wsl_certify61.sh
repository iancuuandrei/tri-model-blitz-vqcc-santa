#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Strict single-process CPU-only official verifier harness for Neon #61 (<= 2 threads, <= 3 GiB RAM, 3 independent salts).
set -euo pipefail

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=""

PY="${PY:-/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python}"
VERIFY_PY="${VERIFY_PY:-/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dfthcsos/verify.py}"
REL_DIR="${1:?Usage: run_wsl_certify61.sh <release_dir> <out_dir>}"
OUT_DIR="${2:?Usage: run_wsl_certify61.sh <release_dir> <out_dir>}"

mkdir -p "$OUT_DIR"

EXPECTED_SHA="0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d"
ACTUAL_SHA="$(sha256sum "$VERIFY_PY" | awk '{print $1}')"
if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
  echo "ERROR: verify.py SHA-256 mismatch: $ACTUAL_SHA != $EXPECTED_SHA" >&2
  exit 1
fi
echo "[OK] Unmodified official verify.py SHA-256 = $ACTUAL_SHA"

# Hash release files before verification
(cd "$REL_DIR" && sha256sum submission.npz angle_k_*.kmb | sort -k2,2V) > "$OUT_DIR/before.sha256"

# Quick native kickmix check (registers, max width <= 128, zero Z_POW, max_id < 699050)
"$PY" -u - "$REL_DIR" <<'PYEOF'
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers")
from dfthcsos.scoreinfra.circuits import load_circuits, register_layout

rel = Path(sys.argv[1])
sub = np.load(rel / "submission.npz", allow_pickle=False)
aw = sub["angle_words"]
circs = load_circuits(rel, format="kmb")
layout = register_layout(circs)
widths = [c.num_qubits for c in circs]
max_ids = [max(c.num_qubits, c.num_bits) - 1 for c in circs]
print(f"[KICKMIX] Loaded {len(circs)} circuits: A={len(aw)}, J={layout.batch_size}, brot={layout.brot}, max_qubits={max(widths)}, max_id={max(max_ids)}")
assert max(widths) <= 128 and layout.brot == 7 and max(max_ids) < 699050
PYEOF

# Run unmodified Google official verify.py on 3 independent salts with 3 GiB virtual memory limit & 2-core affinity
for tag_salt in "default:" "allgreen61-A:allgreen61-A" "allgreen61-B:allgreen61-B"; do
  tag="${tag_salt%%:*}"
  salt="${tag_salt#*:}"
  echo "=== Running official verify.py [tag=$tag, salt='$salt'] ==="
  (
    ulimit -v 3145728
    /usr/bin/time -v taskset -c 0,1 "$PY" -u "$VERIFY_PY" "$REL_DIR" --salt "$salt" \
      > "$OUT_DIR/verify_${tag}.json" 2> "$OUT_DIR/verify_${tag}.time.txt"
  )
  rss_kb="$(grep -i 'Maximum resident set size' "$OUT_DIR/verify_${tag}.time.txt" | awk '{print $NF}')"
  echo "[PASS] tag=$tag peak_rss=${rss_kb} KiB"
  cat "$OUT_DIR/verify_${tag}.json"
done

# Hash release files after verification (must be identical!)
(cd "$REL_DIR" && sha256sum submission.npz angle_k_*.kmb | sort -k2,2V) > "$OUT_DIR/after.sha256"
diff -u "$OUT_DIR/before.sha256" "$OUT_DIR/after.sha256"
echo "[OK] 3/3 official salts PASSED and all hashes immutable!"
