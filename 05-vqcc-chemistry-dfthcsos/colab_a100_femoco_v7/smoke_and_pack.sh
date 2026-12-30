#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

SRC=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/colab_a100_femoco_v7
TMP="/tmp/vqcc_colab_smoketest_$$"
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$TMP"
cp -r "$SRC/vqcc" "$TMP/vqcc"

PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
cd "$TMP/vqcc/sota_strike/v7_colab"

"$PY" -B build.py
"$PY" -B - <<'EOF'
import shapes_colab, working_set, common, readback, orientation
import chain, codes, synth, leaders, short_leaders, v5_guided
import prepare83, endgame, finish83, certify, colab_orchestrator

raw, fixed = readback.load()
t = orientation.protected_tree()
print(
    "LINUX SMOKE TEST 100% PASS!",
    "protected_tree=", t.shape,
    "shapes=", len(shapes_colab.SHAPES),
    "peak_rss_MB=", round(working_set.peak_rss() / 1048576, 1),
)
EOF

find "$SRC/vqcc" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
tar -czf "$SRC/vqcc_chem_colab_v7.tar.gz" -C "$SRC" vqcc
ls -lh "$SRC/vqcc_chem_colab_v7.tar.gz"
sha256sum "$SRC/vqcc_chem_colab_v7.tar.gz" "$SRC/FeMoCo_V7_Colab_A100.ipynb"
