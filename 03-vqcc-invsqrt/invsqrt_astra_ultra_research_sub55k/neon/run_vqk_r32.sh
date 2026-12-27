#!/bin/bash
set -euo pipefail
cd /mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon
trap 'rm -f _tmp_invsqrt_r32.kmx _tmp_invsqrt_r32.kmb' EXIT
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD" TMP="$PWD" TEMP="$PWD"
ulimit -v 983040
prj="/mnt/d/tri-model-blitz/04-google-quantum-vqcc"
arena="/mnt/d/tri-model-blitz/00-alphaevolve-arena"
export PYTHONPATH="$prj/data/official/kickmix"
py="$prj/.venv/bin/python"
kit="$arena/sota_infra/bin/vqk"
"$py" -B - <<'PY'
import hashlib, kickmix
assert hashlib.sha256(open(kickmix.__file__, "rb").read()).hexdigest() == "c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e"
c = kickmix.Circuit.from_file("_tmp_invsqrt_r32.kmx", format="kmx")
c.to_file("_tmp_invsqrt_r32.kmb", format="kmb")
print("Compiled official KMB: Q=", c.num_qubits, "len=", len(c), flush=True)
PY
"$kit" verify invsqrt _tmp_invsqrt_r32.kmb --threads 2 --shots-per-x 1 | tee exp8c_vqk_q36_r32_receipt.json
