#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
: "${VQCC_BASE:?Set VQCC_BASE to the local VQCC project root}"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ulimit -v 983040
mkdir -p tmp
export TMPDIR="$PWD/tmp" TMP="$PWD/tmp" TEMP="$PWD/tmp"
export PYTHONPATH="$VQCC_BASE/data/official/kickmix"
py="$VQCC_BASE/.venv/bin/python"
kit="${VQK_BINARY:-$(dirname "$VQCC_BASE")/00-alphaevolve-arena/sota_infra/bin/vqk}"
"$py" -B - <<'PY'
from pathlib import Path
import hashlib, json
import kickmix
p=Path("output")
kmx=kickmix.Circuit.from_file(str(p/"invsqrt.kmx"),format="kmx")
kmb=kickmix.Circuit.from_file(str(p/"invsqrt.kmb"),format="kmb")
assert kmx==kmb and kmb.num_qubits==36
q=Path("tmp/roundtrip.kmb")
assert not q.exists()
try:
    kmx.to_file(str(q),format="kmb")
    raw=q.read_bytes()
    assert raw==(p/"invsqrt.kmb").read_bytes()
    print(json.dumps(dict(kmb_sha256=hashlib.sha256(raw).hexdigest(),
                       bytes=len(raw),qubits=kmb.num_qubits,operations=len(kmb),
                       kickmix_sha256=hashlib.sha256(Path(kickmix.__file__).read_bytes()).hexdigest())))
finally:
    q.unlink(missing_ok=True)
PY
"$kit" verify invsqrt output/invsqrt.kmb --threads 1 --shots-per-x 1
