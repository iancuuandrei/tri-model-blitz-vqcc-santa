#!/bin/bash
set -euo pipefail
ulimit -v 983040
export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

FE="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_astra_ultra_research_sub55k/neon/follow_end"
export TMPDIR="$FE/tmp" TMP="$FE/tmp" TEMP="$FE/tmp"
export PYTHONPATH="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/kickmix"
PY="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python"
VQK="/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/vqk"
OUT="$FE/work/output"

"$PY" -B - <<PY
from pathlib import Path
import hashlib, json, kickmix
p = Path("$OUT")
kmx = kickmix.Circuit.from_file(str(p / "invsqrt.kmx"), format="kmx")
kmb = kickmix.Circuit.from_file(str(p / "invsqrt.kmb"), format="kmb")
assert kmx == kmb and kmb.num_qubits == 36
q = Path("$FE/tmp/roundtrip.kmb")
q.unlink(missing_ok=True)
try:
    kmx.to_file(str(q), format="kmb")
    raw = q.read_bytes()
    assert raw == (p / "invsqrt.kmb").read_bytes()
    rec = dict(
        kmb_sha256=hashlib.sha256(raw).hexdigest(),
        bytes=len(raw),
        qubits=kmb.num_qubits,
        operations=len(kmb),
        kmx_eq_kmb=True,
        roundtrip_exact=True,
        kickmix_sha256=hashlib.sha256(Path(kickmix.__file__).read_bytes()).hexdigest(),
    )
    (p / "kickmix_roundtrip.json").write_text(json.dumps(rec, indent=2) + "\n")
    print("ROUNDTRIP:", json.dumps(rec), flush=True)
finally:
    q.unlink(missing_ok=True)
PY

"$VQK" cost "$OUT/invsqrt.kmb" --threads 1 > "$OUT/vqk_cost_local.json"
echo "VQK_COST:"
cat "$OUT/vqk_cost_local.json"

"$VQK" verify invsqrt "$OUT/invsqrt.kmb" --threads 1 --shots-per-x 1 --salt 20261227 > "$OUT/vqk_verify_local.json"
echo "VQK_VERIFY:"
cat "$OUT/vqk_verify_local.json"
