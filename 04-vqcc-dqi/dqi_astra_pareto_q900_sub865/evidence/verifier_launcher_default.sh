#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run only after native admission. All large temporary mappings use tmp/ on D.
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")"
if [[ "$1" != --scoped ]]; then
    [[ "$1" == "--threads" && "$2" == 2 && "$3" =~ ^[012]$ ]] || exit 2
    exec systemd-run --user --scope -q -p MemoryHigh=1984M -p MemoryMax=2304M -p MemorySwapMax=640M -p CPUQuota=200% bash "$PWD/verify_storage.sh" --scoped "$@"
fi
shift
[[ "$1" == "--threads" && "$2" == 2 && "$3" =~ ^[012]$ ]] || exit 2
idx="$3"
cg="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"
test "$(cat "$cg/memory.max")" = 2415919104
test "$(cat "$cg/memory.swap.max")" = 671088640
trap 'echo "memory.peak=$(cat "$cg/memory.peak")"; echo "swap.peak=$(cat "$cg/memory.swap.peak")"; cat "$cg/memory.events"' EXIT
[[ "$PWD" == /mnt/d/* ]]
export HOME="$PWD" XDG_CACHE_HOME="$PWD/tmp" TMPDIR="$PWD/tmp"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 LC_ALL=C.UTF-8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MALLOC_ARENA_MAX=2
project="$(realpath ../../..)"
python="$project/.venv/bin/python"
official="$project/data/official"
export PYTHONPATH="$official/kickmix:$official/verifiers"
ver="$official/verifiers/dqi/verify_submission_dqi.py"
lib="$official/kickmix/kickmix.so"
test "$(sha256sum "$ver" | cut -d' ' -f1)" = f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65
test "$(sha256sum "$lib" | cut -d' ' -f1)" = c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e
test -s tmp/disk_allocator.so
test -s ../evidence/prescreen.json
file="$("$python" -B -c 'import json;print(json.load(open("stack/lowering.json"))["selected"])')"
digest="$(sha256sum "$file" | cut -d' ' -f1)"
"$python" -B - "$digest" <<'PY'
import json,sys
prescreen=json.load(open('../evidence/prescreen.json'))
assert prescreen['circuit_sha256']==sys.argv[1]
assert prescreen['shots']>=30000 and prescreen['value_errors']==prescreen['phase_errors']==0
assert prescreen['zero_error_score_projection']<310479000000
PY
salts=("" "fusion-proof-A" "fusion-proof-B")
salt="${salts[$idx]}"
dst="../evidence/official-$idx.json"
test ! -e "$dst"
test ! -e "$dst.partial"
echo "Starting unmodified verifier with --max-workers 2 for $digest draw $idx salt '$salt'"
sha256sum "$ver" "$lib" tmp/disk_allocator.so
# LD_PRELOAD replaces only C++ heap allocation for oversized arrays.
# Do not patch the verifier, simulator, circuit, inputs or their RNG.
time env LD_PRELOAD="$PWD/tmp/disk_allocator.so" "$python" -uB "$ver" "$file" --num-shots 102400 --batch-size 256 --max-workers "$2" --salt "$salt" > "$dst.partial"
"$python" -B - "$dst" "$digest" "$salt" <<'PY'
from pathlib import Path
import sys,json
dst,digest,salt=sys.argv[1:]
p=Path(dst+'.partial')
t=json.loads(p.read_bytes())
assert t['circuit_sha256']==digest and t['verified_shots']==102400,t
p.replace(dst)
print('draw',repr(salt),{k:t[k] for k in ('status','num_qubits','value_errors','phase_errors','toffoli_count','score')})
PY
