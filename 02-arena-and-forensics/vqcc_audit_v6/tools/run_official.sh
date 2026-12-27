#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Run one UNMODIFIED official Google VQCC verifier under a cgroup memory cap (VQCC_MEMMAX, default 3.5 GiB).
# A sampler records cgroup memory.current and the process count every 2 s in OUT_JSON.memtrace.
# usage: run_official.sh TASK CIRCUIT SALT OUT_JSON [CPUS]
#   TASK    = dqi | invsqrt | dfthcsos
#   CIRCUIT = .kmb file (dqi, invsqrt) or extracted submission directory (dfthcsos)
# Writes OUT_JSON (verifier stdout), OUT_JSON.stderr, OUT_JSON.meta.json (timing, peak memory, hashes).
set -uo pipefail
TASK=$1; CIRCUIT=$2; SALT=$3; OUT=$4; CPUS=${5:-2,3}
PROJ=${VQCC_PROJECT:-/mnt/d/tri-model-blitz/04-google-quantum-vqcc}
OFF=$PROJ/data/official
PY=${VQCC_PYTHON:-$PROJ/.venv/bin/python}
MEM=${VQCC_MEMMAX:-3584M}
WORKERS=${VQCC_WORKERS:-2}
export PYTHONPATH=$OFF/kickmix:$OFF/verifiers
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
case "$TASK" in
  dqi)      VER=$OFF/verifiers/dqi/verify_submission_dqi.py
            ARGS=("$CIRCUIT" --salt "$SALT" --max-workers "$WORKERS") ;;
  invsqrt)  VER=$OFF/verifiers/invsqrt/verify_submission_invsqrt.py
            ARGS=("$CIRCUIT" --salt "$SALT" --max-workers "$WORKERS") ;;
  dfthcsos) VER=$OFF/verifiers/dfthcsos/verify.py   # single-process verifier: no worker option exists
            ARGS=("$CIRCUIT" --salt "$SALT") ;;
  *) echo "unknown task $TASK" >&2; exit 2 ;;
esac
mkdir -p "$(dirname "$OUT")"
T0=$(date +%s.%N)
systemd-run --user --scope -q -p MemoryMax=$MEM -p MemorySwapMax=0 \
  bash -c 'CG=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup); S=$(date +%s);
    ( while sleep 2; do echo "$(( $(date +%s) - S )) $(cat $CG/memory.current) $(wc -l < $CG/cgroup.procs)"; done ) > "$3.memtrace" 2>/dev/null & MON=$!;
    taskset -c "$1" "$2" -B "${@:5}" > "$3" 2> "$3.stderr"; rc=$?; kill $MON 2>/dev/null;
    cat $CG/memory.peak > "$3.peak" 2>/dev/null; echo $rc > "$3.rc"; exit $rc' \
  _ "$CPUS" "$PY" "$OUT" "$4" "$VER" "${ARGS[@]}"
RC=$?
T1=$(date +%s.%N)
"$PY" - "$OUT" "$TASK" "$CIRCUIT" "$SALT" "$VER" "$OFF/kickmix/kickmix.so" "$T0" "$T1" "$RC" "$MEM" "$WORKERS" "$CPUS" <<'EOF'
import hashlib, json, os, sys, platform
out, task, circ, salt, ver, kso, t0, t1, rc, mem, workers, cpus = sys.argv[1:]
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()
peak = None
try:
    peak = int(open(out + '.peak').read().strip())
except Exception:
    pass
meta = dict(task=task, circuit=circ, salt=salt, verifier=ver, verifier_sha256=sha(ver),
            kickmix_so=kso, kickmix_sha256=sha(kso), wall_seconds=round(float(t1) - float(t0), 2),
            exit_code=int(rc), memory_max=mem, cgroup_memory_peak_bytes=peak,
            cgroup_memory_peak_gib=None if peak is None else round(peak / 2**30, 3),
            max_workers=int(workers), cpus=cpus, python=sys.version.split()[0], host=platform.node())
if os.path.isfile(circ):
    meta['circuit_sha256_file'] = sha(circ)
json.dump(meta, open(out + '.meta.json', 'w'), indent=2)
print(json.dumps(meta))
EOF
exit $RC
