#!/usr/bin/env bash
# Preserve the completed runs and rerun only a missing third result.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
export TMPDIR="$PWD"
if test -s evidence/official-3.json; then echo 'third result already present';exit 0;fi
for k in 1 2; do grep -q '"status": "PASS"' "evidence/official-$k.json"; done
sha256sum -c evidence/verifier_inputs.txt
base=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
py="$base/.venv/bin/python"
official="$base/data/official/verifiers/invsqrt/verify_submission_invsqrt.py"
salt=$(sed -n '3p' evidence/salts.txt | tr -d '\r')
test -n "$salt"
test "$(sort -u evidence/salts.txt | wc -l)" -eq 3
echo "official 3 restart after Windows reboot, WSL Ubuntu $(date --iso-8601=seconds)" >>evidence/timing.txt
/usr/bin/time -v -o evidence/official-3.resources "$py" -B "$official" invsqrt.kmb --max-workers 2 --salt "$salt" > evidence/official-3.json
cat evidence/official-3.json
echo "official 3 end $(date --iso-8601=seconds)" >>evidence/timing.txt
u="/sys/fs/cgroup$(cut -d : -f3 /proc/self/cgroup)"
{ echo "$u";for name in memory.max memory.swap.max memory.peak memory.current; do echo "$name $(cat "$u/$name")";done; } >evidence/peak_memory_retry.txt
