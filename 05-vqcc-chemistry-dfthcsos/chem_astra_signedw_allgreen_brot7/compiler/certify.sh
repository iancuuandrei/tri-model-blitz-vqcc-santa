#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Hash the original WSL verifier files before and after the CLI calls.
set -euo pipefail
cd "$(dirname "$0")"
project="${PROJECT:-/mnt/d/tri-model-blitz/04-google-quantum-vqcc}"
official="$project/data/official"
name="${1:-research}"
check="$PWD/official.sha256"
if [[ ${CHECKED_RAM:-0} == 1 ]]; then
    mirror="$PWD/.verification-ram"
    if [[ ${2:-} != --inner ]]; then
        mkdir -p "$mirror"
        exec taskset -c 0,1 unshare --user --map-root-user --mount --fork bash certify.sh "$name" --inner
    fi
    mount -n -t tmpfs -o size=192m,mode=755 tmpfs "$mirror"
    while read -r hash path; do
        mkdir -p "$mirror/$(dirname "$path")"
        cp "$official/$path" "$mirror/$path"
    done < "$check"
    official="$mirror"
fi
base="$PWD/receipts/$name"
mkdir -p "$base" "$PWD/.cache"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HOME="$PWD" XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD" CUDA_CACHE_PATH="$PWD/.cuda"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$official/kickmix:$official/verifiers" LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export LC_ALL=C
exec 8>"$PWD/.official-serial.lock"
flock -x 8
(cd "$official" && sha256sum --check "$check") > "$base/inputs.before"
(cd "$name" && sha256sum *.kmb submission.npz) > "$base/before.sha256"
ulimit -v 2048000
status=0
for salt in sw7-a-4d3b8761 sw7-b-f8921365 sw7-c-20ae9134; do
    record="$base/$salt"
    printf '%s %s\n' "$salt" "$(date -u +%FT%TZ)"
    ec=0
    taskset -c 0,1 /usr/bin/time -v -o "$record.resources" "$project/.venv/bin/python" -B -u "$official/verifiers/dfthcsos/verify.py" "$PWD/$name" --salt "$salt" > "$record.json" 2> "$record.stderr" || ec=$?
    printf '%s\n' "$ec" > "$record.exit"
    cat "$record.json"
    rss=$(awk '/Maximum resident set size/ {print $NF}' "$record.resources")
    echo "Peak KiB $rss"
    [[ "$rss" -gt 0 && "$rss" -lt 1258292 ]]
    if [[ $ec != 0 ]]; then
        [[ $ec == 1 ]] && grep -q '"status": "FAIL"' "$record.json" && grep -q 'error_2 = ' "$record.json" || exit "$ec"
        status=1
    fi
done
(cd "$name" && sha256sum *.kmb submission.npz) > "$base/after.sha256"
cmp "$base/before.sha256" "$base/after.sha256"
(cd "$official" && sha256sum --check "$check") > "$base/inputs.after"
cmp "$base/inputs.before" "$base/inputs.after"
exit "$status"
