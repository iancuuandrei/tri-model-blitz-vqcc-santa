#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run only Google's CLI in this private, hash-checked verification tree.
set -euo pipefail
cd "$(dirname "$0")"
project="${PROJECT:-/mnt/d/tri-model-blitz/04-google-quantum-vqcc}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HOME="$PWD" XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD" CUDA_CACHE_PATH="$PWD/.cuda"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
if [[ $1 != --inner ]]; then
    mkdir -p .verification-ram .cache .cuda receipts
    exec taskset -c 0,1 unshare --user --map-root-user --mount --fork bash verify.sh --inner "$@"
fi
shift
dest="$PWD/.verification-ram"
mount -n -t tmpfs -o size=192m,mode=755 tmpfs "$dest"
while read -r hash path; do
    mkdir -p "$dest/$(dirname "$path")"
    cp "$project/data/official/$path" "$dest/$path"
done < official.sha256
manifest="$PWD/official.sha256"
(cd "$dest" && sha256sum --check "$manifest")
export PYTHONPATH="$dest/kickmix:$dest/verifiers"
ulimit -v 2048000
for name;do
    mkdir -p "receipts/$name"
    (cd "$name" && sha256sum *.kmb submission.npz) > "receipts/$name/before.sha256"
    for salt in cold7-a-5b7cd58f cold7-b-e1e2c36a cold7-c-8e044773; do
        record="receipts/$name/$salt"
        echo "$name $salt $(date -u +%FT%TZ)"
        /usr/bin/time -v -o "$record.resources" "$project/.venv/bin/python" -u "$dest/verifiers/dfthcsos/verify.py" "$PWD/$name" --salt "$salt" 2> "$record.stderr" | tee "$record.stdout"
        cp "$record.stdout" "$record.json"
        rss=$(awk '/Maximum resident set size/ {print $NF}' "$record.resources")
        [[ "$rss" -gt 0 && "$rss" -lt 1258291 ]]
        echo "Peak KiB $rss"
    done
    (cd "$name" && sha256sum *.kmb submission.npz) > "receipts/$name/after.sha256"
    cmp "receipts/$name/before.sha256" "receipts/$name/after.sha256"
done
