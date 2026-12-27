#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Independent byte-for-byte rebuild in the in-memory subdirectory.
# Receipts are persisted in the parent directory, exclusively inside this island.
set -euo pipefail
island=$(cd "$(dirname "$0")" && pwd)
if [[ "$PWD" != "$island/verify_tmp" ]]; then
    cd "$island"
    source environment.sh
    ulimit -c 0
    export PYTHONFAULTHANDLER=1
    mkdir -p "$island/verify_tmp"
    exec bwrap --unshare-user --die-with-parent --bind / / --dev-bind /dev /dev --proc /proc \
        --tmpfs "$island/verify_tmp" --chdir "$island/verify_tmp" -- bash ../resident.sh
fi
export TMPDIR="$PWD" XDG_CACHE_HOME="$PWD" HOME="$PWD"
name=dqi_gen3_zeroforney
date -u +%FT%TZ > ../resident.time
python ../build.py --out "$name" 2> ../resident.build.log
sha256sum "$name.kmb" > ../resident.sha256
sha256sum -c ../expected.sha256
cp "$name.build.json" ../resident.build.json
sha256sum "$VER" "$ROOT/data/official/kickmix/kickmix.so" > ../official_sources.sha256
date -u +%FT%TZ >> ../resident.time
python "$VER" dqi_gen3_zeroforney.kmb --max-workers 4 > ../resident.official.json 2> ../resident.stderr
date -u +%FT%TZ >> ../resident.time
cp ../resident.official.json ../official.json
cat ../resident.official.json

