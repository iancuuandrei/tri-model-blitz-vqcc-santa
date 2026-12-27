#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
source environment.sh
name=dqi_gen3_zeroforney
sha256sum "$VER" "$ROOT/data/official/kickmix/kickmix.so" > official_sources.sha256
date -u +%FT%TZ > verification.time
python "$VER" dqi_gen3_zeroforney.kmb --max-workers 4 > official.json 2> official.stderr
date -u +%FT%TZ >> verification.time
cat official.json

