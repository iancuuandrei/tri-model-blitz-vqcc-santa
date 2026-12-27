#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run from the island directory in WSL, with the supplied Google data installed.
set -euo pipefail
source environment.sh
variant=${1:-rotating}
case "$variant" in
  rotating) name=dqi_gen4_grand_hybrid ;;
  fixed) name=dqi_gen4_fixed ;;
  cubic) name=dqi_gen4_cubic ;;
  *) echo 'Expected rotating, fixed or cubic' >&2; exit 2 ;;
esac
out="run-$variant"
mkdir -p "$out"
date --utc --iso-8601=seconds > "$out/times.log"
python -u qualify.py --out "$out" --variant "$variant" > "$out/qualification.log" 2>&1
sha256sum "$VER" "$ROOT"/data/official/kickmix/kickmix.so > "$out/official_sources.sha256"
date --utc --iso-8601=seconds >> "$out/times.log"
"$ROOT/.venv/bin/python" "$VER" "$out/$name.kmb" --max-workers 4 > "$out/official_certificate.log" 2> "$out/official.stderr"
date --utc --iso-8601=seconds >> "$out/times.log"
cat "$out/official_certificate.log"
python build.py --variant "$variant" --check "$out/$name.kmb" --report "$out/rebuild.json" 2>"$out/rebuild.log"
date --utc --iso-8601=seconds >> "$out/times.log"
