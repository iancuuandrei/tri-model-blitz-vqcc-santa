#!/bin/bash
set -euo pipefail
for f in "$@"; do
  echo "$f"
  bash check.sh "$f" > "$f/check.log"
  grep -E "status|score|qubits" "$f/vqk.json" | head -c 360
done