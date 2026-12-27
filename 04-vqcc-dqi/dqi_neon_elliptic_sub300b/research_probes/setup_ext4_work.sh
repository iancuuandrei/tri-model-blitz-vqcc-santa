#!/bin/bash
set -euo pipefail
rm -rf /tmp/dqi_neon_work
mkdir -p /tmp/dqi_neon_work
# Fast copy of source files only (no .kmb/.kmx/.log/post_0_8!)
SRC=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra_q889_grand_fusion
cp -r "$SRC"/*.py "$SRC"/*.json "$SRC"/*.sh /tmp/dqi_neon_work/ 2>/dev/null || true
mkdir -p /tmp/dqi_neon_work/fusion
cp -r "$SRC/fusion/code" "$SRC/fusion/conf_build" "$SRC/fusion/fixed_input" "$SRC/fusion/run.py" "$SRC/fusion/input.json" /tmp/dqi_neon_work/fusion/
echo "Copied clean source tree to /tmp/dqi_neon_work in $(du -sh /tmp/dqi_neon_work | cut -f1)"
