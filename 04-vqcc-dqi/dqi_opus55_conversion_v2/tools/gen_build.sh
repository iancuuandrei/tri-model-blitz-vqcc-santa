#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Emit one grand-fusion generator member: gen_build.sh NAME [extra env assignments are inherited]
# Runs prepare.py NAME --early, bootstrap.py NAME, NAME/run.py inside the WSL ext4 build root.
set -euo pipefail
NAME=$1
G=$HOME/opus55_conv_v2/gf_root/04-google-quantum-vqcc/sota_strike/dqi_astra_q889_grand_fusion
cd $G
source env.sh
ulimit -v 11010048
python -B get_engine.py > /dev/null
rm -rf $NAME
python -B prepare.py $NAME --early
python -B bootstrap.py $NAME
if [[ -n "${PATCH_HOOK:-}" ]]; then python -B "$PATCH_HOOK" "$G/$NAME"; fi
time python -uB $NAME/run.py > $NAME/generator.log 2>&1 || { tail -40 $NAME/generator.log; exit 1; }
tail -5 $NAME/generator.log
sha256sum $NAME/full.kmb
