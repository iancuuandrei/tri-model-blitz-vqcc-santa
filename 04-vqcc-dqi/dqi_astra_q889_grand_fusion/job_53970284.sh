#!/bin/bash
set -euo pipefail
source env.sh
ulimit -v 11010048
export FUSION_WAIT=1
F=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra_q889_grand_fusion/fusion
time python -I -B -u $F/code/component.py --src $F/conf_build --official /mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official --out $F fullnp > fusion/generator.log 2>&1 || { tail -40 fusion/generator.log; exit 1; }
tail -28 fusion/generator.log
