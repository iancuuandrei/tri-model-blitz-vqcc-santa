#!/bin/bash
# usage: runsat.sh L K n timeout seed [solver]
cd /mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_fable65_norm_fold_end_q36/tools
P=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
timeout $(( $4 + 120 )) $P netsat2.py $1 $2 $3 $4 $5 ${6:-cadical153} > sat2_$1_$2_$3_s$5_${6:-cadical153}.log 2>&1
