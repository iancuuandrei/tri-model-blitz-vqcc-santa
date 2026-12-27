#!/bin/bash
# usage: rungen.sh spec n timeout seed solver
cd /mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_fable65_norm_fold_end_q36/tools
P=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
nice -n 10 timeout $(( $3 + 120 )) $P netsat_gen.py $1 $2 $3 $4 $5 > gen_${1%.json}_n$2_s$4_$5.log 2>&1
