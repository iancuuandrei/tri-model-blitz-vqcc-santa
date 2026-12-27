#!/bin/bash
# usage: runsat4.sh L K n timeout seed solver   (compact encoding)
cd /mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_fable65_norm_fold_end_q36/tools
P=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
nice -n 10 timeout $4 $P netsat3.py $1 $2 $3 $5 $6 > sat3_$1_$2_$3_s$5_$6.log 2>&1
