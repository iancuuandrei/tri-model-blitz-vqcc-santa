#!/usr/bin/env bash
# Timed GPU shape sweep (A = 76 + R*B <= 2048 for the PPRM/unary halving).
R=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/dfthcsos_arena/claude_opus55_femoco_brot7_45x/run_wsl.sh
for shape in "40 48 48" "65 30 30" "32 60 48" "24 80 48" "20 96 60"; do
  set -- $shape
  bash $R gpu_run.py fit $1 $2 $3 --iters 200000 --minutes 7 --log-every 1000 --tag sw1_R$1_B$2_C$3
done
