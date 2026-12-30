#!/usr/bin/env bash
R=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/dfthcsos_arena/claude_opus55_femoco_brot7_45x/run_wsl.sh
bash $R gpu_run.py shrink runs/cont_R65_B60_C30.npz $1 $2 $3 --rounds 6 --iters-per-round 1000 --iters-final 5000 --tag sh_R$1_B$2_C$3
