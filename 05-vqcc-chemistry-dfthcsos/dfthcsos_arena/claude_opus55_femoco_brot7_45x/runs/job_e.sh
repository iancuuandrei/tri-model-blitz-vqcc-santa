#!/usr/bin/env bash
R=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/dfthcsos_arena/claude_opus55_femoco_brot7_45x/run_wsl.sh
bash $R gpu_run.py pq2 runs/cont_R65_B60_C30.npz --brot 10 --iters-per-stage 400 --iters-last 800 --tag pq2_10_R65_B60_C30
