#!/usr/bin/env bash
R=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/dfthcsos_arena/claude_opus55_femoco_brot7_45x/run_wsl.sh
bash $R gpu_run.py fit --init runs/init_R65_B60_C30.npz --iters 100000 --minutes 6 --log-every 1000 --tag cont_R65_B60_C30
bash $R gpu_run.py pq runs/cont_R65_B60_C30.npz --brot 7 --iters-per-stage 400 --iters-last 800 --tag pq7_R65_B60_C30
