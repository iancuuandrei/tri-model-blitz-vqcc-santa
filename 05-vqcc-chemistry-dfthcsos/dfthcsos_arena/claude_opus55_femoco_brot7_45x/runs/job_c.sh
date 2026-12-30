#!/usr/bin/env bash
R=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/dfthcsos_arena/claude_opus55_femoco_brot7_45x/run_wsl.sh
bash $R gpu_run.py pq runs/cont_R65_B60_C30.npz --brot 10 --fracs 0.5,0.75,0.875,0.94,0.97,0.985,0.993,0.997,1.0 --iters-per-stage 300 --iters-last 600 --tag pq10_R65_B60_C30
