#!/usr/bin/env bash
R=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/dfthcsos_arena/claude_opus55_femoco_brot7_45x/run_wsl.sh
bash $R gpu_run.py fit --init runs/sw1_R40_B48_C48.npz --iters 800000 --minutes 45 --log-every 2000 --history 100 --tag long2_R40_B48_C48
