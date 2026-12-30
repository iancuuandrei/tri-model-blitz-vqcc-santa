#!/usr/bin/env bash
R=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/dfthcsos_arena/claude_opus55_femoco_brot7_45x/run_wsl.sh
bash $R gpu_run.py merge runs/cont_R65_B60_C30.npz 5 merged_R13_B300_C150.npz
bash $R gpu_run.py shrink runs/merged_R13_B300_C150.npz 13 150 60 --rounds 6 --iters-per-round 800 --iters-final 4000 --tag sh_R13_B150_C60
