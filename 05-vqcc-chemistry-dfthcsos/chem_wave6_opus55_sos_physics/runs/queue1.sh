#!/bin/bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_wave6_opus55_sos_physics"
while ps -W | grep -q "p2_prune_e2" ; do sleep 20; done
"D:/tri-model-blitz/00-alphaevolve-arena/sota_infra/win_gpu_venv/Scripts/python.exe" code/p3_cont_floor.py ../chem_neon_qromplan_sub243m/best/submission.npz 16 0 1500 runs/p3_c_9_111_45 > runs/p3_c_9_111_45.out 2>&1
"D:/tri-model-blitz/00-alphaevolve-arena/sota_infra/win_gpu_venv/Scripts/python.exe" code/p3_cont_floor.py ../chem_neon_qromplan_sub243m/best/submission.npz 32 0 1500 runs/p3_c_9_95_45 > runs/p3_c_9_95_45.out 2>&1
