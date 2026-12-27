#!/bin/bash
# usage: launch.sh LOG "ENV1=a ENV2=b" script.py args...
W="D:\\tri-model-blitz\\04-google-quantum-vqcc\\sota_strike\\chem_wave7_opus55_green_rawfcidump"
PYW="D:\\tri-model-blitz\\00-alphaevolve-arena\\sota_infra\\win_gpu_venv\\Scripts\\python.exe"
LOG="$1"; shift; ENVS="$1"; shift
CMD=""
for kv in $ENVS; do CMD="$CMD set $kv&&"; done
CMD="$CMD set OMP_NUM_THREADS=2&& set MKL_NUM_THREADS=2&& set OPENBLAS_NUM_THREADS=2&& \"$PYW\" -u $*"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$W\\scratch\\launch.ps1" -Cwd "$W" -Log "$W\\$LOG" -Cmd "$CMD"
