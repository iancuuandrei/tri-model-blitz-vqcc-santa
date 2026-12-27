#!/bin/bash
# build gen2 into <out> and run the all-x vqk screen: tools/qv2.sh <out>
set -e
W=/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_wave6_opus55_q36_fusion
PY=/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/win_gpu_venv/Scripts/python.exe
out=${1:-out}
cd $W/gen2
$PY -B build.py --folder $out ${2:-} 2>&1 | grep -v "one product after" | tail -6
timeout 600 wsl.exe -e bash -c "cd /mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_wave6_opus55_q36_fusion/gen2 && /mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/vqk verify invsqrt $out/invsqrt.kmx --shots-per-x 1 --threads 2 > $out/vqk.json 2>&1; grep -E '\"status\"|\"score\"|toffoli_count|num_qubits|failed_shots|min_margin|worst_error|\"error\"' $out/vqk.json | head -12" 2>&1 | tr -d '\000' | grep -v bogus
