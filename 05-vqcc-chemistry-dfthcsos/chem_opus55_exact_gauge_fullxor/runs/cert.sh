#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Usage (inside WSL, from the project folder): bash runs/cert.sh NAME 'JSON_CHOICES'
# Assemble -> emit fresh KMB -> symbolic full-XOR proof -> negative controls ->
# Google's unmodified dfthcsos verifier on three salts (private tmpfs copy, hashes logged).
set -euo pipefail
name=$1; choices=$2
cd "$(dirname "$0")/../base"
P=${VQ_PYTHON:-$HOME/opus55_venv/bin/python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ROOT=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
export PYTHONPATH="$ROOT/data/official/verifiers:$ROOT/data/official/kickmix:$PWD"
taskset -c ${CPUS:-20} "$P" -u assemble_final.py "../subs/${name}_plans" "$choices"
taskset -c ${CPUS:-20} "$P" -u emit.py "../subs/${name}_plans/factor.npz" "../subs/${name}" "../subs/${name}_plans" > "../subs/${name}.emit.log"
tail -1 "../subs/${name}.emit.log"
taskset -c ${CPUS:-20} "$P" -u negative.py "../subs/${name}" > "../subs/${name}.negative.log"
cat "../subs/${name}.negative.log"
unset PYTHONPATH
VQ_PYTHON="$P" taskset -c ${CPUS:-20} bash fast_verify.sh qualify.py "../subs/${name}" > "../subs/${name}.verify.log" 2>&1
tail -6 "../subs/${name}.verify.log"
