#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ulimit -v 475000
here=$PWD
py=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
mkdir cold71
cd cold71
export TMPDIR="$PWD"
"$py" -B -m zipfile -e ../release/source.zip .
"$py" -B -c 'import sys,numpy,zlib; print(sys.version,numpy.__version__,zlib.ZLIB_RUNTIME_VERSION)' >../logs/cold_env.txt
g++ --version >>../logs/cold_env.txt
/usr/bin/time -v -o ../logs/cold_cc.time g++ -std=c++20 -O3 -march=native -fno-strict-aliasing -shared -fPIC -o astra.so kernel.cpp
/usr/bin/time -v -o ../logs/cold_build.time "$py" -B -u build.py >../logs/cold_build.log
"$py" -B compare.py ../release release >../logs/cold_compare.json
/usr/bin/time -v -o ../logs/cold_b63.time "$py" -B -u b63.py >../logs/cold_b63.log
"$py" -B compare.py ../b63 b63 >../logs/cold_compare_b63.json
cat ../logs/cold_compare.json ../logs/cold_compare_b63.json
