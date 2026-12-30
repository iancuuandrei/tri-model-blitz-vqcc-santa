#!/bin/bash
set -euo pipefail
export V8_CXX_FLAGS=-DV8_LOW_MEMORY_BUILD CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d /tmp/v8smoke.XXXXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
cp -r cold *.py *.cpp inputs.json build_linux_so.sh "$tmp/"
mkdir -p "$tmp/dfthcsos/scoreinfra"
cp dfthcsos/__init__.py "$tmp/dfthcsos/"
cp dfthcsos/scoreinfra/*.py "$tmp/dfthcsos/scoreinfra/"
cd "$tmp"
python3 -B - <<'PY'
import os,subprocess,resource,time
t=time.monotonic()
def cap():resource.setrlimit(resource.RLIMIT_AS,(184*1024**2,)*2)
for command,guard in [(['bash','build_linux_so.sh'],cap),(['/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python','-B','smoke_v8.py'],None)]:
    subprocess.run(command,check=True,preexec_fn=guard)
    print(command[-1],time.monotonic()-t,'elapsed seconds',resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,'peak KiB',flush=True)
PY
