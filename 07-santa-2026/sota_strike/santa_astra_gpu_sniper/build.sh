#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p tmp cache wins
export TMPDIR="$PWD/tmp" CUDA_CACHE_PATH="$PWD/cache" OMP_NUM_THREADS=1
export LD_LIBRARY_PATH="$PWD/nvrtc/nvidia/cuda_nvrtc/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
ulimit -c 0
if (( $# )); then
    for pass in "$@"; do
        case "$pass" in
            expanded|extra|pack|walk|repack)
                g++ -pipe -std=c++20 -O3 -march=native -pthread "$pass.cpp" -ldl -o "$pass" ;;
            *) echo "Unknown helper $pass" >&2; exit 2 ;;
        esac
    done
    exit 0
fi
options=(-std=c++20 -O3 -march=native -flto=1 -pthread)
g++ "${options[@]}" -DUSE_CUDA santa_sniper.cpp -o santa_sniper.next -ldl
./santa_sniper.next test | tee test_cpu_final.log
./santa_sniper.next checkgpu | tee test_gpu_final.log
mv -f -- santa_sniper.next santa_sniper
