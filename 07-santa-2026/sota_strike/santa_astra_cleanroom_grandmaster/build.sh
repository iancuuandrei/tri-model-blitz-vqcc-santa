#!/usr/bin/env bash
# Run in this folder under WSL Ubuntu. Use one compiler at a time.
source ./env.sh
vendor=/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/zikuanqi-santa/vendor
flags=(-std=c++20 -O3 -march=native -pthread -pipe)
for tool in construct clean_anneal bridge; do
    g++ "${flags[@]}" -I"$vendor/slow_cooling" "$tool.cpp" -o "$tool.next" 2>"$tool.rebuild.log"
    mv -- "$tool.next" "$tool"
done
g++ -pipe -std=c++20 -O2 -march=native -pthread -I"$vendor/slow_cooling" -I"$sniper" project.cpp -o project.next 2>project.rebuild.log
mv -- project.next project
cp "$sniper/kernels.cu" "$sniper/kernels_sm_120.cubin" .
"$sniper/santa_sniper" checkgpu 1 1 seed.cases > wsl_gpu_retest.log
