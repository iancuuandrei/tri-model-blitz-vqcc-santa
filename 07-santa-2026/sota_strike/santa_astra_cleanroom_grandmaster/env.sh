set -euo pipefail
ulimit -c 0
export TMPDIR="$PWD/tmp" CUDA_CACHE_PATH="$PWD/cache" TEMP="$PWD/tmp" TMP="$PWD/tmp" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 SNIPER_WORKERS=1
mkdir -p tmp cache wins
b=/mnt/d/tri-model-blitz/03-santa-2026-elf-calc
bin=/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin
sniper="$b/sota_strike/santa_astra_gpu_sniper"
reg="$b/sota_strike/santa_astra_regaware_triwalk"
export LD_LIBRARY_PATH="$sniper/nvrtc/nvidia/cuda_nvrtc/lib:/usr/lib/wsl/lib"
function cool_pass {
  local jobs=$1 name=$2 secs=$3 threads=$4 cfg=$5
  [ "$threads" -le 3 ] && [ ! -e "$name.raw" ] || return 1
  "$bin/gcg" --best "$b/official_arena/sub_official_superfusion_v8.csv" --puzzles "$b/data/official/puzzles.csv" --jobs "$jobs" --cfg "$cfg" --threads "$threads" --secs "$secs" --cyc "$secs" --repair 0 --cpu 1 --out "$name.raw" >"$name.log" 2>&1
}
