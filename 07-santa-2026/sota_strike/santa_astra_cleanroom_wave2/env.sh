set -euo pipefail
ulimit -c 0
export TMPDIR="$PWD/tmp" CUDA_CACHE_PATH="$PWD/cache" TEMP="$PWD/tmp" TMP="$PWD/tmp" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 SNIPER_WORKERS=1
mkdir -p tmp cache
b=/mnt/d/tri-model-blitz/03-santa-2026-elf-calc
bin=/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin
src=/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/zikuanqi-santa/vendor/slow_cooling
sniper="$b/sota_strike/santa_astra_gpu_sniper"
g="$b/sota_strike/santa_astra_cleanroom_grandmaster"
export LD_LIBRARY_PATH="$sniper/nvrtc/nvidia/cuda_nvrtc/lib:/usr/lib/wsl/lib"
function deep_run {
  local jobs=$1 name=$2 secs=$3 cfg=$4 rb=$5
  [ ! -e "$name.raw" ] || return 1
  "$bin/gcg" --best "$g/submission_cleanroom_astra.csv" --puzzles "$b/data/official/puzzles.csv" --jobs "$jobs" --cfg "$src/$cfg.cfg" --threads 1 --secs "$secs" --cyc "$secs" --repair 3 --cpu 1 --rb "$rb" --trace "$name.trace" --out "$name.raw" >"$name.log" 2>&1
}
