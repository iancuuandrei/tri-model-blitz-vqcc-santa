# Source from this directory in WSL. Keep all generated data here.
set -eu
mkdir -p tmp results seeds
export HOME="$PWD/tmp" TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/tmp"
export UV_CACHE_DIR="$PWD/tmp/uv" UV_CONCURRENT_DOWNLOADS=1 UV_CONCURRENT_INSTALLS=1 UV_CONCURRENT_BUILDS=1 RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD/../../data/official/kickmix:$PWD/tmp/deps:$PWD"
py=../../.venv/bin/python
