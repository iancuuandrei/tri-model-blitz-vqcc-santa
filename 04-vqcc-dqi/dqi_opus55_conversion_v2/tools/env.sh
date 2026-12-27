# SPDX-License-Identifier: Apache-2.0
# Shared environment for dqi_opus55_conversion_v2 tools (WSL).
export PROJ=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
export OUT=$PROJ/sota_strike/dqi_opus55_conversion_v2
export PY=$PROJ/.venv/bin/python
export ENGINE_PKG=$PROJ/sota_strike/dqi_astra_q889_grand_fusion/engine/local
export PYTHONPATH=$PROJ/data/official/kickmix:$PROJ/data/official/verifiers:$ENGINE_PKG
export KICKMIX_ENGINE_VERIFIERS=$PROJ/data/official/verifiers
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MALLOC_ARENA_MAX=2
export SCR=$HOME/opus55_conv_v2
mkdir -p $SCR
