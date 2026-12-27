# SPDX-License-Identifier: Apache-2.0
export OUT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJ="$(cd "$OUT/../.." && pwd)"
export ARENA="$(cd "$PROJ/.." && pwd)/00-alphaevolve-arena"
export REPOS=$ARENA/research/sota_repos
export KIT=$REPOS/acceleratorer-vqcc/src/dqi/qv2_m4/kit QT=$REPOS/manwithacat-tools VOODOO=$REPOS/manwithacat-voodoo GC=$REPOS/google-vqcc-compilers/src
export G4=$PROJ/dqi_arena/island_astra_gen4_grand_hybrid G3=$PROJ/dqi_arena/island_astra_gen3_zeroforney
cd "$OUT"
export HOME=$OUT TMPDIR=$OUT/tmp XDG_CACHE_HOME=$OUT/.cache
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=2 POLARS_MAX_THREADS=1 CARGO_BUILD_JOBS=2
export DQI_VENV="${DQI_VENV:-$PROJ/.venv}"
export PATH="$DQI_VENV/bin:$PATH"
export PYTHONPATH=$PROJ/data/official/kickmix:$PROJ/data/official/verifiers
export VER=$PROJ/data/official/verifiers/dqi/verify_submission_dqi.py
export PY=$DQI_VENV/bin/python
export BR=$KIT/repo
export BS=$BR/runs/20261118T033800Z-dqi-block-source
export FIN=$BR/runs/20261119T035200Z-dqi-split-finish
export TOOL=$BR/tools/dqi_pair_v12
mkdir -p tmp
export MPLCONFIGDIR="$OUT/tmp/matplotlib" QHDL_WORK="$OUT/qhdl" QHDL_OUTPUTS="$OUT/receipts" QHDL_OFFICIAL_ROOT="$PROJ/data/official"
export QHDL_ENGINE_PKG="$OUT/engine/local" QHDL_KICKMIX_PYTHON="$PY" KICKMIX_ENGINE_CACHE="$OUT/tmp/engine-cache" KICKMIX_ENGINE_VERIFIERS="$PROJ/data/official/verifiers"
export PYTHONPATH="$PYTHONPATH:$QHDL_ENGINE_PKG:$QT/scripts"
export RAYON_NUM_THREADS=1
mkdir -p "$QHDL_WORK" "$QHDL_OUTPUTS"
