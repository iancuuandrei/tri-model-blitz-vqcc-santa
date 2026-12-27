# SPDX-License-Identifier: Apache-2.0
# Source from Bash in this directory.
export ROOT="$(cd ../.. && pwd)"
export PATH="$ROOT/.venv/bin:$PATH"
export PYTHONPATH="$ROOT/data/official/kickmix:$ROOT/data/official/verifiers"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$PWD" XDG_CACHE_HOME="$PWD/.cache" HOME="$PWD"
export VER="$ROOT/data/official/verifiers/dqi/verify_submission_dqi.py"
