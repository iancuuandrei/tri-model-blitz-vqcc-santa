# SPDX-License-Identifier: Apache-2.0
B=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
export PY="$B/.venv/bin/python"
export PYTHONPATH="$B/data/official/kickmix:$B/data/official/verifiers:$B/dqi_arena/claude_opus55_omega_90x"
export VER="$B/data/official/verifiers/dqi/verify_submission_dqi.py"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
