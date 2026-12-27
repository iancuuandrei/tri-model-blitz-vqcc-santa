# Source from WSL: environment for the Q35 pebble/LP strike (threads capped at 3)
export P=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
export W=$P/sota_strike/invsqrt_opus55_q35_pebble_lp
export S=/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos
export T=$S/manwithacat-tools
export PY=$P/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=3 OMP_THREAD_LIMIT=3
export QHDL_WORK=$W/analysis/qhdl QHDL_OUTPUTS=$W/analysis QHDL_OFFICIAL_ROOT=$P/data/official QHDL_KICKMIX_PYTHON=$PY QHDL_ROOT=$T
export PYTHONPATH=$P/data/official/kickmix:$P/data/official/verifiers
export Q=$T/scripts/qhdl.py
export V=$P/data/official/verifiers/invsqrt/verify_submission_invsqrt.py
