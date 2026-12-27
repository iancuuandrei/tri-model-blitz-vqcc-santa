#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run in Linux / WSL with the competition's unmodified linux-x86_64 runtime.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
PROJ="$(cd ../.. && pwd)"
export VQCC_OFFICIAL="${VQCC_OFFICIAL:-$PROJ/data/official}"
REFS="${VQCC_REFS:-$PROJ/../00-alphaevolve-arena/research/sota_repos}"
PY="${VQCC_PYTHON:-$PROJ/.venv/bin/python}"
VQK="${VQK:-$ROOT/analysis/bin/vqk}"
TOOLS="$REFS/manwithacat-tools/scripts"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export RAYON_NUM_THREADS=3 PYTHONNOUSERSITE=1 QHDL_KICKMIX_PYTHON="$PY" QHDL_OFFICIAL_ROOT="$VQCC_OFFICIAL"
export TMPDIR="$ROOT/tmp" TEMP="$ROOT/tmp" TMP="$ROOT/tmp" XDG_CACHE_HOME="$ROOT/tmp/cache"
mkdir -p "$TMPDIR"
if [[ $(nproc) -gt 3 || ! "${VQCC_PINNED:-}" ]]; then
    # nproc may be affected by OMP_NUM_THREADS. Set affinity explicitly.
    export VQCC_PINNED=1
    cpus=$("$PY" -BS -c 'import os;print(",".join(map(str,sorted(os.sched_getaffinity(0))[:3])))')
    exec taskset -c "$cpus" bash "$ROOT/reproduce.sh" "$@"
fi
job="${1:-reproduction}"
[[ "$job" =~ ^[a-zA-Z0-9_-]+$ && ! -e "$job" ]] || { echo "Use a fresh workspace name" >&2; exit 2; }
unset SSH_AUTH_SOCK SSH_AGENT_PID
test -f research/source_only.tar.gz || test -f research/original.tgz
test -x "$VQK"
test -f "$TOOLS/qhdl_alloutcome.py"
"$PY" -B build.py --workspace "$job"
D="$ROOT/$job/best"
A="$D/analysis"
mkdir -p "$A"
export QHDL_WORK="$A/qhdl" QHDL_OUTPUTS="$A" QHDL_INVSQRT_REF_CACHE="$A/reference.npz"
"$VQK" verify invsqrt "$D/output/invsqrt.kmb" --threads 3 --shots-per-x 1 --indent 2 > "$A/vqk-reduced.json"
"$PY" -IB "$TOOLS/qhdl.py" fdiff --whole -c "$D/v155/invsqrt.kmx" -c2 "$D/output/invsqrt.kmx" > "$A/fdiff.json"
"$PY" -B "$TOOLS/qhdl_alloutcome.py" "$D/v155/invsqrt.kmx" "$D/output/invsqrt.kmx" --out "$A/screen" --json > "$A/alloutcome.json"
grep -q 'EQUIVALENT' "$A/fdiff.json"
"$PY" -B certify.py --workspace "$job/best"
