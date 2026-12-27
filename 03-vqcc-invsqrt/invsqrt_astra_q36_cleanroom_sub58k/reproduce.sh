#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p tmp analysis
export VQCC_BASE="${VQCC_BASE:-/mnt/d/tri-model-blitz/04-google-quantum-vqcc}"
export VQCC_REFS="${VQCC_REFS:-$(dirname "$VQCC_BASE")/00-alphaevolve-arena/research/sota_repos}"
export T="$VQCC_REFS/manwithacat-tools" QHDL_SCRIPTS="$VQCC_REFS/manwithacat-tools/scripts"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/tmp" TMP="$PWD/tmp" TEMP="$PWD/tmp" QHDL_WORK="$PWD/tmp/qhdl" QHDL_INVSQRT_REF_CACHE="$PWD/tmp/reference.npz"
ulimit -v 10485760
py="$VQCC_BASE/.venv/bin/python"
cores="$("$py" -B -c 'import os;print(",".join(map(str,sorted(os.sched_getaffinity(0))[:3])))')"
taskset -pc "$cores" "$$" >/dev/null
export THREADS="$("$py" -B -c 'import os;print(len(os.sched_getaffinity(0)))')"
official=0
refit=0
for arg in "$@"; do
    case "$arg" in
      --official) official=1 ;;
      --refit) refit=1 ;;
      *) echo "Unexpected option $arg" >&2; exit 2 ;;
    esac
done
if ((refit)); then
    "$py" -B angles.py
    "$py" -B tune.py
fi
"$py" -B build.py
"$py" -B build.py --folder rebuild --skip-sample
"$py" -B narrow35.py q35b
"$py" -B narrow35.py q35rebuild
for f in output q35b; do
    bash check.sh "$f" all
    "$py" -B branches.py "$f/invsqrt.kmx"
done
bash check.sh rebuild
bash check.sh q35rebuild
cmp output/invsqrt.kmx rebuild/invsqrt.kmx
cmp output/invsqrt.kmb rebuild/invsqrt.kmb
cmp q35b/invsqrt.kmx q35rebuild/invsqrt.kmx
cmp q35b/invsqrt.kmb q35rebuild/invsqrt.kmb
sha256sum --check expected.sha256
"$py" -B audit.py
"$py" -B match_widths.py
"$py" -B certificate.py
if ((official)); then
    "$py" -B -u certify.py
    "$py" -B -u certify.py --q35
    "$py" -B receipts.py --official
else
    "$py" -B receipts.py
fi
