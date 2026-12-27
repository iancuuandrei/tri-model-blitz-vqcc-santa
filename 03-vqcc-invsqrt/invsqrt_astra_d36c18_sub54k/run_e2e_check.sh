#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Run only against this directory's release, never the sibling workspace.
set -euo pipefail
cd "$(dirname "$0")/bundle"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ulimit -v 3145728
prj="${VQCC_BASE:-/mnt/d/tri-model-blitz/04-google-quantum-vqcc}"
"$prj/.venv/bin/python" -B build.py
sha256sum --check expected.sha256
bash check.sh output all
