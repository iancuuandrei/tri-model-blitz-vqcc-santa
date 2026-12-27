#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
if [[ -z "${PROJECT:-}" || ! -d "${PROJECT:-}/data/official" ]]; then
    # Set PROJECT explicitly on a different installation.
    export PROJECT=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
fi
source env.sh
ulimit -v 2883584
"$VQ_PYTHON" -u emit.py "$@"
"$VQ_PYTHON" -u dump_kmb.py "$2"
