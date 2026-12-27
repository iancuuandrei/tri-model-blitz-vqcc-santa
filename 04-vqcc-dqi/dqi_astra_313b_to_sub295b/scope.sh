#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail
cd "$(dirname "$0")"
ulimit -Sv 10485760
cores="$(/usr/bin/python3 -B -c 'import os;print(",".join(map(str,sorted(os.sched_getaffinity(0))[:3])))')"
taskset -pc "$cores" $$ >/dev/null
source ./env.sh
export BASE="$OUT/../dqi_astra_google_tools_hybrid" NEON="$OUT/../dqi_neon_clean_q890" GF="$OUT/../gf2_rank_forge_neon" BIL="$OUT/../dqi_astra_bilinear_rank" 
export QHDL_ENGINE_PKG=$DQI_VENV/lib/python3.13/site-packages
export PYTHONPATH=$PROJ/data/official/kickmix:$PROJ/data/official/verifiers:$QT/scripts
export PYTHONUNBUFFERED=1
if [ "$#" -gt 0 ]; then exec "$@"; else exec bash; fi
