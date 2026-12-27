#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build one QV2 converter-window variant from source, run the QV2 post-passes and an engine verification.
#   variant_build.sh NAME WINDOWS TWINDOWS [MAXQ]
# Heavy intermediates live under $HOME/opus55_alg_sub300b_tmp (local ext4; /mnt/d is too slow for GB-sized text);
# results (kmb, reports) are copied back to the strike folder by the caller.
set -euo pipefail
NAME=$1; WIN=$2; TWIN=$3; MAXQ=${4:-889}
D=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_opus55_alg_sub300b
OFF=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
V=$HOME/opus55_alg_sub300b_tmp/var_$NAME
rm -rf "$V"; mkdir -p "$V/code" "$V/out"
cp "$HOME"/opus55_alg_sub300b_tmp/tag/code/*.py "$HOME"/opus55_alg_sub300b_tmp/tag/code/LICENSE "$HOME"/opus55_alg_sub300b_tmp/tag/code/NOTICE "$V/code/"
rm -f "$V/code/component_tag.py"
python3 "$D/tools/make_variant_component.py" "$V/code"
echo "== emit $NAME windows=$WIN twindows=$TWIN maxq=$MAXQ $(date +%T)"
bwrap --unshare-net --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --bind "$V" "$V" --chdir "$V/out" \
  /usr/bin/env -i PATH=/usr/bin:/bin HOME="$V/out" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  VAR_WINDOWS="$WIN" VAR_TWINDOWS="$TWIN" VAR_MAXQ="$MAXQ" \
  "$PY" -I -B "$V/code/component_var.py" --src "$D/qv2_build/build/src" --official "$D/qv2_build/repo/official/2026-10-27" \
  --out "$V/out" fullnp
echo "== postpass $(date +%T)"
OMP_NUM_THREADS=1 "$PY" -I -B "$D/tools/postpass.py" --code "$V/code" --official "$OFF" --full "$V/out/full.kmb" \
  --work "$V/work" --out-kmb "$V/dqi.kmb" --report "$V/postpass_report.json"
rm -f "$V/out/full.kmb"
echo "== engine verify $(date +%T)"
PYTHONPATH="$D/engine_pkg:$OFF/kickmix:$OFF/verifiers" KICKMIX_ENGINE_VERIFIERS="$OFF/verifiers" OMP_NUM_THREADS=1 \
  "$PY" -m kickmix_engine verify dqi "$V/dqi.kmb" --threads 2 > "$V/engine_default.json"
python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print('RESULT', sys.argv[2], d['num_qubits'], d['toffoli_count'], d['value_errors'], d['phase_errors'], d['score'])" "$V/engine_default.json" "$NAME"
echo "== done $(date +%T)"
