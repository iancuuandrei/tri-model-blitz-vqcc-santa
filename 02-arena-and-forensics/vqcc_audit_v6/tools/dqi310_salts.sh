#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Pre-registered official salts for the 310.896B DQI circuit (see ../PREREGISTRATION.md).
set -u
A=/mnt/d/tri-model-blitz/00-alphaevolve-arena/vqcc_audit_v6
KMB=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_elliptic_sub300b/v1_certified_310.896b/dqi_wave3_v1_q889.kmb
R=$A/receipts/dqi_310896
export VQCC_MEMMAX=${VQCC_MEMMAX:-6144M}   # 3584M OOM-killed in the verifier's final circuit.reaction_depth() call (see oom_attempt_3p5gib/)
mkdir -p $R
for pair in "default:" "fusion-proof-A:fusion-proof-A" "fusion-proof-B:fusion-proof-B" "vqcc-audit-v6-A:vqcc-audit-v6-A" "vqcc-audit-v6-B:vqcc-audit-v6-B"; do
  label=${pair%%:*}; salt=${pair#*:}
  if [[ -s $R/official_$label.json ]] && grep -q '"status"' $R/official_$label.json; then echo "skip $label"; continue; fi
  echo "=== $(date -Is) start $label salt='$salt'"
  bash $A/tools/run_official.sh dqi "$KMB" "$salt" $R/official_$label.json 2,3
  echo "=== $(date -Is) done $label rc=$?"
  python3 -c "import json,sys;d=json.load(open('$R/official_$label.json'));print({k:d.get(k) for k in ('status','score','value_errors','phase_errors','toffoli_count','num_qubits','circuit_sha256')})" || true
done
