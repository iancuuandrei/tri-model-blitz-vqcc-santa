#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Final audited packaging of the Best-Overall verified configuration (run from Git Bash on Windows).
# Stage 1 (--tasks-to-verify invsqrt dfthcsos): fresh official runs for invsqrt '' and all 3 chem salts.
# Stage 2 (default): reuses every receipt (incl. the auditor's fresh DQI default-salt run) and packs.
cd "$(dirname "$0")/.."
S=D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike
python -B build_and_certify_vqcc_submission.py \
  --invsqrt $S/invsqrt_astra_q35_clean/best/output/invsqrt.kmb \
  --invsqrt-source $S/invsqrt_astra_q35_clean/invsqrt_source_and_evidence.zip \
  --dqi $S/dqi_neon_infotheory_adaptive/wave2/qv2_neon_wave2_q889.kmb \
  --dqi-source $S/dqi_neon_infotheory_adaptive/wave2/source.zip \
  --dfthcsos $S/chem_astra_break_251m_fullxor/winner.zip \
  --dfthcsos-source $S/chem_astra_break_251m_fullxor/source.zip \
  --invsqrt-salts "" 1 astra-2026-12-25 \
  --dqi-salts "" dqi_draw_1 dqi_draw_2 \
  --dfthcsos-salts "" fe76-source-xor-a fe76-source-xor-b \
  --receipt-map receipts/reviewed_builder_receipts.json \
  --reuse-receipts receipts/certify receipts/dqi_wave2_fresh \
  --threads 2 --memmax 6144M --cpus 4,5 \
  --label best_overall "$@"
