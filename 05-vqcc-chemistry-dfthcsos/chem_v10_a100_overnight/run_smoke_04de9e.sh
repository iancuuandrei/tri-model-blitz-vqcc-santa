#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v10_a100_overnight
python3 -B -u job_04de9e_v10_a100_direct_cont_reverse_bank98_sub238m.py \
  --smoke --cpu \
  --engine /mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v9_113_brot6_jointgroup_and_colab/colab_v9_sub200m \
  --official /mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers \
  --out /mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v10_a100_overnight/_smoke_04de9e
