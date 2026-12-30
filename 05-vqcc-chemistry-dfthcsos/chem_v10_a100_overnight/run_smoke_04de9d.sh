#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v10_a100_overnight
rm -rf smoke_04de9d
python3 -B job_04de9d_v10_a100_super_bank98_lm_absorb_sub238m.py \
  --smoke --cpu \
  --engine /mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v9_113_brot6_jointgroup_and_colab/colab_v9_sub200m \
  --official /mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers \
  --out /mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_v10_a100_overnight/smoke_04de9d \
  --shapes 12_111_35 \
  --arms K3_3free_8L13m18_1L12,K4_4free_8L13m18