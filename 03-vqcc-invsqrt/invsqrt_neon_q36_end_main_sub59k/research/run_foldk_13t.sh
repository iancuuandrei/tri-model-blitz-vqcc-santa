#!/usr/bin/env bash
set -e
R=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_end_main_sub59k/research
echo "=== H0 (57 rows, 25b) r=1 ==="
/tmp/sa_rank_gen "$R/foldk_h0_57.cols" 25 1 5.0
echo "=== H1 (56 rows, 25b) r=1 ==="
/tmp/sa_rank_gen "$R/foldk_h1_56.cols" 25 1 5.0
echo "=== H1b (58 rows, 25b) r=1 ==="
/tmp/sa_rank_gen "$R/foldk_h1_58.cols" 25 1 5.0
