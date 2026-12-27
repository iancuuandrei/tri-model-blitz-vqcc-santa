#!/usr/bin/env bash
set -e
R=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_end_main_sub59k/research
echo "=== 1. 3-mask cube [k==9] on post (30b, fixed!) ==="
/tmp/find_k9_cube "$R/post_k9_255.cols" 30
echo "=== 2. POST Q2_8 (107 rows, 30b) r=2 ==="
/tmp/sa_rank_gen "$R/post_k8_107.cols" 30 2 10.0
echo "=== 3. POST Q2_8 (107 rows, 30b) r=1 ==="
/tmp/sa_rank_gen "$R/post_k8_107.cols" 30 1 5.0
echo "=== 4. PRE Q2_8 (101 rows, 25b) r=2 ==="
/tmp/sa_rank_gen "$R/pre_k8_101.cols" 25 2 10.0
