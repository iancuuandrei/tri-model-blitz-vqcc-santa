#!/usr/bin/env bash
set -e
R=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_end_main_sub59k/research
g++ -O3 -march=native "$R/find_k9_cube.cpp" -o /tmp/find_k9_cube
echo "=== 1. 3-mask cube [k==9] on post (30b) ==="
/tmp/find_k9_cube "$R/post_k9_255.cols" 30
echo "=== 2. 3-mask cube [k==9] on pre (25b) ==="
/tmp/find_k9_cube "$R/pre_k9_255.cols" 25
echo "=== 3. Q1_8 search on post (30b, 51 ones, 8s) ==="
/tmp/search_q1_deep "$R/post_k8_255.cols" 30 8.0
echo "=== 4. Q1_8 search on pre (25b, 51 ones, 8s) ==="
/tmp/search_q1_deep "$R/pre_k8_255.cols" 25 8.0
