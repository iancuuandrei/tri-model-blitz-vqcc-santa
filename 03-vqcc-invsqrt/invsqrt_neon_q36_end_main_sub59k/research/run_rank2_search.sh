#!/usr/bin/env bash
set -e
R=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_end_main_sub59k/research
g++ -O3 -march=native "$R/sa_post_rank_cpp.cpp" -o /tmp/sa_post_rank
g++ -O3 -march=native "$R/search_q1_deep.cpp" -o /tmp/search_q1_deep
echo "=== 1. PRE H1 (102 rows, 25 vars) r=2 ==="
/tmp/sa_post_rank "$R/pre_h1_102.cols" 2 10.0
echo "=== 2. POST_CUR (131 rows, 30 vars) r=2 ==="
/tmp/sa_post_rank "$R/post_cur_131.cols" 2 10.0
echo "=== 3. Deep POST_Q1 search (30 vars, 63 ones, 10s) ==="
/tmp/search_q1_deep "$R/post_255.cols" 30 10.0
echo "=== 4. Deep PRE_Q1 search (25 vars, 63 ones, 10s) ==="
/tmp/search_q1_deep "$R/pre_255.cols" 25 10.0
