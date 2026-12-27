#!/usr/bin/env bash
set -e
R=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_end_main_sub59k/research
g++ -O3 -march=native "$R/sa_q1_post.cpp" -o /tmp/sa_q1_post
echo "=== 1. SA Q1 on POST (30b, 63 ones, 10s) ==="
/tmp/sa_q1_post "$R/post_255.cols" 30 10.0
echo "=== 2. SA Q1 on PRE (25b, 63 ones, 10s) ==="
/tmp/sa_q1_post "$R/pre_255.cols" 25 10.0
