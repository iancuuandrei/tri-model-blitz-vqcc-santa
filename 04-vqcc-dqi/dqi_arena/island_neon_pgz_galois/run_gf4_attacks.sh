#!/usr/bin/env bash
set -e
cd /mnt/d/tri-model-blitz/04-google-quantum-vqcc/dqi_arena/island_neon_pgz_galois
g++ -O3 -march=native -fopenmp -std=c++20 sym_rank_gf4_13.cpp -o sym_rank_gf4_13
g++ -O3 -march=native -fopenmp -std=c++20 gf4_flip_search.cpp -o gf4_flip_search

echo "=== 1. Sanity test sym_rank_gf4_13 on GF(4^3) R=5 ==="
./sym_rank_gf4_13 --n 3 --R 5 --sec 3 --out found_gf4_3_5.txt
echo "=== 2. Sanity test sym_rank_gf4_13 on GF(4^4) R=8 ==="
./sym_rank_gf4_13 --n 4 --R 8 --sec 5 --out found_gf4_4_8.txt
echo "=== 3. ATTACK GF(4^6) R=13 (=> 39 Toffolis!) via sym_rank_gf4_13 (45s) ==="
./sym_rank_gf4_13 --n 6 --R 13 --seed seed_gf4_ext6_14_00.txt --sec 45 --out found_gf4_6_13.txt

echo "=== 4. ATTACK GF(4^6) 14->13 via gf4_flip_search from all 20 rank-14 seeds (45s) ==="
SEEDS=()
for f in seed_gf4_ext6_14_*.txt; do
    SEEDS+=(--seed "$f")
done
./gf4_flip_search --n 6 --sec 45 --slack 8 "${SEEDS[@]}" --out best_gf4_ext6_13.txt
