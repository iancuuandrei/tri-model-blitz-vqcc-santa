#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/tri-model-blitz/04-google-quantum-vqcc/dqi_arena/island_neon_eea
/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python - << 'EOF'
from gf2_12_search import build_gf2_12_via_gf8_4_rank42
U, V, W = build_gf2_12_via_gf8_4_rank42()
with open("gf2_12_init42.txt", "w") as f:
    for r in range(U.shape[0]):
        u = sum(int(U[r, i]) << i for i in range(12))
        v = sum(int(V[r, j]) << j for j in range(12))
        w = sum(int(W[k, r]) << k for k in range(12))
        f.write(f"{u} {v} {w}\n")
EOF
g++ -O3 -std=c++20 flip_graph_gf2_12.cpp -o flip_graph_gf2_12
./flip_graph_gf2_12 gf2_12_init42.txt gf2_12_best.txt 12000000
