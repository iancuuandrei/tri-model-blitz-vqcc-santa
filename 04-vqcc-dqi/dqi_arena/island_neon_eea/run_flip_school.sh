#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/tri-model-blitz/04-google-quantum-vqcc/dqi_arena/island_neon_eea
/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python - << 'EOF'
from gf2_12_search import gf2_mul_poly, MOD12
with open("gf2_12_school144.txt", "w") as f:
    for i in range(12):
        for j in range(12):
            w = gf2_mul_poly(1 << i, 1 << j, MOD12, 12)
            f.write(f"{1<<i} {1<<j} {w}\n")
EOF
./flip_graph_gf2_12 gf2_12_school144.txt gf2_12_best38.txt 15000000
