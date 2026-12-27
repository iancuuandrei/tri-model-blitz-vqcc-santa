#!/usr/bin/env bash
set -euo pipefail
WORK=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m
ENC=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_encoded_fullxor_sub243m
BASE=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_fullxor_sub3200
JAKE=/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc

mkdir -p "$WORK/src" "$WORK/bin"

# 1. Compile pi_onebody_sa
g++ -std=c++20 -O3 -march=native "$WORK/pi_onebody_sa.cc" -o "$WORK/bin/pi_onebody_sa"
echo "Built $WORK/bin/pi_onebody_sa"

# 2. Copy clean Apache-2.0 source modules & compile .so libs into $WORK/src
for f in group.py synth.py reduced.py window.py emit.py negative.py; do
    cp "$BASE/$f" "$WORK/src/$f"
done
for f in holes.py lastblock.py steer.py retime.py exacttail.py rejoin.py cuts.cc tower.cc exacttail.cc meet.cc; do
    cp "$ENC/$f" "$WORK/src/$f"
done
cp "$BASE/parity.cc" "$WORK/src/parity.cc"
for m in cuts exacttail meet; do
    g++ -std=c++20 -O3 -march=native -fPIC -shared "$WORK/src/$m.cc" -o "$WORK/src/$m.so"
done
g++ -std=c++20 -O3 -march=native -fPIC -shared "$WORK/src/tower.cc" -o "$WORK/src/tower.so"
g++ -std=c++20 -O3 -march=native -fPIC -shared -I"$JAKE" "$WORK/src/parity.cc" -o "$WORK/src/parity.so"
echo "Built all .so libs in $WORK/src/"

# 3. Quick piggy_price probe on guarded.npz k=13 (r=23)
PY=/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python
"$PY" -c "import numpy as np; np.save('$WORK/tmp_guarded_words.npy', np.load('$BASE/guarded.npz')['angle_words'].astype(np.uint8))"
echo "=== piggy_price k=13 (r=23) P=6,11 ==="
"$WORK/bin/gen_dfthcsos_piggy_price" "$WORK/tmp_guarded_words.npy" --k 13 --P 6,11 --b 6,7,8 --stage2 --s0 52 --helpers 3,3 --merged 10,10 --seed 1
echo "=== piggy_price k=13 (r=23) P=6,7,15 ==="
"$WORK/bin/gen_dfthcsos_piggy_price" "$WORK/tmp_guarded_words.npy" --k 13 --P 6,7,15 --b 6,7,8 --stage2 --s0 52 --helpers 3,3,3 --merged 10,10,10 --seed 1
