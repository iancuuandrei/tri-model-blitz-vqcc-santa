#!/usr/bin/env bash
set -u
echo "=== 04-google-quantum-vqcc/data/official ==="
ls -la /mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official 2>&1 || true
ls -la /mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers 2>&1 || true
ls -la /mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/sample_submission 2>&1 || true
echo "=== DQI & DFTHCSOS circuits on D: ==="
ls -la /mnt/d/tri-model-blitz/04-google-quantum-vqcc/dqi_arena/*.kmb 2>&1 || true
ls -la /mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/*/*.kmb 2>&1 || true
ls -la /mnt/d/tri-model-blitz/04-google-quantum-vqcc/results/circuits/*.kmb 2>&1 || true
echo "=== Check jakedamico-vqcc/kit data references ==="
grep -rn "data/" /mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/kit/ 2>&1 || true
echo "=== Check yeshenyue-santa tools ==="
ls -la /mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/yeshenyue-santa/tools/ 2>&1 || true
