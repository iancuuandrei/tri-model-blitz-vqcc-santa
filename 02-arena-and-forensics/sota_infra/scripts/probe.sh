#!/usr/bin/env bash
set -u
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

echo "=== VQCC VENV ==="
uv pip list --python /mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python 2>&1 || true

echo "=== QUALTRAN KICKMIX ==="
ls -la /mnt/d/tri-model-blitz/04-google-quantum-vqcc/third_party/Qualtran/kickmix/src/kickmix/sim/sim.h 2>&1 || true
git -C /mnt/d/tri-model-blitz/04-google-quantum-vqcc/third_party/Qualtran log -1 --oneline 2>&1 || true

echo "=== VQCC DATA & VERIFIERS ==="
ls -la /mnt/d/tri-model-blitz/04-google-quantum-vqcc/data 2>&1 || true
ls -la /mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/verifiers 2>&1 || true
ls -la /mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official_full 2>&1 || true

echo "=== ELF-CALC ==="
ls -la /mnt/d/tri-model-blitz/03-santa-2026-elf-calc/target/release/elf-calc* 2>&1 || true

echo "=== ZIKUANQI ==="
ls -la /mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/zikuanqi-santa/ 2>&1 || true
ls -la /mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/zikuanqi-santa/vendor/ 2>&1 || true
ls -la /mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/zikuanqi-santa/vendor/*/ 2>&1 || true

echo "=== YESHENYUE ==="
ls -la /mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/yeshenyue-santa/src/ 2>&1 || true
ls -la /mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/yeshenyue-santa/data/ 2>&1 || true

echo "=== KMB CIRCUITS ==="
ls -la /mnt/d/tri-model-blitz/04-google-quantum-vqcc/competitors/*/circuits/*.kmb 2>&1 || true
ls -la /mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/sample_submission* 2>&1 || true
