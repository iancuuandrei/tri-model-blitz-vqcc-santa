#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

ENGINE_REPO="/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-kickmix-engine"
TOOLS_REPO="/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools"
OFFICIAL="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official"
VQCC_PY="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python"
INFRA="/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra"

export CARGO_TARGET_DIR="$INFRA/build/kickmix-engine-target"
export CARGO_BUILD_JOBS=4
export UV_CACHE_DIR="$INFRA/cache/uv_kme"
export TMPDIR="$INFRA/tmp"
mkdir -p "$CARGO_TARGET_DIR" "$UV_CACHE_DIR" "$INFRA/wheels" "$INFRA/bin" "$INFRA/tmp"

echo "=== [1/4] Building kickmix-engine wheel with uv build (-j4, D: target) ==="
/usr/bin/time -f "wheel built in %es" uv build --wheel --python "$VQCC_PY" --out-dir "$INFRA/wheels" "$ENGINE_REPO"

WHEEL=$(ls -t "$INFRA/wheels"/kickmix_engine-*.whl | head -n 1)
echo "Built wheel: $WHEEL"

echo "=== [2/4] Installing wheel into 04-google-quantum-vqcc/.venv ==="
uv pip install --python "$VQCC_PY" --reinstall --no-deps "$WHEEL"

echo "=== [3/4] Installing _engine.abi3.so into checkout python/ & linking manwithacat-tools ==="
SO_SRC="$CARGO_TARGET_DIR/release/lib_engine.so"
if [ ! -f "$SO_SRC" ]; then
  SO_SRC=$(find "$CARGO_TARGET_DIR" -maxdepth 3 -name "lib_engine.so" | head -n 1)
fi
cp -f "$SO_SRC" "$ENGINE_REPO/python/kickmix_engine/_engine.abi3.so"
mkdir -p "$TOOLS_REPO/external" "$TOOLS_REPO/data"
ln -sfn "$ENGINE_REPO" "$TOOLS_REPO/external/kickmix-engine"
ln -sfn "$OFFICIAL" "$TOOLS_REPO/data/official_full"

echo "=== [4/4] Building qrom-plan binary (-j4, D: target) ==="
/usr/bin/time -f "qrom-plan built in %es" cargo build --release -j4 --locked -p qrom-plan --manifest-path "$ENGINE_REPO/Cargo.toml"
cp -f "$CARGO_TARGET_DIR/release/qrom-plan" "$INFRA/bin/qrom-plan"
chmod +x "$INFRA/bin/qrom-plan"

echo "=== Verifying kickmix-engine doctor & qhdl doctor ==="
export KICKMIX_ENGINE_VERIFIERS="$OFFICIAL/verifiers"
export KICKMIX_ENGINE_CACHE="$INFRA/cache/kickmix-engine"
export QHDL_OFFICIAL_ROOT="$OFFICIAL"
export QHDL_WORK="$INFRA/work/qhdl"
mkdir -p "$KICKMIX_ENGINE_CACHE" "$QHDL_WORK"

/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/kickmix-engine doctor --json
"$VQCC_PY" "$TOOLS_REPO/scripts/qhdl.py" doctor --all
