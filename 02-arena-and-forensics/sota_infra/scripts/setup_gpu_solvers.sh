#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

INFRA="/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra"
VQCC_PY="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python"
GPU_VENV="$INFRA/gpu_venv"
export UV_CACHE_DIR="$INFRA/cache/uv"
export UV_CONCURRENT_INSTALLS=1
export TMPDIR="$INFRA/tmp"
mkdir -p "$UV_CACHE_DIR" "$TMPDIR"

echo "=== [1/3] Creating clean dedicated D: GPU + Solvers venv ($GPU_VENV) ==="
uv venv --python 3.13 "$GPU_VENV"

echo "=== Installing PyTorch CUDA 13 (Blackwell sm_120) + Z3 + OR-Tools + HiGHS + PySAT (offline from D: cache) ==="
uv pip install --offline --python "$GPU_VENV/bin/python" \
  --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match \
  torch numpy scipy z3-solver ortools highspy python-sat

echo "=== [2/3] Safe additive solver check for 04-google-quantum-vqcc/.venv (zero downgrades, offline) ==="
# Check z3-solver, highspy, python-sat (all wheel-only, no numpy/protobuf conflicts)
uv pip install --offline --python "$VQCC_PY" --dry-run z3-solver highspy python-sat 2>&1 | tee "$INFRA/tmp/vqcc_dryrun.txt"
if grep -qE "Uninstalled|Downgraded|^- " "$INFRA/tmp/vqcc_dryrun.txt"; then
  echo "SKIPPING vqcc venv solver install to avoid modifying existing packages!"
else
  uv pip install --offline --python "$VQCC_PY" z3-solver highspy python-sat
fi

echo "=== [3/3] Smoke-testing RTX 5050 CUDA + Solvers ==="
"$GPU_VENV/bin/python" - << 'PYEOF'
import time, torch, z3, highspy, ortools
from ortools.sat.python import cp_model
from pysat.solvers import Cadical195, Glucose42, Minisat22

print("PyTorch:", torch.__version__, "| CUDA built:", torch.version.cuda, "| available:", torch.cuda.is_available())
if torch.cuda.is_available():
    dev = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU: {dev}, compute_cap={cap}, VRAM={vram:.2f} GiB")
    for dt_name, dt in [("fp32", torch.float32), ("bf16", torch.bfloat16), ("fp16", torch.float16)]:
        a = torch.randn(4096, 4096, device="cuda", dtype=dt)
        b = torch.randn(4096, 4096, device="cuda", dtype=dt)
        _ = a @ b
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            c = a @ b
        torch.cuda.synchronize()
        dt_s = (time.perf_counter() - t0) / 5.0
        tflops = (2 * 4096**3) / dt_s / 1e12
        print(f"  {dt_name} 4096x4096 matmul: {dt_s*1e3:.2f} ms ({tflops:.2f} TFLOP/s)")

s = z3.Solver()
x = z3.BitVec("x", 8)
s.add(x * 3 == 15)
assert s.check() == z3.sat and s.model()[x].as_long() == 5
print("Z3:", z3.get_version_string(), "OK")

m = cp_model.CpModel()
v = m.NewIntVar(0, 10, "v")
m.Maximize(v)
solver = cp_model.CpSolver()
assert solver.Solve(m) == cp_model.OPTIMAL and solver.Value(v) == 10
print("OR-Tools:", ortools.__version__, "CP-SAT OK")

h = highspy.Highs()
h.silent()
print("HiGHS:", h.version(), "OK")

with Cadical195(bootstrap_with=[[1, 2], [-1, 2], [1, -2]]) as cad:
    assert cad.solve() and cad.get_model() == [1, 2]
print("PySAT CaDiCaL 1.9.5 / Glucose 4.2 / Minisat 2.2 OK")
PYEOF
