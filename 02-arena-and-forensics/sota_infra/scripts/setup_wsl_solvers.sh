#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

INFRA="/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra"
VQCC_PY="/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python"
SOLVER_VENV="$INFRA/wsl_solver_venv"
export UV_CACHE_DIR="$INFRA/cache/uv"
export UV_CONCURRENT_INSTALLS=4
export TMPDIR="$INFRA/tmp"

echo "=== [1/3] Safe additive SAT/SMT/MIP install into 04-google-quantum-vqcc/.venv ==="
uv pip install --offline --python "$VQCC_PY" --dry-run z3-solver highspy python-sat 2>&1 | tee "$INFRA/tmp/vqcc_dryrun.txt"
if grep -qE "Uninstalled|Downgraded|^- " "$INFRA/tmp/vqcc_dryrun.txt"; then
  echo "SKIPPING vqcc venv install to avoid modifying existing packages!"
else
  uv pip install --offline --python "$VQCC_PY" z3-solver highspy python-sat
fi

echo "=== [2/3] Creating lightweight WSL2 solver venv ($SOLVER_VENV) with Z3 + OR-Tools + HiGHS + PySAT ==="
uv venv --python 3.13 "$SOLVER_VENV"
uv pip install --offline --python "$SOLVER_VENV/bin/python" z3-solver ortools highspy python-sat numpy scipy

echo "=== [3/3] Smoke-testing WSL2 solvers (both venvs) ==="
"$VQCC_PY" - << 'PYEOF'
import z3, highspy, kickmix, kickmix_engine
from pysat.solvers import Cadical195
s = z3.Solver(); x = z3.BitVec("x", 8); s.add(x * 3 == 15); assert s.check() == z3.sat
with Cadical195(bootstrap_with=[[1, 2], [-1, 2], [1, -2]]) as cad: assert cad.solve() and cad.get_model() == [1, 2]
print("VQCC .venv OK: kickmix", kickmix.__version__, "| kickmix_engine", kickmix_engine.__version__, "| z3", z3.get_version_string(), "| HiGHS", highspy.Highs().version(), "| PySAT CaDiCaL 1.9.5")
PYEOF

"$SOLVER_VENV/bin/python" - << 'PYEOF'
import z3, highspy, ortools
from ortools.sat.python import cp_model
from pysat.solvers import Cadical195
m = cp_model.CpModel(); v = m.NewIntVar(0, 10, "v"); m.Maximize(v)
sol = cp_model.CpSolver(); assert sol.Solve(m) == cp_model.OPTIMAL and sol.Value(v) == 10
print("WSL solver_venv OK: z3", z3.get_version_string(), "| ortools", ortools.__version__, "| HiGHS", highspy.Highs().version(), "| PySAT CaDiCaL 1.9.5")
PYEOF
