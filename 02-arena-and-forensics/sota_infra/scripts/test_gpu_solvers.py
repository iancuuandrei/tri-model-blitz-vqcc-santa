import time
import torch
import z3
import highspy
import ortools
from ortools.sat.python import cp_model
from pysat.solvers import Cadical195, Glucose42, Minisat22

print(f"PyTorch: {torch.__version__} | CUDA built: {torch.version.cuda} | available: {torch.cuda.is_available()}", flush=True)
if torch.cuda.is_available():
    dev = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU: {dev}, compute_cap={cap}, VRAM={vram:.2f} GiB", flush=True)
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
        print(f"  {dt_name} 4096x4096 matmul: {dt_s*1e3:.2f} ms ({tflops:.2f} TFLOP/s)", flush=True)

s = z3.Solver()
x = z3.BitVec("x", 8)
s.add(x * 3 == 15)
assert s.check() == z3.sat and s.model()[x].as_long() == 5
print(f"Z3: {z3.get_version_string()} OK", flush=True)

m = cp_model.CpModel()
v = m.NewIntVar(0, 10, "v")
m.Maximize(v)
solver = cp_model.CpSolver()
assert solver.Solve(m) == cp_model.OPTIMAL and solver.Value(v) == 10
print(f"OR-Tools: {ortools.__version__} CP-SAT OK", flush=True)

h = highspy.Highs()
h.silent()
print(f"HiGHS: {h.version()} OK", flush=True)

with Cadical195(bootstrap_with=[[1, 2], [-1, 2], [1, -2]]) as cad:
    assert cad.solve() and cad.get_model() == [1, 2]
print("PySAT: CaDiCaL 1.9.5 / Glucose 4.2 / Minisat 2.2 OK", flush=True)
