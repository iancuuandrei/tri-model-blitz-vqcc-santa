"""Fast exact Toffoli & width profile of finish_map (fwalk, final_cells, direct_cross, centre_fused, etc.) in ~20s!"""
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

PROJ = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc")
OUT = PROJ / "sota_strike/dqi_neon_infotheory_adaptive"
WORK = Path("/tmp/dqi_neon_m4/build")
CODE = WORK / "code"
ROOT = WORK / "conf_build/dqi_source/src"

sys.path[:0] = [
    str(CODE),
    str(ROOT / "controller_work/after_v3/integration_v7"),
    str(PROJ / "data/official/kickmix"),
    str(PROJ / "data/official/verifiers"),
]
os.chdir(ROOT)
import kickmix as km

# Load component setup cleanly (already patched in WORK/code)
comp_src = (CODE / "component.py").read_text()
setup_part = comp_src.split("import kickmix as km\nb = km.CircuitBuilder()")[0]
setup_part = setup_part.replace("shutil.rmtree(BUILD, ignore_errors=True); BUILD.mkdir()", "pass")
setup_part = setup_part.replace("with zipfile.ZipFile(a.src / 'dqi_source_zip') as z:\n    z.extractall(BUILD)", "pass")
setup_part = setup_part.replace("shutil.copy(a.official / 'kickmix' / 'kickmix.so', OFF / 'kickmix.so')", "pass")
setup_part = setup_part.replace("shutil.copy(a.official / 'verifiers' / 'dqi' / 'verify_submission_dqi.py', VDIR / 'verify_submission_dqi.py')", "pass")
import re
setup_part = re.sub(r"symmetric_debts\.fix\([^\n]*\)", "pass", setup_part)
setup_part = re.sub(r"terminal_guard\.patch\([^\n]*\)", "pass", setup_part)
setup_part = re.sub(r"ripple_mask_handoff\.patch\([^\n]*\)", "pass", setup_part)

sys.argv = [
    str(CODE / "component.py"),
    "--src", str(WORK / "src"),
    "--official", str(Path("/tmp/dqi_neon_m4/repo/official/2026-10-27")),
    "--out", str(WORK),
    "fullnp",
]
ns = {"__file__": str(CODE / "component.py"), "__name__": "__main__"}
exec(compile(setup_part, str(CODE / "component.py"), "exec"), ns)

V7 = ns["V7"]
import fusion_hook
# Restore raw phase_inverse_twelve_polynomial (bypass full-decoder qubit-ID handoff assertion for standalone finish_map test)
import phase_inverse12 as _PI12
import atexit as _atexit
_atexit._clear()
if hasattr(_PI12, "_orig_phase12"):
    _PI12.phase_inverse_twelve_polynomial = _PI12._orig_phase12
else:
    # Reload fresh phase_inverse12 function
    import importlib
    import nested_norm_inverse as _NNI
    importlib.reload(_PI12)
    importlib.reload(_NNI)
    V7.P.Arithmetic.Phase12.phase_inverse_twelve_polynomial = _PI12.phase_inverse_twelve_polynomial
    V7.P.Arithmetic.Prior.inverse_twelve_deferred = _NNI.inverse_twelve_deferred

# Build finish_map standalone with 865 occupied qubits (EXACT full decoder environment!)
run_fm, Mpub = fusion_hook.make_finish_map(V7)
gl = run_fm.__globals__

# Exact Toffoli counter using real km.CircuitBuilder (check which methods take quantum args!)
class ExactCounter:
    def __init__(self, inner):
        self._b = inner
        self.toff = 0
        self.peak = 0
        self._stack = []
    def _is_q(self, x):
        return isinstance(x, km.q) or (isinstance(x, (km.array, list, tuple)) and len(x) > 0 and isinstance(x[0], km.q))
    def _vlen(self, *args):
        n = 1
        for a in args:
            if hasattr(a, "__len__") and not isinstance(a, (str, bytes)):
                if len(a) > n: n = len(a)
        return n
    def alloc_qubits(self, n):
        r = self._b.alloc_qubits(n)
        cur = self._b.num_allocated_qubits
        if cur > self.peak: self.peak = cur
        for fr in self._stack:
            if cur > fr[0]: fr[0] = cur
        return r
    def ccx(self, *args, **kw):
        # Quantum CCX only if all 3 operands are quantum! (ccx(q, b, q) is classical-controlled CX = 0 T!)
        if len(args) >= 3 and self._is_q(args[0]) and self._is_q(args[1]) and self._is_q(args[2]):
            self.toff += self._vlen(*args[:3])
        return self._b.ccx(*args, **kw)
    def ccz(self, *args, **kw):
        if len(args) >= 3 and self._is_q(args[0]) and self._is_q(args[1]) and self._is_q(args[2]):
            self.toff += self._vlen(*args[:3])
        return self._b.ccz(*args, **kw)
    def cswap(self, *args, **kw):
        if len(args) >= 3 and self._is_q(args[0]) and self._is_q(args[1]) and self._is_q(args[2]):
            self.toff += self._vlen(*args[:3])
        return self._b.cswap(*args, **kw)
    def init_and(self, *args, **kw):
        self.toff += self._vlen(*args[:3])
        return self._b.init_and(*args, **kw)
    def __getattr__(self, nm):
        return getattr(self._b, nm)

stats = defaultdict(lambda: {"calls": 0, "toff": 0, "entry_min": 9999, "entry_max": 0, "peak_max": 0})
pb = ExactCounter(km.CircuitBuilder())
pb.set_max_qubits(890)

def wdict(d, key, label):
    orig = d[key]
    def wrapped(*args, **kw):
        t0 = pb.toff
        eq = pb.num_allocated_qubits
        fr = [eq]
        pb._stack.append(fr)
        try:
            return orig(*args, **kw)
        finally:
            pb._stack.pop()
            st = stats[label]
            st["calls"] += 1
            st["toff"] += pb.toff - t0
            st["entry_min"] = min(st["entry_min"], eq)
            st["entry_max"] = max(st["entry_max"], eq)
            st["peak_max"] = max(st["peak_max"], fr[0])
    d[key] = wrapped

for nm in ("finish_map", "final_cells", "fwalk", "centre_fused", "direct_cross",
           "xform", "multi_div", "restore_divide", "scalar_div", "top_trace",
           "source_return", "source_reentry", "source_to_payloads", "jet_prefix",
           "xor_product", "mul_keep", "pay_division", "qi_component"):
    if nm in gl and callable(gl[nm]):
        wdict(gl, nm, f"fm:{nm}")

# Also wrap O methods inside gl['O']
O = gl["O"]
for nm in ("divide_deferred", "restore_with_shared_norm", "_inverse_norm", "_adjoint_consume", "_consume_halves"):
    if hasattr(O, nm):
        orig = getattr(O, nm)
        def mk(o, lbl):
            def wf(*args, **kw):
                t0 = pb.toff; eq = pb.num_allocated_qubits; fr = [eq]; pb._stack.append(fr)
                try: return o(*args, **kw)
                finally:
                    pb._stack.pop(); st = stats[lbl]; st["calls"] += 1; st["toff"] += pb.toff - t0
                    st["entry_min"] = min(st["entry_min"], eq); st["entry_max"] = max(st["entry_max"], eq); st["peak_max"] = max(st["peak_max"], fr[0])
            return wf
        setattr(O, nm, mk(orig, f"O:{nm}"))

t0 = time.time()
D = [pb._b.create_quantum_register(12, f"D{i}") for i in range(36)]
N = [pb._b.create_quantum_register(12, f"N{i}") for i in range(35)]
occ = pb._b.create_quantum_register(865 - 12 * 71, "occ")
assert pb.num_allocated_qubits == 865

t_before = pb.toff
rec = gl["finish_map"](pb, D, N, False)
t_fwd = pb.toff - t_before
q_mid = pb.num_allocated_qubits
gl["finish_map"](pb, D, N, True, rec)
t_rev = pb.toff - t_before - t_fwd
circ = pb._b.finish_circuit()
real_t = circ.operation_statistics().num_toffoli_like
print(f"finish_map standalone done in {time.time()-t0:.1f}s: Q={circ.num_qubits}, real_T={real_t}, counted_T={pb.toff} (fwd={t_fwd}, rev={t_rev}), midQ={q_mid}", flush=True)
for k, v in sorted(stats.items(), key=lambda kv: -kv[1]["toff"]):
    print(f"  {k:28s} calls={v['calls']:4d} toff={v['toff']:6d} entry=[{v['entry_min']:3d},{v['entry_max']:3d}] peak={v['peak_max']:3d}", flush=True)

out = {
    "Q": circ.num_qubits, "real_T": real_t, "counted_T": pb.toff,
    "T_fwd": t_fwd, "T_rev": t_rev, "midQ": q_mid,
    "stats": dict(stats),
}
(OUT / "experiments/finish_map_profile.json").write_text(json.dumps(out, indent=2) + "\n")
