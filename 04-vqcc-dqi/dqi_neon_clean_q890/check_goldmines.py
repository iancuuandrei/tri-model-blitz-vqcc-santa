# SPDX-License-Identifier: Apache-2.0
"""Quick exact measurement of goldmine kernels & post-pass census on QV2 m4 baseline."""
import sys, time
from pathlib import Path
import kickmix as km

TMP = Path("/tmp/neon_q890_run")
CS = TMP / "clean_src"
SYED = CS / "syed_v12/dqi_source/src"
QV2_TOOLS = CS / "qv2_overlay/tools/dqi_pair_v12"
QV2_TAKE = CS / "qv2_overlay/runs/20261117T055000Z-dqi-takeover"
QV2_BLK = CS / "qv2_overlay/runs/20261118T033800Z-dqi-block-source"
QV2_OUT = CS / "qv2_overlay/runs/20261118T032100Z-dqi-outer-splice"

for p in (SYED, QV2_TOOLS, QV2_TAKE, QV2_TAKE / "read_source", QV2_BLK, QV2_OUT):
    sys.path.insert(0, str(p))
for sub in (SYED / "controller_work").rglob("*"):
    if sub.is_dir():
        sys.path.insert(0, str(sub))

# 1. Measure norm_division vs multi_qphase vs phase_inverse12 vs compact_inv61
def measure(name, fn):
    b = km.CircuitBuilder()
    fn(b)
    c = b.finish_circuit()
    st = c.operation_statistics()
    print(f"  {name:42s}: Q={c.num_qubits:3d}, Tof={st.num_toffoli_like:5d}, ops={len(c):6d}", flush=True)

print("=== 1. EXACT KERNEL TOFFOLI MEASUREMENTS ===", flush=True)
import norm_division
import multi_qphase
import phase_inverse12
from compact_inverse22 import compact_inverse_twelve as ci22
from quotient_phase62 import phase_inverse_trace_twelve
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_clean_q890/kernels")
import neon_kernels

measure("norm_division.divide(2 words)", lambda b: norm_division.divide(b, [b.create_quantum_register(12, 'a'), b.create_quantum_register(12, 'b')], b.create_quantum_register(12, 'd')))
measure("norm_division.dependent(2 words)", lambda b: norm_division.dependent(b, b.create_quantum_register(12, 'a'), b.create_quantum_register(12, 'h'), b.create_quantum_register(12, 'd'), b.create_quantum_register(12, 'n')))
measure("phase_inverse12 (uncond)", lambda b: phase_inverse12.phase_inverse_twelve_polynomial(b, b.create_quantum_register(12, 'x'), b.create_classical_register(12, 'm')))
measure("quotient_phase62 (phase_inv_trace_12)", lambda b: phase_inverse_trace_twelve(b, b.create_quantum_register(12, 'f'), b.create_quantum_register(12, 'x')))
def _mq2(b):
    f = b.create_quantum_register(12, 'f')
    a = b.create_quantum_register(12, 'a'); ma = b.create_classical_register(12, 'ma')
    c = b.create_quantum_register(12, 'c'); mc = b.create_classical_register(12, 'mc')
    multi_qphase.emit(b, f, [(a, ma), (c, mc)])
measure("multi_qphase.emit(2 words)", _mq2)
def _mq4(b):
    f = b.create_quantum_register(12, 'f')
    ts = [(b.create_quantum_register(12, f'w{i}'), b.create_classical_register(12, f'm{i}')) for i in range(4)]
    multi_qphase.emit(b, f, ts)
measure("multi_qphase.emit(4 words)", _mq4)
measure("compact_inverse22 (ci22)", lambda b: ci22(b, b.create_quantum_register(12, 'x')))
measure("neon_kernels.compact_inverse_twelve_61", lambda b: neon_kernels.compact_inverse_twelve_61(b, b.create_quantum_register(12, 'x')))

# 2. Check interpolator(i, 8, j) for i = 0..6, j = i+1..7
print("\n=== 2. INTERPOLATOR(i, 8, j) CHECK ===", flush=True)
try:
    import emit_fusion
    for i in range(7):
        for j in range(i + 1, 8):
            mat = emit_fusion.interpolator(i, 8, j)
            print(f"  interpolator({i}, 8, {j}): {mat}", flush=True)
except Exception as e:
    print(f"  interpolator check err: {e}", flush=True)

# 3. Check retain / andmerge / rankmerge on base_dqi.kmx!
print("\n=== 3. POST-PASS SCAN ON base_dqi.kmx ===", flush=True)
kmx = str(TMP / "base_dqi.kmx")
import retain, andmerge, rankmerge
t0 = time.time()
regq = retain.read_registers(kmx)
occ, idle, nlines = retain.scan(kmx, regq)
print(f"  retain.scan ({time.time()-t0:.1f}s): lines={nlines}, regq={len(regq)}, dup_products={sum(1 for l in occ.values() if len(l)>1)}", flush=True)
repl, post, rstats = retain.plan(occ, idle, 60000, n_lines=nlines, extra=[], max_hops=8)
print(f"  retain.plan(max_hops=8): {rstats}", flush=True)
del occ, idle, repl, post
t1 = time.time()
chosen, astats = andmerge.plan(kmx)
print(f"  andmerge.plan ({time.time()-t1:.1f}s): chosen={len(chosen)}, {astats}", flush=True)
t2 = time.time()
edits, kstats = rankmerge.plan(kmx)
print(f"  rankmerge.plan ({time.time()-t2:.1f}s): {kstats}", flush=True)
