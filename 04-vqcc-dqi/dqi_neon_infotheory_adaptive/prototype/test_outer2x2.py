# SPDX-License-Identifier: Apache-2.0
"""Exhaustive basis (576/576) + 1,024 dirty-target kickmix unit test for outer2x2_gf12_154."""
import sys
from pathlib import Path
import numpy as np

PROJ = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc")
OUT = PROJ / "sota_strike/dqi_neon_infotheory_adaptive"
sys.path[:0] = [
    str(OUT / "prototype"),
    str(PROJ / "data/official/kickmix"),
    "/tmp/dqi_neon_m4/build/conf_build/dqi_source/src/controller_work/work/round2/milestone152/source",
    "/tmp/dqi_neon_m4/build/conf_build/dqi_source/src/controller_work/night_schedule",
]
import kickmix as km
from quantum_reciprocal import bit_matrix
import neon_mbu_kernels as NK

F12 = km.GF2Field(12)
terms = NK.outer2x2_gf12_terms()
print(f"outer2x2_gf12_terms: len={len(terms)} (expected 154)", flush=True)
assert len(terms) == 154

# 1. Exhaustive 576/576 basis verification on the tensor itself
for i in range(24):
    a_v = (1 << i) if i < 12 else 0
    b_v = (1 << (i - 12)) if i >= 12 else 0
    for j in range(24):
        x_v = (1 << j) if j < 12 else 0
        y_v = (1 << (j - 12)) if j >= 12 else 0
        got = 0
        for U, V, O in terms:
            if ((U >> i) & 1) and ((V >> j) & 1):
                got ^= O
        exp = (F12.mul(a_v, x_v)
               | (F12.mul(a_v, y_v) << 12)
               | (F12.mul(b_v, x_v) << 24)
               | (F12.mul(b_v, y_v) << 36))
        assert got == exp, f"Basis fail at ({i},{j})"
print("  -> 576/576 basis pairs EXACT PASS!", flush=True)

# 2. Full Kickmix circuit dirty-target 1,024-shot simulation
b = km.CircuitBuilder()
a = b.create_quantum_register(12, "a")
bb = b.create_quantum_register(12, "b")
x = b.create_quantum_register(12, "x")
y = b.create_quantum_register(12, "y")
tax = b.create_quantum_register(12, "tax")
tay = b.create_quantum_register(12, "tay")
tbx = b.create_quantum_register(12, "tbx")
tby = b.create_quantum_register(12, "tby")
NK.outer2x2_gf12_154(b, a, bb, x, y, tax, tay, tbx, tby)
c = b.finish_circuit()
st = c.operation_statistics()
print(f"  Circuit: Q={c.num_qubits} (expected 96, 0 anc!), Tof={st.num_toffoli_like} (expected 154 vs 168!), ops={len(c)}", flush=True)
assert c.num_qubits == 96 and st.num_toffoli_like == 154

rng = np.random.default_rng(20261225)
sh = 1024
va, vb, vx, vy, vax, vay, vbx, vby = [rng.integers(0, 4096, size=sh, dtype=np.int64) for _ in range(8)]
sim = km.Simulator(batch_size=sh, seed=3)
sim.use_same_registers_as(c)
for reg, arr in zip((a, bb, x, y, tax, tay, tbx, tby), (va, vb, vx, vy, vax, vay, vbx, vby)):
    sim.write_across_shots(reg, bit_matrix(arr, 12))
sim.do(c)
for reg, arr in zip((a, bb, x, y), (va, vb, vx, vy)):
    assert np.array_equal(sim.read_across_shots(reg), bit_matrix(arr, 12))
for reg, init, p1, p2 in ((tax, vax, va, vx), (tay, vay, va, vy), (tbx, vbx, vb, vx), (tby, vby, vb, vy)):
    exp = np.array([int(init[s]) ^ F12.mul(int(p1[s]), int(p2[s])) for s in range(sh)], dtype=np.int64)
    assert np.array_equal(sim.read_across_shots(reg), bit_matrix(exp, 12))
assert not sim.read_phase_flipped_across_shots().any()
print("  -> 1,024/1,024 dirty-target Kickmix shots EXACT PASS (0 anc, 0 val, 0 phase err)!", flush=True)
