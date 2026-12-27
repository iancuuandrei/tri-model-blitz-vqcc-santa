# SPDX-License-Identifier: Apache-2.0
"""Fast exhaustive + dirty unit tests for Wave 2 Strikes:
  1. endnode_f8_retained_child_20: EXHAUSTIVE 4,096/4,096 x 3 seeds (Q=30, T=81 vs 88 = -7 T!)
  2. scalar_div super-opt (compact_inverse_twelve_59 fwd + multi_qphase.emit rev): 256 x 3 dirty shots!
"""
import os
import sys
import numpy as np
import kickmix as km

SYED_SRC = "/tmp/neon_q890_run/clean_src/syed_v12/dqi_source/src"
QV2_OV = "/tmp/neon_q890_run/clean_src/qv2_overlay"
sys.path.insert(0, SYED_SRC + "/controller_work/after_v3/integration_v7")
os.chdir(SYED_SRC)
import v7_pipeline as V7
V7.configure()

for p in (
    QV2_OV + "/runs/20261117T055000Z-dqi-takeover",
    QV2_OV + "/runs/20261119T020200Z-return-payments",
    "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2",
):
    sys.path.insert(0, p)

from quantum_reciprocal import bit_matrix
from tower_inverse import xor_product, kernel
import wave2_kernels as W2

F12 = km.GF2Field(12)

print("=== TEST 1: endnode_f8_retained_child_20 EXHAUSTIVE 4,096/4,096 x 3 seeds ===", flush=True)
b1 = km.CircuitBuilder()
u1 = b1.create_quantum_register(12, "u")
u1_out = W2.endnode_f8_retained_child_20(b1, u1)
assert tuple(u1_out) == tuple(u1)
c1 = b1.finish_circuit()
st1 = c1.operation_statistics()
print(f"  Q={c1.num_qubits} (12 IO + {c1.num_qubits-12} helpers <= 18!), static T={st1.num_toffoli_like} (expected 81 vs 88!)")
assert c1.num_qubits == 30, c1.num_qubits
assert st1.num_toffoli_like == 81, st1.num_toffoli_like
vals = np.arange(4096, dtype=np.int64)
exp_inv = np.array([F12.invert(int(x)) if x else 0 for x in vals], dtype=np.int64)
for seed in (0, 1, 2):
    sim = km.Simulator(batch_size=4096, seed=seed, counting_operations=True)
    sim.use_same_registers_as(c1)
    sim.write_across_shots(u1, bit_matrix(vals, 12))
    sim.do(c1)
    assert np.array_equal(sim.read_across_shots(u1), bit_matrix(exp_inv, 12)), f"val mismatch seed {seed}"
    assert not sim.read_across_shots([km.q(i) for i in range(12, c1.num_qubits)]).any(), f"anc dirty seed {seed}"
    assert not sim.read_phase_flipped_across_shots().any(), f"phase flip seed {seed}"
    if seed == 0:
        print(f"  -> mean T = {sim.operation_statistics().num_toffoli_like / 4096:.4f} (vs 88.00 -> -{88 - sim.operation_statistics().num_toffoli_like / 4096:.2f} T!)")
print("  -> ALL 4,096/4,096 x 3 seeds EXACT PASS (0 val, 0 anc, 0 phase err)!")

print("\n=== TEST 2: scalar_div super-opt (59-T fwd + multi_qphase rev w/ inverse_mask) ===", flush=True)
# Build patched multi_qphase (identical to endnode.py / build_neon_dqi.py!)
import types
mq_src = open(QV2_OV + "/runs/20261117T055000Z-dqi-takeover/multi_qphase.py").read()
mq_src = mq_src.replace("def emit(builder,factor,targets):", "def emit(builder,factor,targets,inverse_mask=None):")
mq_src = mq_src.replace(" seen=classical_word(builder,1)", " extra=None\n if inverse_mask is not None:\n  extra=classical_word(builder);xor_linear(builder,inverse_mask,extra,polynomial)\n seen=classical_word(builder,1)")
mq_src = mq_src.replace("  phase_inverse_trace_twelve(builder,factor,x)", "  if extra is not None:builder.cx(extra,x)\n  phase_inverse_trace_twelve(builder,factor,x)\n  if extra is not None:builder.cx(extra,x)")
mq_src = mq_src.replace(" builder.free(seen)", " if extra is not None:\n  from phase_inverse12 import phase_inverse_twelve_polynomial\n  builder.x(seen);builder.push_condition(seen[0]);phase_inverse_twelve_polynomial(builder,factor,inverse_mask);builder.pop_condition();builder.free(extra);builder.free(inverse_mask)\n builder.free(seen)")
mq_mod = types.ModuleType("multi_qphase_ext")
exec(compile(mq_src, "<mq_ext>", "exec"), mq_mod.__dict__)

def mul_keep(b, s, t):
    v = b.alloc_qubits(12); xor_product(b, s, t, v); b.swap(v, t)
    m = b.alloc_bits(12); b.hmr(v, m); b.free(v); return m

b2 = km.CircuitBuilder()
s2 = b2.create_quantum_register(12, "s")
w0 = b2.create_quantum_register(12, "w0")
w1 = b2.create_quantum_register(12, "w1")
m_chk0 = b2.create_classical_register(12, "mc0")
m_chk1 = b2.create_classical_register(12, "mc1")
# Forward: inv = compact_inv12_59(s), scale w0, w1 by inv, hmr(inv) -> saved
inv = W2.compact_inverse_twelve_59(b2, s2, keep_child=False)
debts = [mul_keep(b2, inv, w) for w in (w0, w1)]
saved = b2.alloc_bits(12); b2.hmr(inv, saved); b2.free(inv)
# Mark divided words w0/s, w1/s with classical phase masks
b2.cz(w0, m_chk0); b2.cz(w1, m_chk1)
# Reverse: scale w0, w1 by s, pay debts, then multi_qphase.emit(s, [(w0,m0),(w1,m1)], saved)!
rmasks = [mul_keep(b2, s2, w) for w in (w0, w1)]
for w, d in zip((w0, w1), debts):
    b2.cz(w, d); b2.free(d)
mq_mod.emit(b2, s2, list(zip((w0, w1), rmasks)), saved)
for m in rmasks:
    b2.free(m)
c2 = b2.finish_circuit()
print(f"  Q={c2.num_qubits} (36 IO + {c2.num_qubits-36} helpers <= 24!), static T={c2.operation_statistics().num_toffoli_like}")
assert c2.num_qubits <= 36 + 24, c2.num_qubits
rng = np.random.default_rng(2026)
sh = 256
vs = rng.integers(1, 4096, size=sh, dtype=np.int64)
vw0 = rng.integers(0, 4096, size=sh, dtype=np.int64)
vw1 = rng.integers(0, 4096, size=sh, dtype=np.int64)
vm0 = rng.integers(0, 4096, size=sh, dtype=np.int64)
vm1 = rng.integers(0, 4096, size=sh, dtype=np.int64)
exp_ph = np.array([
    bool(((F12.mul(int(x0), F12.invert(int(s))) & int(c0)).bit_count()
          ^ (F12.mul(int(x1), F12.invert(int(s))) & int(c1)).bit_count()) & 1)
    for s, x0, x1, c0, c1 in zip(vs, vw0, vw1, vm0, vm1)
], dtype=bool)
for seed in (0, 1, 2):
    sim = km.Simulator(batch_size=sh, seed=seed, counting_operations=True)
    sim.use_same_registers_as(c2)
    for rg, vv in zip((s2, w0, w1, m_chk0, m_chk1), (vs, vw0, vw1, vm0, vm1)):
        sim.write_across_shots(rg, bit_matrix(vv, 12))
    sim.do(c2)
    for rg, vv in zip((s2, w0, w1), (vs, vw0, vw1)):
        assert np.array_equal(sim.read_across_shots(rg), bit_matrix(vv, 12))
    assert not sim.read_across_shots([km.q(i) for i in range(36, c2.num_qubits)]).any()
    assert np.array_equal(sim.read_phase_flipped_across_shots(), exp_ph), f"phase mismatch seed {seed}"
    if seed == 0:
        mt = sim.operation_statistics().num_toffoli_like / sh
        print(f"  -> mean executed T = {mt:.2f} (expected 59 + 4*42 + 62 = 289.00 vs 304.64 = -15.64 T/call!)")
        assert abs(mt - 289.0) < 0.1, mt
print("  -> 256x3 dirty shots EXACT PASS (0 val, 0 anc, 0 phase err)!")
