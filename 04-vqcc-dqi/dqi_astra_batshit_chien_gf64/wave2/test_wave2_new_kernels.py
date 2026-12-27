#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Test & verify ALL Wave 2 new kernels + check top_trace-in-jet_prefix linear algebra!"""
import os, sys, time
from pathlib import Path
import numpy as np
import kickmix as km

CLEAN = Path("/tmp/neon_q890_run/clean_src")
SYED = CLEAN / "syed_v12/dqi_source/src"
QV2 = CLEAN / "qv2_overlay"
RUNS = QV2 / "runs"

sys.path.insert(0, str(SYED / "controller_work/after_v3/integration_v7"))
os.chdir(SYED)
import v7_pipeline as V7
V7.configure()
for p in (
    RUNS / "20261119T035200Z-dqi-split-finish",
    RUNS / "20261118T033800Z-dqi-block-source",
    RUNS / "20261117T055000Z-dqi-takeover",
    RUNS / "20261119T020200Z-return-payments",
    QV2 / "tools/dqi_pair_v12",
    Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2"),
):
    sys.path.insert(0, str(p))

import wave2_kernels as W2
import gf24_nested_norm as A
import narrow_field130 as Narrow
from quantum_reciprocal import bit_matrix

F12 = km.GF2Field(12)
rng = np.random.default_rng(2026)

print("=== TEST 0: Mathematical test of fusing top_trace(a, v) into 153-T jet_prefix ===", flush=True)
import terminal_jet_tensor as TJT
terms, cols, kprod, t = TJT.geometry()
print(f"  terminal_jet_tensor: {len(terms)} terms, cols={len(cols)}, t={t}")
# Check directly over GF(2): the 153 terms of jet_prefix + 24 bits of s*u span 177 bilinear forms (u_k, v_k).
# Wait: does ANY linear combination of the 153 terms + 24 bits of s*u equal a*v (or top_trace(a, v))?!
# Build the 177 vectors in GF(2)^{48x48} (each bilinear form has 2304 bits -> use random 512 probe pairs + exact check!)
# Even faster: test exact 48x48 = 2304 basis pairs!
# Only 24 bits of a (indices 24..47) and 24 bits of v (indices 24..47) -> 576 (a,v) pairs, plus (s,u), (s,v), (a,u)!
# Build 177 rows over 2304 bits (Python bigints!)
rows_177 = []
for u_m, v_m, _ in terms:
    vec = 0
    for i in range(48):
        if (u_m >> i) & 1:
            vec |= v_m << (48 * i)
    rows_177.append(vec)
# Add the 24 output bits of s*u (indices i in 0..23, j in 0..23):
su_vecs = [0] * 24
for i in range(24):
    for j in range(24):
        p = kprod(1 << i, 1 << j)
        pos = 48 * i + j
        for b in range(24):
            if (p >> b) & 1:
                su_vecs[b] |= 1 << pos
rows_177.extend(su_vecs)
# Reduce rows_177 to echelon form!
piv = {}
for r in rows_177:
    x = r
    while x:
        p = x.bit_length() - 1
        if p in piv:
            x ^= piv[p]
        else:
            piv[p] = x
            break
print(f"  Rank of 153 jet terms + 24 s*u bits in Bil(48,48): {len(piv)} / {len(rows_177)}")
# Now test if ANY output bit of a*v (i in 24..47, j in 24..47) lies in span(piv)!!
av_in_span = 0
for b in range(24):
    vec = 0
    for i in range(24):
        for j in range(24):
            p = kprod(1 << i, 1 << j)
            if (p >> b) & 1:
                vec |= 1 << (48 * (24 + i) + (24 + j))
    x = vec
    while x:
        p = x.bit_length() - 1
        if p in piv:
            x ^= piv[p]
        else:
            break
    if x == 0:
        av_in_span += 1
print(f"  Bits of (a*v) in span of 153 jet terms + s*u: {av_in_span} / 24")
# Also test if ANY of the 2304-bit vectors for (s*v + a*u) is in span (sanity check: must be 24/24!)
svau_in_span = 0
for b in range(24):
    vec = 0
    for i in range(24):
        for j in range(24):
            p = kprod(1 << i, 1 << j)
            if (p >> b) & 1:
                vec |= 1 << (48 * i + (24 + j))
                vec |= 1 << (48 * (24 + i) + j)
    x = vec
    while x:
        p = x.bit_length() - 1
        if p in piv:
            x ^= piv[p]
        else:
            break
    if x == 0:
        svau_in_span += 1
print(f"  Sanity check -- bits of (s*v + a*u) in span: {svau_in_span} / 24")

# Also test the FULL 23-coeff poly encoding P(x) = s(x) + a(x)*m_6(x) (17 GF(16) points = 153 terms)
# vs s*u (24 bits) for top_trace(a, v) = Tr_{24/12}(a*v)!
tr_in_span = 0
for b in range(12):
    # high 12 bits of a*v (indices b+12)
    vec = 0
    for i in range(24):
        for j in range(24):
            p = kprod(1 << i, 1 << j)
            if (p >> (12 + b)) & 1:
                vec |= 1 << (48 * (24 + i) + (24 + j))
    x = vec
    while x:
        p = x.bit_length() - 1
        if p in piv:
            x ^= piv[p]
        else:
            break
    if x == 0:
        tr_in_span += 1
print(f"  Bits of Tr(a*v) in span of existing 153 terms + s*u: {tr_in_span} / 12")

print("\n=== TEST 1: phase_quotients12_lifted_80 (exact vs Narrow.phase_quotients12, 12 helpers!) ===", flush=True)
sh = 512
b1_cnt = km.CircuitBuilder()
s1 = b1_cnt.create_quantum_register(12, "s")
u0 = b1_cnt.create_quantum_register(12, "u0")
u1 = b1_cnt.create_quantum_register(12, "u1")
m0 = b1_cnt.create_classical_register(12, "m0")
m1 = b1_cnt.create_classical_register(12, "m1")
W2.phase_quotients12_lifted_80(b1_cnt, s1, [(u0, m0, 1), (u1, m1, 1)])
c1_cnt = b1_cnt.finish_circuit()
st1 = c1_cnt.operation_statistics()
print(f"  Standalone Q={c1_cnt.num_qubits} (36 IO + {c1_cnt.num_qubits-36} helpers!), static T={st1.num_toffoli_like}")
assert c1_cnt.num_qubits == 48 and st1.num_toffoli_like == 80, (c1_cnt.num_qubits, st1.num_toffoli_like)
# Verify exact phase equivalence against Narrow.phase_quotients12 (must cancel to 0 phase!)
b1 = km.CircuitBuilder()
s1 = b1.create_quantum_register(12, "s")
u0 = b1.create_quantum_register(12, "u0")
u1 = b1.create_quantum_register(12, "u1")
m0 = b1.create_classical_register(12, "m0")
m1 = b1.create_classical_register(12, "m1")
W2.phase_quotients12_lifted_80(b1, s1, [(u0, m0, 1), (u1, m1, 1)])
Narrow.phase_quotients12(b1, s1, [(u0, m0, 1), (u1, m1, 1)])
c1 = b1.finish_circuit()
vs = rng.integers(0, 4096, size=sh, dtype=np.int64); vs[0] = 0; vs[1] = 1; vs[2] = 63; vs[3] = 64
vu0 = rng.integers(0, 4096, size=sh, dtype=np.int64)
vu1 = rng.integers(0, 4096, size=sh, dtype=np.int64)
vm0 = rng.integers(0, 4096, size=sh, dtype=np.int64); vm0[0] = 0
vm1 = rng.integers(0, 4096, size=sh, dtype=np.int64); vm1[0] = 0
for seed in (0, 1, 2):
    sim = km.Simulator(batch_size=sh, seed=seed)
    sim.use_same_registers_as(c1)
    for rg, vv in zip((s1, u0, u1, m0, m1), (vs, vu0, vu1, vm0, vm1)):
        sim.write_across_shots(rg, bit_matrix(vv, 12))
    sim.do(c1)
    for rg, vv in zip((s1, u0, u1), (vs, vu0, vu1)):
        assert np.array_equal(sim.read_across_shots(rg), bit_matrix(vv, 12))
    anc = [km.q(i) for i in range(36, c1.num_qubits)]
    assert not sim.read_across_shots(anc).any()
    assert not sim.read_phase_flipped_across_shots().any(), f"Phase mismatch on seed {seed}!"
print("  -> 512x3 shots (incl. 0, tower edge cases) EXACT PASS (0 val, 0 anc, 0 phase err)!")

print("\n=== TEST 2: compact_inverse_twelve_59(keep_child=True) + repay_compact_inv12_child (4096/4096!) ===", flush=True)
vals12 = np.arange(4096, dtype=np.int64)
b2 = km.CircuitBuilder()
s2 = b2.create_quantum_register(12, "s")
inv2, ch2 = W2.compact_inverse_twelve_59(b2, s2, keep_child=True)
W2.repay_compact_inv12_child(b2, s2, inv2, ch2)
c2 = b2.finish_circuit()
print(f"  Q={c2.num_qubits} (12 IO + {c2.num_qubits-12} helpers!), static T={c2.operation_statistics().num_toffoli_like}")
assert c2.num_qubits == 36, c2.num_qubits
for seed in (0, 1, 2):
    sim = km.Simulator(batch_size=4096, seed=seed, counting_operations=True)
    sim.use_same_registers_as(c2)
    sim.write_across_shots(s2, bit_matrix(vals12, 12))
    sim.do(c2)
    assert np.array_equal(sim.read_across_shots(s2), bit_matrix(vals12, 12))
    anc = [km.q(i) for i in range(12, c2.num_qubits)]
    assert not sim.read_across_shots(anc).any()
    assert not sim.read_phase_flipped_across_shots().any()
    if seed == 0:
        print(f"  -> mean T = {sim.operation_statistics().num_toffoli_like/4096:.2f} (vs 66+27=93.00 old!)")
print("  -> 4,096/4,096 x 3 seeds EXACT PASS!")

print("\n=== TEST 3: Wide a=0 zone gf24_inverse_deferred_171 & closed_a0_233 (48 helpers -> peak 888!) ===", flush=True)
vals24 = rng.integers(0, 1 << 24, size=256, dtype=np.int64); vals24[0] = 0
exp_inv24 = np.array([A.inverse24(int(x), 2048) for x in vals24], dtype=np.int64)
b3a = km.CircuitBuilder()
src3a = b3a.create_quantum_register(24, "src"); orig3a = b3a.create_quantum_register(24, "orig")
b3a.cx(src3a, orig3a)
rec3a = W2.gf24_inverse_deferred_171(A, b3a, src3a, 2048)
b3a.cz(A.source_mask(rec3a), orig3a); A.free_source_masks(b3a, rec3a)
c3a = b3a.finish_circuit()
print(f"  deferred_171: Q={c3a.num_qubits} (48 IO + {c3a.num_qubits-48} helpers), T={c3a.operation_statistics().num_toffoli_like}")
assert c3a.num_qubits - 48 <= 48 and c3a.operation_statistics().num_toffoli_like == 171
for seed in (0, 1, 2):
    sim = km.Simulator(batch_size=256, seed=seed); sim.use_same_registers_as(c3a)
    sim.write_across_shots(src3a, bit_matrix(vals24, 24)); sim.do(c3a)
    assert np.array_equal(sim.read_across_shots(src3a), bit_matrix(exp_inv24, 24))
    assert not sim.read_across_shots([km.q(i) for i in range(48, c3a.num_qubits)]).any()
    assert not sim.read_phase_flipped_across_shots().any()

b3b = km.CircuitBuilder()
src3b = b3b.create_quantum_register(24, "src")
W2.gf24_inverse_closed_a0_233(A, b3b, src3b, 2048)
c3b = b3b.finish_circuit()
print(f"  closed_a0_233: Q={c3b.num_qubits} (24 IO + {c3b.num_qubits-24} helpers), static T={c3b.operation_statistics().num_toffoli_like}")
assert c3b.num_qubits - 24 <= 48
for seed in (0, 1, 2):
    sim = km.Simulator(batch_size=256, seed=seed, counting_operations=True); sim.use_same_registers_as(c3b)
    sim.write_across_shots(src3b, bit_matrix(vals24, 24)); sim.do(c3b)
    assert np.array_equal(sim.read_across_shots(src3b), bit_matrix(exp_inv24, 24))
    assert not sim.read_across_shots([km.q(i) for i in range(24, c3b.num_qubits)]).any()
    assert not sim.read_phase_flipped_across_shots().any()
    if seed == 0:
        print(f"  -> closed_a0_233 mean T = {sim.operation_statistics().num_toffoli_like/256:.2f} (vs 276.00 old!)")
print("  -> 256x3 GF(2^24) wide a=0 zone EXACT PASS!")

print("\n=== TEST 4: final_cells_rev_sq2 (741 T vs 750 T, +24 helpers -> Q=889!) ===", flush=True)
import terminal_jet_native as TJN
b4 = km.CircuitBuilder()
sw4 = b4.create_quantum_register(24, "sw")
aw4 = b4.create_quantum_register(24, "aw")
uw4 = b4.create_quantum_register(24, "uw")
vw4 = b4.create_quantum_register(24, "vw")
m_u4 = b4.create_classical_register(24, "mu")
m_v4 = b4.create_classical_register(24, "mv")
fake_f = dict(km=km, O=V7.P.DirectArithmetic)
# Forward jet_prefix (252 T, +24 helpers)
rec4 = TJN.prefix(fake_f, b4, sw4, aw4, uw4, vw4)
b4.cz(uw4, m_u4); b4.cz(vw4, m_v4)
# Reverse with our new final_cells_rev_sq2!
W2.final_cells_rev_sq2(V7.P.DirectArithmetic, b4, sw4, aw4, uw4, vw4, rec4)
c4 = b4.finish_circuit()
t4 = c4.operation_statistics().num_toffoli_like
print(f"  fwd(252) + rev_sq2: Q={c4.num_qubits} (96 IO + {c4.num_qubits-96} helpers!), total T={t4} (rev={t4-252} vs 750 old!)")
assert c4.num_qubits - 96 == 24 and (t4 - 252) == 741, (c4.num_qubits - 96, t4 - 252)
v_sw = rng.integers(1, 1 << 24, size=256, dtype=np.int64)
v_aw = rng.integers(0, 1 << 24, size=256, dtype=np.int64)
v_uw = rng.integers(0, 1 << 24, size=256, dtype=np.int64)
v_vw = rng.integers(0, 1 << 24, size=256, dtype=np.int64)
v_mu = rng.integers(0, 1 << 24, size=256, dtype=np.int64)
v_mv = rng.integers(0, 1 << 24, size=256, dtype=np.int64)
exp_ph = np.zeros(256, dtype=bool)
for k in range(256):
    su = A.mul24(int(v_sw[k]), int(v_uw[k]), 2048)
    svau = A.mul24(int(v_sw[k]), int(v_vw[k]), 2048) ^ A.mul24(int(v_aw[k]), int(v_uw[k]), 2048)
    exp_ph[k] = bool(((su & int(v_mu[k])).bit_count() ^ (svau & int(v_mv[k])).bit_count()) & 1)
for seed in (0, 1, 2):
    sim = km.Simulator(batch_size=256, seed=seed)
    sim.use_same_registers_as(c4)
    for rg, vv in zip((sw4, aw4, uw4, vw4, m_u4, m_v4), (v_sw, v_aw, v_uw, v_vw, v_mu, v_mv)):
        sim.write_across_shots(rg, bit_matrix(vv, 24))
    sim.do(c4)
    for rg, vv in zip((sw4, aw4, uw4, vw4), (v_sw, v_aw, v_uw, v_vw)):
        assert np.array_equal(sim.read_across_shots(rg), bit_matrix(vv, 24))
    assert not sim.read_across_shots([km.q(i) for i in range(96, c4.num_qubits)]).any()
    assert np.array_equal(sim.read_phase_flipped_across_shots(), exp_ph), f"Phase mismatch seed {seed}!"
print("  -> 256x3 dirty GF(2^24) jet_prefix + final_cells_rev_sq2 EXACT PASS!")
