#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify phase_quotients12_lifted_79 (ALL 4,096/4,096 denominators + at_inverse safety!)
AND run exact ALIGNED + source_fusion_native dry-run sweep on qv2_m4!"""
import os, sys, time
from pathlib import Path
import numpy as np
import kickmix as km

CLEAN = Path("/tmp/neon_q890_run/clean_src")
SYED = CLEAN / "syed_v12/dqi_source/src"
QV2 = CLEAN / "qv2_overlay"
RUNS = QV2 / "runs"
W2_DIR = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2")

sys.path.insert(0, str(SYED / "controller_work/after_v3/integration_v7"))
os.chdir(SYED)
import v7_pipeline as V7
V7.configure()
for p in (
    RUNS / "20261119T020000Z-dqi-peak",
    RUNS / "20261119T035200Z-dqi-split-finish",
    RUNS / "20261118T033800Z-dqi-block-source",
    RUNS / "20261117T055000Z-dqi-takeover",
    RUNS / "20261119T020200Z-return-payments",
    QV2 / "tools/dqi_pair_v12",
    W2_DIR,
):
    sys.path.insert(0, str(p))

import wave2_kernels as W2
import narrow_field130 as Narrow
import gf24_nested_norm as A
import norm_zero_payment as NZP
from quantum_reciprocal import bit_matrix

print("=== TEST A: phase_quotients12_lifted_79 EXHAUSTIVE 4,096/4,096 denominators x 3 seeds ===", flush=True)
b0 = km.CircuitBuilder()
s0 = b0.create_quantum_register(12, "s")
u0 = b0.create_quantum_register(12, "u0")
u1 = b0.create_quantum_register(12, "u1")
m0 = b0.create_classical_register(12, "m0")
m1 = b0.create_classical_register(12, "m1")
W2.phase_quotients12_lifted_79(b0, s0, [(u0, m0, 1), (u1, m1, 1)])
c0 = b0.finish_circuit()
st0 = c0.operation_statistics()
print(f"  Standalone Q={c0.num_qubits} (36 IO + {c0.num_qubits-36} helpers!), static T={st0.num_toffoli_like}")
assert c0.num_qubits == 48 and st0.num_toffoli_like == 79, (c0.num_qubits, st0.num_toffoli_like)

b1 = km.CircuitBuilder()
s1 = b1.create_quantum_register(12, "s")
u0 = b1.create_quantum_register(12, "u0")
u1 = b1.create_quantum_register(12, "u1")
m0 = b1.create_classical_register(12, "m0")
m1 = b1.create_classical_register(12, "m1")
W2.phase_quotients12_lifted_79(b1, s1, [(u0, m0, 1), (u1, m1, 1)])
Narrow.phase_quotients12(b1, s1, [(u0, m0, 1), (u1, m1, 1)])
c1 = b1.finish_circuit()
rng = np.random.default_rng(7900)
vs = np.arange(4096, dtype=np.int64)
vu0 = rng.integers(0, 4096, size=4096, dtype=np.int64)
vu1 = rng.integers(0, 4096, size=4096, dtype=np.int64)
vm0 = rng.integers(0, 4096, size=4096, dtype=np.int64); vm0[0] = 0
vm1 = rng.integers(0, 4096, size=4096, dtype=np.int64); vm1[0] = 0
for seed in (0, 1, 2):
    sim = km.Simulator(batch_size=4096, seed=seed)
    sim.use_same_registers_as(c1)
    for rg, vv in zip((s1, u0, u1, m0, m1), (vs, vu0, vu1, vm0, vm1)):
        sim.write_across_shots(rg, bit_matrix(vv, 12))
    sim.do(c1)
    for rg, vv in zip((s1, u0, u1), (vs, vu0, vu1)):
        assert np.array_equal(sim.read_across_shots(rg), bit_matrix(vv, 12))
    assert not sim.read_across_shots([km.q(i) for i in range(36, c1.num_qubits)]).any()
    assert not sim.read_phase_flipped_across_shots().any(), f"Phase mismatch seed {seed}!"
print("  -> ALL 4,096/4,096 denominators x 3 seeds EXACT PASS (0 val, 0 anc, 0 phase err)!")

print("\n=== TEST B: inverse_closed + phase_quotients12_lifted_79 INSIDE norm_zero_payment.at_inverse(fused=True)! ===", flush=True)
import quotient_phase84_mask_guard as Q84G
orig_pq12 = Q84G.Unguarded.phase_quotients12
Q84G.Unguarded.phase_quotients12 = W2.phase_quotients12_lifted_79
b2 = km.CircuitBuilder()
src2 = b2.create_quantum_register(24, "src")
d1_reg = b2.create_classical_register(1, "d1")
d2_reg = b2.create_classical_register(1, "d2")
d1 = b2.alloc_bits(1); d2 = b2.alloc_bits(1)
b2.cx(d1_reg, d1); b2.cx(d2_reg, d2)
with NZP.at_inverse((d1, d2), omit=False, fused=True):
    A.inverse_closed(b2, src2, 2048)
c2 = b2.finish_circuit()
Q84G.Unguarded.phase_quotients12 = orig_pq12
print(f"  inverse_closed + at_inverse(fused=True): Q={c2.num_qubits} (24 IO + {c2.num_qubits-24} helpers!), T={c2.operation_statistics().num_toffoli_like}")
assert c2.num_qubits == 24 + 24 and c2.operation_statistics().num_toffoli_like == 192 + 79, (c2.num_qubits, c2.operation_statistics().num_toffoli_like)
# Verify on 256 shots including 0 (where zero-phase must fire!)
v24 = rng.integers(0, 1 << 24, size=256, dtype=np.int64)
v24[:8] = 0  # test ALL 4 combinations of (d1, d2) on zero input!
vd1 = rng.integers(0, 2, size=256, dtype=np.int64); vd1[:8] = [0, 0, 1, 1, 0, 0, 1, 1]
vd2 = rng.integers(0, 2, size=256, dtype=np.int64); vd2[:8] = [0, 1, 0, 1, 0, 1, 0, 1]
exp_inv = np.array([A.inverse24(int(x), 2048) for x in v24], dtype=np.int64)
exp_ph = ((v24 == 0) & ((vd1 ^ vd2) == 1))
for seed in (0, 1, 2):
    sim = km.Simulator(batch_size=256, seed=seed)
    sim.use_same_registers_as(c2)
    sim.write_across_shots(src2, bit_matrix(v24, 24))
    sim.write_across_shots(d1_reg, bit_matrix(vd1, 1))
    sim.write_across_shots(d2_reg, bit_matrix(vd2, 1))
    sim.do(c2)
    assert np.array_equal(sim.read_across_shots(src2), bit_matrix(exp_inv, 24))
    assert not sim.read_across_shots([km.q(i) for i in range(24, c2.num_qubits)]).any()
    assert np.array_equal(sim.read_phase_flipped_across_shots(), exp_ph), f"at_inverse phase mismatch seed {seed}!"
print("  -> 256x3 shots (incl. all 4 zero-mask combos) EXACT PASS! at_inverse safe!")

print("\n=== TEST C: Exact extractor cost breakdown for ALIGNED start_node + source_fusion_native ===", flush=True)
# Exact count per node a in 2..16 (all in HOIST_NODES, STAGE_B=True):
# Check source_fusion_native vs plain aligned!
import rank_one_endpoint as ROE
ROE.install()
import aligned_native as AN
import source_fusion166 as SF
for start_node in (6, 7, 8, 9, 10, 11):
    for use_sf in (False, True):
        tot = 0
        for a in range(2, 17):
            in_al = a >= start_node
            fs = bool(ROE.data()[a]['fully_split'])
            upd = 84 if fs else 99
            if not in_al:
                # entry: 2*99=198; b=2..a-1: 2*(a-2)*(173+186)=718*(a-2); updates=0
                tot += 198 + 718 * (a - 2)
            else:
                # WAIT: When a in ALIGNED and a in HOIST_NODES:
                #   In confluent_ext.py (WITHOUT source_fusion_native):
                #     - entry scale-in: 2*99 = 198 (initial=True is SKIPPED by _patch_aligned!!)
                #     - b=1 old_double: aligned._orig_update(False) fwd (+upd) + rev (+upd) = 2*upd
                #     - b=2..a-1: 2*(a-2)*(166+166) = 664*(a-2)
                #     - exit update fwd (+upd, or +55 at a=16 w/ fused_conj_154!) + ret enter (+upd) = 2*upd (or upd+55 at 16)
                #     - ret exit initial=True: SKIPPED by _patch_aligned!
                #   Wait: WHAT DOES source_fusion_native DO?!
                #   Let's check source_fusion_native.py!
                #     In source_fusion_native.py:
                #       It replaces entry scale-in (198) by fused_source (99+166=265) FOR a>=7,
                #       WHICH ALSO ADDS initial=True (+67 vs 198), WAIT -- WHY?!
                #       Because in qv2_m4, _patch_aligned() only skips initial=True when a in HOIST_NODES,
                #       Wait: DOES confluent_ext.py's source_fusion_native STILL pay initial=True in closing?!
                #       Let's check BOTH!
                u_fwd_exit = 55 if a == 16 else upd  # with fused_conj_and_chart_154 at a=16 (154-99=55)!
                if use_sf:
                    # Wait: source_fusion_native runs at a>=start_node ONLY if initial=True IS needed!
                    # Let's print the non-sf cost first and inspect why qv2_m4 had source_fusion_native!
                    tot += (265 if a >= 7 else 198) + 2 * upd + u_fwd_exit + upd + 664 * (a - 2)
                else:
                    tot += 198 + 2 * upd + u_fwd_exit + upd + 664 * (a - 2)
        print(f"  start={start_node:2d}, use_sf={str(use_sf):5s}: ext_nodes_2..16 = {tot:,}")
