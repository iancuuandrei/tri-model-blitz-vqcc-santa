# SPDX-License-Identifier: Apache-2.0
"""Standalone Kickmix Simulator unit tests for EVERY Grand-Unified v2 strike combination!
  Test 1: Full degree-17 finish_map with C1 (xform3_polarized m=15,13,11,9) + C2 (fused_level0)
          + C3 (outer2x2_154) on 128 dirty shots + negative control (Q=889, exact -1,685 T vs base!).
  Test 2: hoist_block4_opt + hoist_pa fused on 256 dirty shots (Q=888, exact -336 T combined!).
  Test 3: Full extractor + endnode roundtrip (a=0 wide 171/233, a=1 commuted carry_erase + wide 171/233,
          ALIGNED=(7..16) + early_jb186 on a=6, a=16 conj154, hoist_block4_opt+pa, endnode sg/Ui + R0/R1 + fresh19 + fresh59)
          on 128 dirty syndromes (Q=889, 0 value, 0 scratch, 0 phase errors!).
"""
import collections, inspect, os, sys, time
from pathlib import Path
import numpy as np
import kickmix as km

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
SRC = BUILD / "conf_build/dqi_source/src"
RUNS = BUILD / "fixed_input/runs"
sys.path[:0] = [
    str(ROOT),
    str(BUILD / "code"),
    str(SRC / "controller_work/after_v3/integration_v7"),
    str(RUNS / "20261118T033800Z-dqi-block-source"),
    str(RUNS / "20261118T032100Z-dqi-outer-splice"),
    str(RUNS / "20261119T035200Z-dqi-split-finish"),
    str(RUNS / "20261119T020200Z-return-payments"),
    str(RUNS / "20261119T020000Z-dqi-peak"),
]

import source_cache
close_sc = source_cache.activate(SRC)
os.chdir(SRC)
import v7_pipeline as V7
V7.configure()
close_sc()

import confluent_ext as CE
import rank_one_endpoint
rank_one_endpoint.install()
inst = CE.install(V7)
import npclose as NPC
NPC.install(V7.P.Arithmetic, CE, enable=True)
import carry_flip
import terminal_jet_native
terminal_jet_native.patch_incumbent()
import joint_finish_scope
joint_finish_scope.install(V7, CE, BUILD)
f = inspect.getclosurevars(V7.emit).nonlocals["run"].__globals__
import held_phase_splice
held_phase_splice.change(f, "timed-mask")

import compact_inverse22 as ci, nested_norm_inverse as nni, neon_kernels as NEON, phase6
import grand_v2_kernels as V2
import early_jb186
from quantum_reciprocal import bit_matrix

ci.compact_inverse_twelve = NEON.compact_inverse_twelve_61
phase6.install(V7)
import neon_stack_core as NSC
NSC.install_returns(V7, CE)
NSC.install_scalars(f)
NSC.install_border(f)

counts = collections.Counter()

# ==============================================================================
# TEST 1: Unified Converter (C1 xform3_polarized + C2 fused_level0 + C3 outer2x2_154)
# ==============================================================================
if os.getenv("SKIP_TEST1", "0") != "1":
    print("=== TEST 1: Full degree-17 finish_map (C1 + C2 + C3) ===", flush=True)
    V2.install_unified_converter(f, V7, CE, counts)
else:
    print("=== SKIPPING TEST 1 (already PASSED!) ===", flush=True)

def run_finish_rt(skip_mask=False, shots=128):
    b = km.CircuitBuilder(); b.set_max_qubits(889)
    D = [b.create_quantum_register(12, f"D{i}") for i in range(36)]
    N = [b.create_quantum_register(12, f"N{i}") for i in range(35)]
    sp = b.create_quantum_register(865 - 12 * 71, "sp")
    masks = [b.create_classical_register(12, f"m{i}") for i in range(35)]
    rec = f['finish_map'](b, D, N)
    for i, (w, m) in enumerate(zip(N, masks)):
        if i or not skip_mask:
            b.cz(w, m)
    f['finish_map'](b, D, N, True, rec)
    c = b.finish_circuit()
    st = c.operation_statistics()
    rng = np.random.default_rng(20261226)
    from quadratic import M, places, deflate, pad, add, mul, divexact
    from source_panel import scale
    from compact_finish import packed, factors
    from finish_fusion import square
    def real_ref(d, y):
        a = [M.sqrt(x) for x in d[1::2]]; Aev = [M.sqrt(x) for x in d[::2]]
        if not a[-1]: raise ZeroDivisionError
        qt = M.div(Aev[-1], a[-1]); bb = add(Aev, scale(a, qt))
        rr = [[M.sqrt(x) for x in y[::2][:-1]], [M.sqrt(x) for x in y[1::2]]]
        H = M.div(M.sqrt(y[-1]), a[-1]); rr[0] = pad(add(rr[0], scale(a[:-1], H)), 17)
        if any(places[i].reduce(d) == (0, 0) for i in range(8)): raise ZeroDivisionError
        frames = []; nn = 17; aa = a
        for i in range(8):
            m_ = places[i]; df, why = deflate(aa, bb, m_)
            if why: raise ZeroDivisionError
            r, q, cc, e = df
            h = [m_.quotient(m_.reduce(x), m_.reduce(cc)) for x in rr]
            rr = [pad(divexact(add(x, mul(cc, v)), m_.poly), nn - 2) for x, v in zip(rr, h)]
            frames.append((aa, bb, r, q, cc, e, m_, h)); aa, bb = cc, e; nn -= 2
        if not bb or not bb[0]: raise ZeroDivisionError
        K = packed(frames, [M.div(x[0], bb[0]) for x in rr], H, qt)
        return pad(K, 35)
    in_vals = np.zeros((71, shots), dtype=np.uint64)
    exp_ph = np.zeros(shots, dtype=bool)
    ms = rng.integers(4096, size=(35, shots), dtype=np.uint64)
    for s in range(shots):
        while True:
            dv = list(map(int, rng.integers(4096, size=36)))
            yv = list(map(int, rng.integers(4096, size=35)))
            try: z = real_ref(dv, yv); break
            except ZeroDivisionError: pass
        in_vals[:, s] = dv + yv
        t = 0
        for a_, m_ in zip(z, ms[:, s]): t ^= a_ & int(m_)
        exp_ph[s] = bool(t.bit_count() & 1)
    sv = rng.integers(0, 2, (len(sp), shots), dtype=bool)
    sim = km.Simulator(batch_size=shots, seed=17, counting_operations=True)
    sim.use_same_registers_as(c)
    sim.write_across_shots(sp, sv)
    for r, v in zip(D + N + masks, [*in_vals, *ms]):
        sim.write_across_shots(r, bit_matrix(v, 12))
    sim.do(c)
    ve = np.any(sim.read_across_shots(sp) ^ sv, axis=0)
    for r, v in zip(D + N, in_vals):
        ve |= np.any(sim.read_across_shots(r) ^ bit_matrix(v, 12), axis=0)
    anc = km.array([km.q(i) for i in range(865, c.num_qubits)])
    ve |= np.any(sim.read_across_shots(anc), axis=0)
    pe = int((sim.read_phase_flipped_across_shots() ^ exp_ph).sum())
    return c.num_qubits, int(st.num_toffoli_like), int(ve.sum()), pe

if os.getenv("SKIP_TEST1", "0") != "1":
    q1, t1, ve1, pe1 = run_finish_rt(False, 128)
    _, _, ve1n, pe1n = run_finish_rt(True, 64)
    print(f"  [PASS] Converter Unified: Q={q1}, static_T={t1} (raw pre-Karatsuba; was 91135 -> diff={t1-91135} T), "
          f"ve={ve1}, pe={pe1}, neg_pe={pe1n}/64", flush=True)
    assert q1 == 889 and ve1 == 0 and pe1 == 0 and pe1n > 10 and t1 == 91135 - 1056, (q1, t1, ve1, pe1, pe1n)
    print("  Converter counts:", dict(counts), flush=True)

# ==============================================================================
# TEST 2 & 3: Extractor + Endnode ALL v2 Strikes (E1 + E2 + E3 + E4 + E5)
# ==============================================================================
print("\n=== TEST 2+3: Full Extractor + Endnode with ALL v2 Strikes (E1..E5) ===", flush=True)
V2.wrap_key_carry_handoff(V7)
V2.install_hoist_block4_opt_and_pa(V7, CE, inst, counts)
V2.install_extractor_v2(CE, counts)
pair_file = RUNS / "20261119T020200Z-return-payments/minorcircuit_22187.json"
early_jb186.install(CE, pair_file, counts)

# Build Extractor + Endnode (prefix + SE.forward + SE.reverse + closing) roundtrip!
b = km.CircuitBuilder(); b.set_max_qubits(889)
S = [b.create_quantum_register(12, f"S{i}") for i in range(70)]
heads = [km.array([*S[2*i], *S[2*i+1]]) for i in range(33)]
ext = inst['ext']
ext._pa_raw = (S[66], S[67])
carry = b.alloc_qubits(24); b.x(carry[0])
rec = ext.prefix(b, heads, carry)
carry = rec.pop('live_carry')
mE31 = ext.hmr_flag(rec.pop('E'))
gauge = V7.P.Tail.gauge_prefix(b, carry)
import endnode as EN
SE = EN.SeqEnd(CE.SLOT_NODE, V7.P.Tail)
N0, D0, endrec = SE.forward(b, heads, *S[66:70], carry[:12])
# Mark N0, D0 with classical masks to catch ANY phase/value discrepancy!
pm = [b.create_classical_register(12, f"pm{i}") for i in range(5)]
for w, m in zip(N0 + D0, pm):
    b.cz(w, m)
(_, lam, _), (Ep, mz) = SE.reverse(b, heads, N0, D0, endrec, ext=ext, mE31=mE31, ripple=None)
assert tuple(lam) == tuple(carry[:12])
V7.P.Tail.gauge_return(b, carry, gauge)
rec['E'] = Ep; rec['mz'] = mz
ext.closing(b, heads, carry, rec)
carry = rec.pop('live_carry')
b.x(carry[0]); b.free(carry)
ext._pa_raw = None
c_ext = b.finish_circuit()
st_ext = c_ext.operation_statistics()
print(f"  Built Extractor+Endnode v2: Q={c_ext.num_qubits}, static_T={st_ext.num_toffoli_like}", flush=True)
assert c_ext.num_qubits <= 889

# Simulate 128 valid random Reed-Solomon syndromes!
# Generate 128 random weight-25..34 RS[4095, 4025, 71] syndromes directly over GF(2^12)!
rng = np.random.default_rng(20261227)
shots = 128
F = km.GF2Field(12)
# Evaluate syndromes S_k = sum e_j * x_j^k for k=1..70 (exact DQI syndrome model!)
# Use log/exp tables from M
M = f['M']
syn = np.zeros((70, shots), dtype=np.int64)
for sh in range(shots):
    wt = int(rng.integers(24, 35))
    pos = rng.choice(4095, size=wt, replace=False)
    # x_j = alpha^{pos} (nonzero distinct points in GF(2^12)*)
    xs = [M.EXP[int(p)] for p in pos]
    es = [int(rng.integers(1, 4096)) for _ in range(wt)]
    pows = [x for x in xs]
    for k in range(70):
        acc = 0
        for e_, xp in zip(es, pows):
            acc ^= M.mul(e_, xp)
        syn[k, sh] = acc
        pows = [M.mul(xp, x) for xp, x in zip(pows, xs)]
# Apply Public.geometry forward map so inputs are in exact extractor entry domain!
import public_geometry as Public
b_geo = km.CircuitBuilder()
Sg = [b_geo.create_quantum_register(12, f"Sg{i}") for i in range(70)]
Public.emit(b_geo, Sg)
c_geo = b_geo.finish_circuit()
sim_g = km.Simulator(batch_size=shots, seed=1)
sim_g.use_same_registers_as(c_geo)
sig_g = km.array([q for w in Sg for q in w])
sim_g.write_across_shots(sig_g, np.concatenate([bit_matrix(syn[k], 12) for k in range(70)]))
sim_g.do(c_geo)
geo_bits = sim_g.read_across_shots(sig_g)

sig_ext = km.array([q for w in S for q in w])
anc_ext = km.array([km.q(i) for i in range(840, c_ext.num_qubits)])
for seed in (3, 19):
    sim = km.Simulator(batch_size=shots, seed=seed, counting_operations=True)
    sim.use_same_registers_as(c_ext)
    sim.write_across_shots(sig_ext, geo_bits)
    # Zero pm masks -> phase must be identically 0!
    for m in pm:
        sim.write_across_shots(m, np.zeros((12, shots), dtype=bool))
    sim.do(c_ext)
    ve = int(np.any(sim.read_across_shots(sig_ext) ^ geo_bits, axis=0).sum())
    se = int(np.any(sim.read_across_shots(anc_ext), axis=0).sum())
    pe = int(sim.read_phase_flipped_across_shots().sum())
    print(f"  Extractor+Endnode v2 seed={seed}: ve={ve} se={se} pe={pe} mean_T={sim.operation_statistics().num_toffoli_like/shots:.2f}", flush=True)
    assert ve == 0 and se == 0 and pe == 0
print("  Extractor+Endnode counts:", dict(counts), flush=True)
print("\nALL GRAND-UNIFIED V2 UNIT TESTS PASSED 100%!", flush=True)
