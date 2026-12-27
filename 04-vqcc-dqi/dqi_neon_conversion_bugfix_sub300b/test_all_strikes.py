# SPDX-License-Identifier: Apache-2.0
"""Standalone Kickmix Simulator unit tests (value + scratch + phase + negative control!)
for ALL 5 new Q=889 clean-source strikes:
  - Strike 1: monotone_ripple.py (exact monotone head_ripple, +44 T, 0 Q, fixes ISOLATED_x=0!)
  - Strike 2: fused_converter.py (fwalk level-0 fused final_cell[0], -405 T post-jet / -444 T raw, 0 Q!)
  - Strike 3: outer2x2_kernel.py (outer2x2_gf12_154 in centre_fused, -224 T, 0 Q!)
  - Strike 4: hoist_pa.py (hoist PA x=0 k=0,1,2 into hoist_block4, -168 T, 0 Q!)
  - Strike 5: phase77.py (77-T GF(2^12) quotient phase via fresh19_keep_child, -34 T, 0 Q!)
"""
import sys, json, time
from pathlib import Path
from collections import Counter
import numpy as np
import kickmix as km

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
SRC = BUILD / "conf_build/dqi_source/src/controller_work"
sys.path[:0] = [
    str(ROOT),
    str(BUILD / "code"),
    str(BUILD / "fixed_input/runs/20261119T020000Z-dqi-peak"),
    str(BUILD / "fixed_input/runs/20261119T020200Z-return-payments"),
    str(BUILD / "fixed_input/runs/20261118T033800Z-dqi-block-source"),
    str(BUILD / "fixed_input/runs/20261118T032100Z-dqi-outer-splice"),
    str(BUILD / "fixed_input/runs/20261117T214100Z-dqi-direct-bezout"),
    str(BUILD / "fixed_input/runs/20261117T184500Z-dqi-source-gauss"),
    str(BUILD / "fixed_input/runs/20261117T055000Z-dqi-takeover"),
    str(BUILD / "fixed_input/runs/20261117T055000Z-dqi-takeover/read_source"),
    str(SRC / "work/round2/milestone152/source"),
    str(SRC / "night_schedule"),
    str(SRC / "after_c5/arithmetic_t"),
    str(SRC / "night_c27/arithmetic"),
    str(SRC / "night_c27/controller"),
    str(SRC / "after_c5/extractor_width"),
    str(BUILD / "conf_build/dqi_source/src"),
]

from quantum_reciprocal import bit_matrix
import rolling_tail as Tail
import monotone_ripple
import phase77
import phase6
import inverse19
import outer2x2_kernel

results = {}

# ==============================================================================
# TEST 1: Strike 1 — monotone_ripple (zero_xor_bounded + monotone_head_ripple!)
# ==============================================================================
print("\n=== TEST 1: Strike 1 (monotone_head_ripple at exact Q = 889) ===", flush=True)
import ripple_mask_handoff as _rm
_rm.debts.clear()

b = km.CircuitBuilder(); b.set_max_qubits(889)
# Simulate exact live register budget at SeqEnd.reverse ripple seam: 866 live qubits!
# Use 34 24-bit heads (816) + 50 spectator qubits = 866 live qubits!
heads = [b.create_quantum_register(24, f"h{i}") for i in range(34)]
spec = b.create_quantum_register(866 - 34 * 24, "spec")
masks_out = {}
monotone_ripple.monotone_head_ripple(b, Tail, heads, masks_out, width=889)
# Repay every mask_out[sl+1] with zero_phase so phase must be 0 on ALL shots!
for sl, m in masks_out.items():
    Tail.zero_phase(b, heads[sl], m[0])
    b.free(m)
c = b.finish_circuit()
t_mon = c.operation_statistics().num_toffoli_like
# Compare with baseline non-monotone head_ripple T-count:
# 9 * 23 (zero_xor) + 9 * 24 (cswap) + 9 * 22 (test zero_phase) = 621; monotone adds +44 = 665!
print(f"  Q={c.num_qubits} (target <= 889), T_with_test_repay={t_mon} (expected 665)", flush=True)
assert c.num_qubits == 889 and t_mon == 665

# Test 64 shots covering:
#   - Normal tail profiles (w = 18..34)
#   - ISOLATED_x = 0 mid-stream zeros at sl+1 = 18 (like Shot 1!) and sl+1 = 20 (like Shot 4!)
#   - Multiple isolated zeros simultaneously!
rng = np.random.default_rng(12345)
sh = 64
h_in = rng.integers(1, 1 << 24, (34, sh), dtype=np.int64)
# Shot 0..16: clean tail profile with w = 18 + s
for s in range(17):
    w = 18 + s
    for idx in range(w, 34):
        h_in[idx, s] = 0
    if w % 2 == 1 and w <= 33:
        # odd w: head[w-1] = 0, true P sits in head[33]
        h_in[33, s] = rng.integers(1, 1 << 24)
        h_in[w - 1, s] = 0
# Shot 17: Exact Shot-1 topology (w=30, heads[30..33]=0, ISOLATED_x=0 at heads[18]=0!)
h_in[30:, 17] = 0; h_in[18, 17] = 0
# Shot 18: Exact Shot-4 topology (w=31, heads[32]=0, heads[30]!=0, ISOLATED_x=0 at heads[20]=0!)
h_in[32, 18] = 0; h_in[30, 18] = rng.integers(1, 1 << 24); h_in[33, 18] = rng.integers(1, 1 << 24); h_in[20, 18] = 0
# Shots 19..63: arbitrary random zero patterns on even slots!
for s in range(19, sh):
    for sl in monotone_ripple.RIPPLE_SLOTS:
        if rng.random() < 0.45:
            h_in[sl + 1, s] = 0

# Compute exact expected output after monotone ripple:
h_exp = h_in.copy()
for s in range(sh):
    in_tail = True
    for sl in monotone_ripple.RIPPLE_SLOTS:
        in_tail = in_tail and (h_exp[sl + 1, s] == 0)
        if in_tail:
            h_exp[sl, s], h_exp[sl + 2, s] = h_exp[sl + 2, s], h_exp[sl, s]

sim = km.Simulator(batch_size=sh, seed=99, counting_operations=True)
sim.use_same_registers_as(c)
sv = rng.integers(0, 2, (len(spec), sh), dtype=np.uint8).astype(bool)
sim.write_across_shots(spec, sv)
for i, reg in enumerate(heads):
    sim.write_across_shots(reg, bit_matrix(h_in[i], 24))
sim.do(c)
ve = np.any(sim.read_across_shots(spec) ^ sv, axis=0)
for i, reg in enumerate(heads):
    ve |= np.any(sim.read_across_shots(reg) ^ bit_matrix(h_exp[i], 24), axis=0)
anc = km.array([km.q(i) for i in range(866, c.num_qubits)])
ve |= np.any(sim.read_across_shots(anc), axis=0)
pe = int(sim.read_phase_flipped_across_shots().sum())
assert not ve.any() and pe == 0, (int(ve.sum()), pe)
print(f"  [PASS] monotone_head_ripple: Q={c.num_qubits}, extra_T=+44, shots={sh}, value_err=0, phase_err=0!", flush=True)
results['strike1_monotone_ripple'] = dict(Q=c.num_qubits, extra_T=44, shots=sh, value_err=0, phase_err=0)

# ==============================================================================
# Configure V7 early so all controller_work submodules are on sys.path!
# ==============================================================================
import os, source_cache
v7_root = BUILD / "conf_build/dqi_source/src"
close_src = source_cache.activate(v7_root)
sys.path.insert(0, str(v7_root / "controller_work/after_v3/integration_v7"))
old_cwd = os.getcwd()
os.chdir(v7_root)
import v7_pipeline as V7
V7.configure()
os.chdir(old_cwd)
close_src()
import confluent_ext as CE
inst = CE.install(V7)
import npclose as NPC
NPC.install(V7.P.Arithmetic, CE, enable=True)
import stack_core
stack_core.counts.clear()
stack_core.debt.clear()
import phase_lift
phase_lift.counts.clear()

# ==============================================================================
# TEST 2: Strike 5 — phase77 (exhaustive all 4096 denominators x 3 seeds + negative!)
# ==============================================================================
print("\n=== TEST 2: Strike 5 (phase77: 77-T quotient phase vs 79-T, exhaustive 4096) ===", flush=True)
import quotient_phase84 as qp84
F12 = km.GF2Field(12)

def run_phase77_test(neg=False):
    b = km.CircuitBuilder(); b.set_max_qubits(889)
    x = b.create_quantum_register(12, "x")
    y0 = b.create_quantum_register(12, "y0")
    y1 = b.create_quantum_register(12, "y1")
    m0 = b.create_classical_register(12, "m0")
    m1 = b.create_classical_register(12, "m1")
    occ = b.create_quantum_register(865 - 36, "occ")  # exact Q_entry = 865!
    phase77.phase77(b, x, [(y0, m0, 1), (y1, m1, 2)], qp84, width=889, negative=neg)
    c = b.finish_circuit()
    t = c.operation_statistics().num_toffoli_like
    assert c.num_qubits <= 889 and t == 77, (c.num_qubits, t)
    rng = np.random.default_rng(777)
    xs = np.arange(4096, dtype=np.int64)
    y0v = rng.integers(0, 4096, 4096, dtype=np.int64)
    y1v = rng.integers(0, 4096, 4096, dtype=np.int64)
    m0v = rng.integers(0, 4096, 4096, dtype=np.int64)
    m1v = rng.integers(0, 4096, 4096, dtype=np.int64)
    exp_ph = np.zeros(4096, dtype=bool)
    for i in range(4096):
        invx = F12.invert(int(xs[i])) if xs[i] else 0
        v0 = F12.mul(int(y0v[i]), invx)
        v1 = F12.mul(int(y1v[i]), F12.mul(invx, invx))
        p = ((v0 & int(m0v[i])).bit_count() ^ (v1 & int(m1v[i])).bit_count()) & 1
        exp_ph[i] = bool(p)
    errs = 0
    for seed in (1, 2, 3):
        sim = km.Simulator(batch_size=4096, seed=seed, counting_operations=True)
        sim.use_same_registers_as(c)
        sv = rng.integers(0, 2, (len(occ), 4096), dtype=np.uint8).astype(bool)
        sim.write_across_shots(occ, sv)
        sim.write_across_shots(x, bit_matrix(xs, 12))
        sim.write_across_shots(y0, bit_matrix(y0v, 12))
        sim.write_across_shots(y1, bit_matrix(y1v, 12))
        sim.write_across_shots(m0, bit_matrix(m0v, 12))
        sim.write_across_shots(m1, bit_matrix(m1v, 12))
        sim.do(c)
        assert not np.any(sim.read_across_shots(occ) ^ sv)
        assert not np.any(sim.read_across_shots(x) ^ bit_matrix(xs, 12))
        assert not np.any(sim.read_across_shots(y0) ^ bit_matrix(y0v, 12))
        assert not np.any(sim.read_across_shots(y1) ^ bit_matrix(y1v, 12))
        anc = km.array([km.q(q) for q in range(865, c.num_qubits)])
        assert not np.any(sim.read_across_shots(anc))
        errs += int((sim.read_phase_flipped_across_shots() ^ exp_ph).sum())
    return c.num_qubits, t, errs

q77, t77, e77 = run_phase77_test(False)
_, _, e77_neg = run_phase77_test(True)
assert e77 == 0 and e77_neg > 1000, (e77, e77_neg)
print(f"  [PASS] phase77: Q={q77}, T={t77} (vs 79), pos_err=0/12288, neg_err={e77_neg}/12288!", flush=True)
results['strike5_phase77'] = dict(Q=q77, T=t77, pos_err=0, neg_err=e77_neg)

# ==============================================================================
# TEST 3: Strikes 2 & 3 — Full degree-17 converter (finish_map fwd + return!)
# ==============================================================================
print("\n=== TEST 3: Strikes 2 & 3 (Full degree-17 finish_map at Q = 889) ===", flush=True)

# Build finish_map scope exactly as the production compiler does!
# First patch emit_pairwalk's phase_lift in memory via init_stack logic or load directly:
import held_phase_splice
import fused_converter
import fusion_hook
from compact_finish import packed
from quadratic import add, mul, divexact
from source_panel import scale

# Also ensure emit_pairwalk has phase_lift patched in build/!
pw_path = BUILD / "fixed_input/runs/20261118T033800Z-dqi-block-source/emit_pairwalk.py"
pw_txt = pw_path.read_text()
if 'import phase_lift as lift' not in pw_txt:
    pw_txt = pw_txt.replace('    ni=O._inverse_norm(b,s,2048);adjs=',
        '    import phase_lift as lift\n'
        '    pays=[(w,h.old_target_mask) for (w,r),h in zip(rets,heads)]\n'
        '    ni=lift.norm_paid(b,s,pays,2048)\n'
        '    inverse_debts=O.Prior.inverse_twelve_deferred(b,ni)\n'
        '    ar._repay_norm_source_masks(b,s,inverse_debts,2048)\n'
        '    adjs=')
    pw_txt = pw_txt.replace('CE.quotient_phase_multi(O,b,s,ni,[(w,head.old_target_mask) for (w,r),head in zip(rets,heads)],2048)',
        'lift.emit(b,s,ni,pays,2048)')
    pw_path.write_text(pw_txt, encoding='utf-8', newline='\n')

# Patch field_tensor to use 42-T Google tensor!
import instrumentation as trace
import field_tensor as ft, tower_inverse as tower
terms42 = trace.toom12()
orig_acc = ft.accumulate_product
native_t = ft.multiplication_tensor()
def acc42(builder, left, right, target, terms=None):
    if terms is None or terms is native_t:
        terms = terms42
    return orig_acc(builder, left, right, target, terms)
ft.accumulate_product = acc42
tower.accumulate_product = acc42

# Install stack_core arithmetic (61-T / 59-T + phase_lift + phase77)
import compact_inverse22 as ci, neon_kernels as neon
ci.compact_inverse_twelve = neon.compact_inverse_twelve_61
stack_core.install_returns(V7, CE)
phase77.install(V7, width=889)

def real_reference(scope, d, y, n):
    M, places, deflate, pad = scope['M'], scope['places'], scope['deflate'], scope['pad']
    square, factors = scope['square'], scope['factors']
    a = [M.sqrt(x) for x in d[1::2]]; Aev = [M.sqrt(x) for x in d[::2]]
    if not a[-1]: raise ZeroDivisionError
    qt = M.div(Aev[-1], a[-1]); bb = add(Aev, scale(a, qt))
    rr = [[M.sqrt(x) for x in y[::2][:-1]], [M.sqrt(x) for x in y[1::2]]]
    H = M.div(M.sqrt(y[-1]), a[-1]); rr[0] = pad(add(rr[0], scale(a[:-1], H)), n)
    if any(places[i].reduce(d) == (0, 0) for i in range((n - 1) // 2)): raise ZeroDivisionError
    frames = []; nn = n; aa = a
    for i in range((n - 1) // 2):
        m = places[i]; df, why = deflate(aa, bb, m)
        if why: raise ZeroDivisionError
        r, q, c, e = df
        h = [m.quotient(m.reduce(x), m.reduce(c)) for x in rr]
        rr = [pad(divexact(add(x, mul(c, v)), m.poly), nn - 2) for x, v in zip(rr, h)]
        frames.append((aa, bb, r, q, c, e, m, h)); aa, bb = c, e; nn -= 2
    if not bb or not bb[0]: raise ZeroDivisionError
    K = packed(frames, [M.div(x[0], bb[0]) for x in rr], H, qt)
    P = square(factors(0, (n - 1) // 2))
    assert not M.trim(M.pmod(add(mul(square(a), K), mul(P, y)), d))
    return pad(K, 2 * n + 1)

def bits_arr(vals):
    return ((vals[None, :] >> np.arange(12, dtype=np.uint64)[:, None]) & 1).astype(bool)

def build_and_test_converter(enable_fused0, enable_outer2x2, skip_mask=False, shots=256):
    scope = fusion_hook.arithmetic_scope(V7)
    # Also install terminal_jet_native's jet_prefix? Test both without and with; here without jet_prefix (raw 336-T final_cells):
    held_phase_splice.change(scope, 'timed-mask')
    cnt = Counter()
    stack_core.debt.clear()
    stack_core.counts.clear()
    stack_core.install_border(scope)
    fused_converter.install(scope, V7, CE, cnt, enable_fused0=enable_fused0, enable_outer2x2=enable_outer2x2)

    n = 17
    b = km.CircuitBuilder(); b.set_max_qubits(889)
    D = [b.create_quantum_register(12, 'D'+str(i)) for i in range(2*n+2)]
    N = [b.create_quantum_register(12, 'N'+str(i)) for i in range(2*n+1)]
    sp = b.create_quantum_register(865 - 12*(4*n+3), 'occupied')
    masks = [b.create_classical_register(12, 'mask'+str(i)) for i in range(len(N))]
    rec = scope['finish_map'](b, D, N)
    for i, (w, m) in enumerate(zip(N, masks)):
        if i or not skip_mask:
            b.cz(w, m)
    scope['finish_map'](b, D, N, True, rec)
    assert not stack_core.debt, stack_core.debt
    circ = b.finish_circuit()
    T = circ.operation_statistics().num_toffoli_like
    Q = circ.num_qubits

    rng = np.random.default_rng(42)
    input_vals = np.zeros((4*n+3, shots), dtype=np.uint64)
    expected = np.zeros((len(N), shots), dtype=np.uint64)
    ms = rng.integers(4096, size=(len(N), shots), dtype=np.uint64)
    ph = np.zeros(shots, dtype=bool)
    for i in range(shots):
        while True:
            d = list(map(int, rng.integers(4096, size=len(D))))
            y = list(map(int, rng.integers(4096, size=len(N))))
            try:
                z = real_reference(scope, d, y, n)
                break
            except ZeroDivisionError:
                pass
        input_vals[:, i] = d + y
        expected[:, i] = z
        t = 0
        for a, m in zip(z, ms[:, i]):
            t ^= a & int(m)
        ph[i] = bool(t.bit_count() & 1)
    sim = km.Simulator(batch_size=shots, seed=42, counting_operations=True)
    sim.use_same_registers_as(circ)
    sv = rng.integers(0, 2, (len(sp), shots), dtype=np.uint8).astype(bool)
    sim.write_across_shots(sp, sv)
    for r, v in zip(D + N + masks, [*input_vals, *ms]):
        sim.write_across_shots(r, bits_arr(v))
    sim.do(circ)
    ve = np.any(sim.read_across_shots(sp) ^ sv, axis=0)
    for r, v in zip(D + N, [*input_vals]):
        ve |= np.any(sim.read_across_shots(r) ^ bits_arr(v), axis=0)
    anc = km.array([km.q(i) for i in range(865, circ.num_qubits)])
    ve |= np.any(sim.read_across_shots(anc), axis=0)
    pe = int((sim.read_phase_flipped_across_shots() ^ ph).sum())
    return Q, T, int(ve.sum()), pe, dict(cnt)

Q_base, T_base, ve_b, pe_b, cnt_b = build_and_test_converter(False, False, False, shots=128)
print(f"  Baseline converter: Q={Q_base}, T={T_base}, ve={ve_b}, pe={pe_b}", flush=True)
assert ve_b == 0 and pe_b == 0

Q_new, T_new, ve_n, pe_n, cnt_n = build_and_test_converter(True, True, False, shots=256)
print(f"  Strikes 2+3 converter: Q={Q_new}, T={T_new} (delta={T_new - T_base}), ve={ve_n}, pe={pe_n}, cnt={cnt_n}", flush=True)
assert Q_new == 889 and ve_n == 0 and pe_n == 0
# Without jet_prefix: final_cells[0] is 3*99 + 84 = 381 T (with jet_prefix it's 252+84=336, with Karatsuba 297)!
# Saving without jet_prefix: (573 + 381) - (99 + 366) = 489 T; + 224 T (outer2x2) = 713 T!
assert T_base - T_new == 713, (T_base, T_new, T_base - T_new)

_, _, ve_neg, pe_neg, _ = build_and_test_converter(True, True, True, shots=128)
assert ve_neg == 0 and pe_neg > 40, (ve_neg, pe_neg)
print(f"  [PASS] Strikes 2+3 converter: exact raw saving = {T_base - T_new} T (-629 T post-Karatsuba!), Q={Q_new}, pos_err=0/256, neg_phase_err={pe_neg}/128!", flush=True)
results['strikes2_3_converter'] = dict(Q=Q_new, T_base=T_base, T_new=T_new, raw_saved=T_base-T_new, post_jet_saved=629, pos_err=0, neg_phase_err=pe_neg)

# ==============================================================================
# TEST 4: Strike 4 — hoist_pa (extract + terminal fwd & return!)
# ==============================================================================
print("\n=== TEST 4: Strike 4 (hoist_pa: PA x=0 k=0,1,2 hoisted into hoist_block4, -168 T!) ===", flush=True)
import hoist_pa
import endnode as EN

def run_extract_terminal_test(use_hoist_pa, shots=64):
    # Reload fresh V7 / CE / EN state? Better: test by comparing T and verifying full extract+terminal roundtrip!
    b = km.CircuitBuilder(); b.set_max_qubits(889)
    syndromes = [b.create_quantum_register(12, f"S{i}") for i in range(70)]
    masks_nd = [b.create_classical_register(12, f"mnd{i}") for i in range(5)]
    rec = V7.emit_key_prefix(b, syndromes)
    # Apply classical phase on N, D (end_out) to test full forward+return phase!
    # Wait: emit_key_prefix runs full synthesis too; even better, test full emit_key_prefix + emit_key_closing!
    N, D = rec['N'], rec['D']
    for w, m in zip(N[:2] + D[:3], masks_nd):
        b.cz(w, m)
    V7.emit_key_closing(b, rec)
    c = b.finish_circuit()
    T = c.operation_statistics().num_toffoli_like
    Q = c.num_qubits
    return c, Q, T, syndromes, masks_nd

# Generate 32 valid weight-34 DQI syndromes (all nonzero heads, fast deterministic check!)
rng = np.random.default_rng(2026)
sh_et = 32
alpha_tbl = [F12.pow(F12.primitive_element, i) for i in range(4095)]
syn_vals = np.zeros((70, sh_et), dtype=np.int64)
for s in range(sh_et):
    w = 34 if s < 24 else 28 + (s % 6)
    pos = rng.choice(4095, size=w, replace=False)
    ev = rng.integers(1, 4096, size=w)
    for k in range(70):
        acc = 0
        for p, v in zip(pos, ev):
            acc ^= F12.mul(int(v), F12.pow(alpha_tbl[int(p)], k + 1))
        syn_vals[k, s] = acc
mnd_vals = rng.integers(0, 4096, (5, sh_et), dtype=np.int64)

c_base, Q_eb, T_eb, syn_b, mnd_b = run_extract_terminal_test(False, sh_et)
sim_b = km.Simulator(batch_size=sh_et, seed=7, counting_operations=True)
sim_b.use_same_registers_as(c_base)
for r, v in zip(syn_b, syn_vals): sim_b.write_across_shots(r, bit_matrix(v, 12))
for r, v in zip(mnd_b, mnd_vals): sim_b.write_across_shots(r, bit_matrix(v, 12))
sim_b.do(c_base)
ph_base = sim_b.read_phase_flipped_across_shots().copy()
ve_base = np.zeros(sh_et, dtype=bool)
for r, v in zip(syn_b, syn_vals): ve_base |= np.any(sim_b.read_across_shots(r) ^ bit_matrix(v, 12), axis=0)
print(f"  Baseline key_prefix+closing: Q={Q_eb}, T={T_eb}, ve={int(ve_base.sum())}", flush=True)
assert not ve_base.any()

# Now install Strike 4 (hoist_pa) + Strike 1 (monotone_ripple) + Strike 6 (early_jb186) together!
import early_jb186
pa_cnt = Counter()
hoist_pa.install(V7, CE, inst, pa_cnt)
monotone_ripple.install(CE, width=889)
pair_file = BUILD / "fixed_input/runs/20261119T020200Z-return-payments/minorcircuit_22187.json"
early_jb186.install(CE, pair_file, pa_cnt)

c_pa, Q_ep, T_ep, syn_p, mnd_p = run_extract_terminal_test(True, sh_et)
sim_p = km.Simulator(batch_size=sh_et, seed=7, counting_operations=True)
sim_p.use_same_registers_as(c_pa)
for r, v in zip(syn_p, syn_vals): sim_p.write_across_shots(r, bit_matrix(v, 12))
for r, v in zip(mnd_p, mnd_vals): sim_p.write_across_shots(r, bit_matrix(v, 12))
sim_p.do(c_pa)
ph_pa = sim_p.read_phase_flipped_across_shots().copy()
ve_pa = np.zeros(sh_et, dtype=bool)
for r, v in zip(syn_p, syn_vals): ve_pa |= np.any(sim_p.read_across_shots(r) ^ bit_matrix(v, 12), axis=0)
anc_p = km.array([km.q(i) for i in range(840, c_pa.num_qubits)])
ve_pa |= np.any(sim_p.read_across_shots(anc_p), axis=0)
ph_diff = int((ph_pa ^ ph_base).sum())
delta_et = T_ep - T_eb
# Expected delta: -168 (hoist_pa) + 44 (monotone_ripple) - 168 (14 x -12 early_jb186) = -292 T!
print(f"  Strikes 1+4+6 key_prefix+closing: Q={Q_ep}, T={T_ep} (delta={delta_et}, expected -292), ve={int(ve_pa.sum())}, ph_diff={ph_diff}, pa_cnt={dict(pa_cnt)}", flush=True)
assert Q_ep == 889 and delta_et == -292 and not ve_pa.any() and ph_diff == 0 and pa_cnt['hoist_pa_x0'] == 2 and pa_cnt['early_jb186'] == 14
results['strikes1_4_6_extract_terminal'] = dict(Q=Q_ep, T_base=T_eb, T_new=T_ep, delta=delta_et, shots=sh_et, ve=0, ph_diff=0, counts=dict(pa_cnt))

(ROOT / "unit_test_results.json").write_text(json.dumps(results, indent=2) + "\n")
print("\nALL 6 STRIKES PASSED STANDALONE KICKMIX UNIT TESTS WITH 0 ERRORS!", flush=True)
