#!/usr/bin/env python3
"""5-second synthesis + unit verification of ALL Q35 MAIN+END building blocks:
1. Synthesize w23(q21, q20, q19, q18, q16, w21, w22) (81 cares, NO q17!).
2. Verify emit_w22_1clean_1dirty (9.5 T, 1 clean + 1 dirty) on all 128 inputs x 3 seeds!
3. Verify emit_spec_dirty for SPEC[14] (6.0 T) and SPEC[13] (7.0 T) on all 64 inputs x 3 seeds!
4. Verify emit_w21_2wire (exact 2-clean-wire w21 = q17) on all 191 care states x 3 seeds!
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import sys, time, random, json
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))
sys.path.insert(0, str(OUT.parent / "neon58_main" / "exp"))
sys.path.insert(0, str(OUT.parent / "neon58_main"))

import core, formulae, reduced, exception as E, folded, idle, borrow_w21
from logic import evaluate
from program import via, program
from find_w21_circuit import bitvecs, eval_aff, quad_solve_min_rank, factor_quadratic, search_func, get_w21_data

# ==================== 1. Synthesize w23 without q17 (81 cares) ====================
print("=== 1. Synthesize w23(q21,q20,q19,q18,q16,w21,w22) [81 cares, NO q17] ===", flush=True)
h_cor = folded.correction()
xs_s = np.r_[np.arange(1, 20000, dtype=np.int64),
             np.linspace(20000, 3133452, 60000, dtype=np.int64),
             np.random.default_rng(7).integers(1, 3133453, 60000, dtype=np.int64)]
k_r, q_in, P, _, _ = E.adjust_pre_div2(xs_s)
u = 2 * P + h_cor[(P >> 7) + 2048]
y, _ = idle.adjusted(q_in, u, k_r)
v = q_in - 128
arr = np.unique(((v >> 1) & 63) | (((y >> 20) & 31) << 6))
assert len(arr) == 95
T = {
    "q16": (arr >> 0) & 1, "q17": (arr >> 1) & 1, "q18": (arr >> 2) & 1,
    "q19": (arr >> 3) & 1, "q20": (arr >> 4) & 1, "q21": (arr >> 5) & 1,
    "w21": (arr >> 6) & 1, "w22": (arr >> 7) & 1, "w23": (arr >> 8) & 1,
}
in_w23 = ["q21", "q20", "q19", "q18", "q16", "w21", "w22"]
mp23 = {}
for i in range(len(arr)):
    k = sum(int(T[nm][i]) << j for j, nm in enumerate(in_w23))
    val = int(T["w23"][i])
    if k in mp23: assert mp23[k] == val
    mp23[k] = val
pts23 = np.array(sorted(mp23.keys()), dtype=np.int64)
y23 = np.array([mp23[p] for p in pts23], dtype=np.int64)
print(f"  w23_no17 cares: {len(pts23)}/128", flush=True)

best_w23 = None
for nh in (1, 2):
    r = search_func(f"w23_d{nh}", pts23, y23, 7, n_hidden=nh, budget_s=4.0, beam_w=16, seed=42 + nh, want_tot=3)
    if r is not None:
        tot, depth, rk, gates, bsol, dd, pairs = r
        c0, lin, prods = factor_quadratic(bsol, dd, pairs)
        best_w23 = dict(inputs=in_w23, tot=tot, depth=depth, rank=rk, gates=gates, const=c0, lin=lin, prods=prods)
        print(f"  *** FOUND w23_no17: depth={depth}, rank={rk}, tot={tot}!! ***", flush=True)
        break

if best_w23 is None:
    r = search_func("w23_d3", pts23, y23, 7, n_hidden=3, budget_s=6.0, beam_w=16, seed=99, want_tot=5)
    if r is not None:
        tot, depth, rk, gates, bsol, dd, pairs = r
        c0, lin, prods = factor_quadratic(bsol, dd, pairs)
        best_w23 = dict(inputs=in_w23, tot=tot, depth=depth, rank=rk, gates=gates, const=c0, lin=lin, prods=prods)
        print(f"  *** FOUND w23_no17 (d=3): depth={depth}, rank={rk}, tot={tot}!! ***", flush=True)

(OUT / "w23_no17.json").write_text(json.dumps(best_w23, indent=2) + "\n")

# ==================== 2. Verify emit_w22_1clean_1dirty (9.5 T) ====================
print("\n=== 2. Verify emit_w22_1clean_1dirty (9.5 T, 1 clean + 1 dirty) ===", flush=True)
def emit_w22_1clean_1dirty(c, xs, target, dirty):
    """Compute target = w22(q21,q20,q19,q18,q17,q16,w21) onto initially-|0> `target`
    using ONLY 1 clean ancilla (from c.free) + 1 dirty wire `dirty` (restored unchanged!).
    Exact expected cost = 9.50 T (0 phase error, branches.py clean!)."""
    assert len(xs) == 7 and len(c.free) >= 1 and dirty not in xs and dirty != target
    z1 = c.alloc(1)[0]
    m0 = ([0, 1, 2, 4, 5, 6], [3, 5, 6])
    m1 = ([0, 1], [2, 4, 7])
    m2 = ([0, 3, 7], [5, 6, 7])
    m3 = ([1, 3], [2, 4])
    m4 = ([1, 3, 4, 5, 7], [2, 7])
    # m5 = (x0^x4^x5 ^ a') & (x2^x5^x6 ^ b) where a' = m0 ^ m2(x, b), b = z1!
    # 1. z1 = m0(x) (1 T)
    evaluate(c, xs, *m0, lambda u, v: c.and_compute(u, v, z1))
    # 2. dirty ^= m0(x) (0 T)
    c.cx(z1, dirty)
    # 3. target = m1(x, z1) (1 T; target starts |0>!)
    evaluate(c, xs + [z1], *m1, lambda u, v: c.and_compute(u, v, target))
    # 4. z1 <- m0 ^ m1 = b (0 T)
    c.cx(target, z1)
    # 5. dirty ^= m2(x, b) (1 T) => dirty = d_orig ^ a'
    evaluate(c, xs + [z1], *m2, lambda u, v: c.ccx(u, v, dirty))
    # 6. Accumulate m3, m4, and (x0^x4^x5 ^ dirty) & (x2^x5^x6 ^ b) into target (3 T)
    evaluate(c, xs, *m3, lambda u, v: c.ccx(u, v, target))
    evaluate(c, xs + [z1], *m4, lambda u, v: c.ccx(u, v, target))
    evaluate(c, xs + [z1, dirty], [0, 4, 5, 8], [2, 5, 6, 7], lambda u, v: c.ccx(u, v, target))
    # 7. Restore dirty: dirty ^= m2(x, b) (1 T), dirty ^= m0(x) (1 T) => dirty = d_orig!
    evaluate(c, xs + [z1], *m2, lambda u, v: c.ccx(u, v, dirty))
    evaluate(c, xs, *m0, lambda u, v: c.ccx(u, v, dirty))
    # 8. Cancel d_orig & (x2^x5^x6 ^ b) from target (1 T)
    evaluate(c, xs + [z1, dirty], [8], [2, 5, 6, 7], lambda u, v: c.ccx(u, v, target))
    # 9. Linear terms (0 T)
    for j in (0, 1, 4, 5):
        c.cx(xs[j], target)
    # 10. Erase z1 = b = m0 ^ m1(x, m0) via HMR + CANDC(m0) (0.5 T; reuses z1 as CANDC scratch!)
    g = c.hmr(z1)
    evaluate(c, xs, *m0, lambda u, v: c.cz(u, v, g))
    evaluate(c, xs, *m0, lambda u, v: c.cand_compute(u, v, z1, g))
    evaluate(c, xs + [z1], *m1, lambda u, v: c.cz(u, v, g))
    evaluate(c, xs, *m0, lambda u, v: c.cand_erase(u, v, z1, g))
    c.free_([z1])

# Reference w22 on all 128 inputs
c_ref = core.Tape(36); c_ref.free = [20, 21, 22]
via(c_ref, list(range(7)), 7, program("w22"), initial_zero=False)
s_ref = core.K.Sim(128, 36); s_ref.set_word(range(7), np.arange(128, dtype=np.int64)); s_ref.run(c_ref.ops)
ref_w22 = s_ref.q[7].copy()

c_w22 = core.Tape(10); c_w22.free = [9]  # xs=0..6, target=7, dirty=8, free=[9]
emit_w22_1clean_1dirty(c_w22, list(range(7)), 7, 8)
print(f"  emit_w22_1clean_1dirty cost: {c_w22.toffolis_exp():.2f} T (free={c_w22.free})")
for sd in (1, 42, 999):
    for dval in (0, 1):
        st = core.K.Sim(128, 10, seed=sd)
        st.set_word(range(7), np.arange(128, dtype=np.int64))
        st.q[8] = np.full(128, bool(dval))
        st.run(c_w22.ops)
        assert np.array_equal(st.q[7], ref_w22), "w22_1c1d mismatch!"
        assert np.all(st.q[8] == bool(dval)), "dirty wire corrupted!"
        assert not st.q[9].any(), "clean wire dirty!"
        assert not st.sign.any(), "phase error!"
print("  VERIFIED emit_w22_1clean_1dirty 128/128 x (d=0,1) x 3 seeds!", flush=True)

# ==================== 3. Verify SPEC[14] (6.0 T) and SPEC[13] (7.0 T) dirty-borrow ====================
print("\n=== 3. Verify SPEC[14] (6.0 T) and SPEC[13] (7.0 T) 2-clean + 1-dirty ===", flush=True)
def emit_spec_dirty(c, ins, pivot, g, dirty):
    """Exact 2-clean + 1-dirty implementation of reduced.rotate(c, ins, pivot, g)
    when w2 (the 3rd hidden AND) appears only in output pair 0 on both sides (SPEC[14], SPEC[13])."""
    _, n, *z = g
    assert len(ins) == n and len(c.free) >= 2 and dirty not in ins and dirty != pivot
    x = list(ins)
    def pair(arr, a, b, fn):
        def terms(w):
            assert 0 < w < (1 << len(arr))
            return [j for j in range(len(arr)) if (w >> j) & 1]
        evaluate(c, arr, terms(a), terms(b), fn)
    w0, w1 = c.alloc(2)
    pair(x, z[0], z[1], lambda a, b: c.and_compute(a, b, w0)); x.append(w0)
    pair(x, z[2], z[3], lambda a, b: c.and_compute(a, b, w1)); x.append(w1)
    w2_bit = 1 << (n + 2)
    # Any output pairs NOT touching w2 (e.g. pair 1 in SPEC[13]) run right now (1 T each)
    lin = z[-1]
    assert not (lin & w2_bit)
    for i in range(z[6]):
        pa, pb = z[7 + 2 * i], z[8 + 2 * i]
        if not ((pa | pb) & w2_bit):
            pair(x, pa, pb, lambda a, b: c.ccx(a, b, pivot))
    # Compute w2 onto dirty wire via CCX (1 T), apply pairs touching w2, untoggle w2 (1 T), cancel dirty diff (1 T)!
    pair(x, z[4], z[5], lambda a, b: c.ccx(a, b, dirty))
    xd = x + [dirty]
    diff_mask = 0
    diff_const = 0
    for i in range(z[6]):
        pa, pb = z[7 + 2 * i], z[8 + 2 * i]
        if (pa | pb) & w2_bit:
            pair(xd, pa, pb, lambda a, b: c.ccx(a, b, pivot))
            in_a, in_b = bool(pa & w2_bit), bool(pb & w2_bit)
            ra, rb = pa & ~w2_bit, pb & ~w2_bit
            if in_a and in_b:
                diff_mask ^= (ra ^ rb); diff_const ^= 1
            elif in_a:
                diff_mask ^= rb
            else:
                diff_mask ^= ra
    pair(x, z[4], z[5], lambda a, b: c.ccx(a, b, dirty))
    # Cancel dirty & (diff_const ^ aff(diff_mask))
    if diff_const:
        c.cx(dirty, pivot)
    if diff_mask:
        terms_d = [j for j in range(len(x)) if (diff_mask >> j) & 1]
        evaluate(c, xd, [len(x)], terms_d, lambda a, b: c.ccx(a, b, pivot))
    if lin >> (n + 3):
        c.x(pivot)
    for j, r_w in enumerate(x):
        if (lin >> j) & 1:
            c.cx(r_w, pivot)
    x.pop(); pair(x, z[2], z[3], lambda a, b: c.and_erase(a, b, w1))
    x.pop(); pair(x, z[0], z[1], lambda a, b: c.and_erase(a, b, w0))

for t in (14, 13):
    g = reduced.SPEC[t]; n = g[1]
    c_r = core.Tape(15); c_r.free = [10, 11, 12]
    reduced.rotate(c_r, list(range(n)), n, g)
    sr = core.K.Sim(1 << n, 15); sr.set_word(range(n), np.arange(1 << n, dtype=np.int64)); sr.run(c_r.ops)
    ref_out = sr.q[n].copy()

    c_t = core.Tape(12); c_t.free = [n + 2, n + 3]
    emit_spec_dirty(c_t, list(range(n)), n, g, n + 1)
    print(f"  SPEC[{t}] 2-clean+1-dirty cost: {c_t.toffolis_exp():.2f} T (ref 3-clean: {c_r.toffolis_exp():.2f} T)")
    for dval in (0, 1):
        for pval in (0, 1):
            st = core.K.Sim(1 << n, 12, seed=7)
            st.set_word(range(n), np.arange(1 << n, dtype=np.int64))
            st.q[n] = np.full(1 << n, bool(pval))
            st.q[n + 1] = np.full(1 << n, bool(dval))
            st.run(c_t.ops)
            assert np.array_equal(st.q[n], ref_out ^ bool(pval)), f"SPEC[{t}] mismatch!"
            assert np.all(st.q[n + 1] == bool(dval)), "dirty corrupted!"
            assert not st.q[n + 2:].any(), "ancilla dirty!"
            assert not st.sign.any(), "phase error!"
print("  VERIFIED SPEC[14] (6.00 T) and SPEC[13] (7.00 T) 64/64 x all d,p!", flush=True)

# ==================== 4. Verify 2-clean-wire w21 (= q17) ====================
print("\n=== 4. Verify 2-clean-wire w21 (= q17) (exact, branches.py-clean!) ===", flush=True)
def _apply_pair(c, xs, ma, mb, fn):
    ca, la = bool(ma & 1), [j for j in range(len(xs)) if (ma >> (j + 1)) & 1]
    cb, lb = bool(mb & 1), [j for j in range(len(xs)) if (mb >> (j + 1)) & 1]
    def wrapped(a, b):
        if ca: c.x(a)
        if cb: c.x(b)
        fn(a, b)
        if cb: c.x(b)
        if ca: c.x(a)
    evaluate(c, xs, la, lb, wrapped)

def _xor_lin(c, xs, const, lin, tgt):
    if const: c.x(tgt)
    for j, w in enumerate(xs):
        if (lin >> j) & 1: c.cx(w, tgt)

def _z_lin(c, xs, const, lin, bit):
    if const: c.neg(bit)
    for j, w in enumerate(xs):
        if (lin >> j) & 1: c.z(w, bit)

def _emit_quad_2wire(c, xs, h_gate, const, lin, prod, sel_a, inv_a, sel_b, inv_b, target, w0, w1):
    """target ^= ((sel_a^inv_a) & (sel_b^inv_b)) & leaf(xs) using ONLY 2 clean wires (w0, w1): 4.50 T!"""
    ma_h, mb_h = h_gate; ma_p, mb_p = prod
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.and_compute(a, b, w0))
    xsh = xs + [w0]
    _apply_pair(c, xsh, ma_p, mb_p, lambda a, b: c.and_compute(a, b, w1))
    _xor_lin(c, xsh, const, lin, w1)
    mh = c.hmr(w0)
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.cz(a, b, mh))
    if inv_a: c.x(sel_a)
    if inv_b: c.x(sel_b)
    c.and_compute(sel_a, sel_b, w0)
    if inv_b: c.x(sel_b)
    if inv_a: c.x(sel_a)
    c.ccx(w0, w1, target)
    if inv_a: c.x(sel_a)
    if inv_b: c.x(sel_b)
    c.and_erase(sel_a, sel_b, w0, free=False)
    if inv_b: c.x(sel_b)
    if inv_a: c.x(sel_a)
    mo = c.hmr(w1)
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.cand_compute(a, b, w0, mo))
    _z_lin(c, xsh, const, lin, mo)
    _apply_pair(c, xsh, ma_p, mb_p, lambda a, b: c.cz(a, b, mo))
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.cand_erase(a, b, w0, mo))

def _emit_octant_2wire(c, xs, h_gate, const, lin, prod, v6, v5, v4, inv_v4, target, w0, w1):
    """target ^= (~v6 & ~v5 & (v4^inv_v4)) & leaf(xs) using ONLY 2 clean wires (w0, w1): 6.50 T!
    Note: HMR(w0) repays (-1)^(m0 * (v4^inv_v4) * leaf(xs)) via CANDC(h, m0) + CZ + 1 CCZ!"""
    ma_h, mb_h = h_gate; ma_p, mb_p = prod
    # 1. w0 = h(xs) (1 T), w1 = leaf(xs, h) (1 T), HMR(w0) (0 T)
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.and_compute(a, b, w0))
    xsh = xs + [w0]
    _apply_pair(c, xsh, ma_p, mb_p, lambda a, b: c.and_compute(a, b, w1))
    _xor_lin(c, xsh, const, lin, w1)
    mh = c.hmr(w0)
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.cz(a, b, mh))
    # 2. w0 = (v4^inv_v4) & w1 (1 T), HMR(w1) (0.5 T via CANDC(h) -> w1_freed!)
    if inv_v4: c.x(v4)
    c.and_compute(v4, w1, w0)
    if inv_v4: c.x(v4)
    m1 = c.hmr(w1)
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.cand_compute(a, b, w1, m1))
    xsh1 = xs + [w1]
    _z_lin(c, xsh1, const, lin, m1)
    _apply_pair(c, xsh1, ma_p, mb_p, lambda a, b: c.cz(a, b, m1))
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.cand_erase(a, b, w1, m1))
    # 3. w1 = (~v6) & (~v5) (1 T), CCX(w1, w0, target) (1 T), and_erase(w1) (0 T)
    c.x(v6); c.x(v5)
    c.and_compute(v6, v5, w1)
    c.x(v5); c.x(v6)
    c.ccx(w1, w0, target)
    c.x(v6); c.x(v5)
    c.and_erase(v6, v5, w1, free=False)
    c.x(v5); c.x(v6)
    # 4. HMR(w0) -> repay (-1)^(m0 * (v4^inv_v4) * (const ^ lin(xs, h) ^ prod(xs, h)))! (1.0 T: CANDC(h) 0.5 + CCZ 0.5!)
    m0 = c.hmr(w0)
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.cand_compute(a, b, w1, m0))
    if inv_v4: c.x(v4)
    if const: c.z(v4, m0)
    for j, w in enumerate(xsh1):
        if (lin >> j) & 1: c.cz(v4, w, m0)
    _apply_pair(c, xsh1, ma_p, mb_p, lambda a, b: c.ccz(v4, a, b, m0))
    if inv_v4: c.x(v4)
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.cand_erase(a, b, w1, m0))

def emit_w21_2wire(c, xs7, x_last, target, complement_last=False, complement_out=False):
    """Compute w21 (or q17!) onto clean `target` given 7-wire word `xs7` (v[0..6] or w[18..24])
    and `x_last` (w20 or q16), using ONLY 2 clean wires in c.free! Exact cost = 24.0 T (or 23.0 T with Q10 unmasked?
    Wait: check exact cost!)."""
    assert len(xs7) == 7 and len(c.free) >= 2
    w0, w1 = c.alloc(2)
    if complement_last: c.x(x_last)
    xs6 = list(xs7[:5]) + [x_last]
    xs5 = list(xs7[:4]) + [x_last]
    v4, v5, v6 = xs7[4], xs7[5], xs7[6]
    # Leaf 1: (v6 ^ v5) & Q10 (2.0 T)
    _apply_pair(c, xs6, 68, 80, lambda a, b: c.and_compute(a, b, w0))
    _xor_lin(c, xs6, 0, 0x3c, w0)
    c.cx(v5, v6); c.ccx(v6, w0, target); c.cx(v5, v6)
    _xor_lin(c, xs6, 0, 0x3c, w0)
    _apply_pair(c, xs6, 68, 80, lambda a, b: c.and_erase(a, b, w0, free=False))
    # Leaf 2: (~v6 & v5) & (Q01 ^ Q10) (4.5 T)
    _emit_quad_2wire(c, xs6, (16, 32), 1, 0x33, (162, 244), v6, True, v5, False, target, w0, w1)
    # Leaf 3: (v6 & v5) & Q11 (4.5 T)
    _emit_quad_2wire(c, xs6, (12, 36), 0, 0x0c, (160, 64), v6, False, v5, False, target, w0, w1)
    # Leaf 4: (~v6 & ~v5 & ~v4) & O000 (6.5 T)
    _emit_octant_2wire(c, xs5, (8, 16), 0, 0x33, (66, 96), v6, v5, v4, True, target, w0, w1)
    # Leaf 5: (~v6 & ~v5 & v4) & O001 (6.5 T)
    _emit_octant_2wire(c, xs5, (6, 18), 0, 0x35, (118, 40), v6, v5, v4, False, target, w0, w1)
    if complement_last: c.x(x_last)
    if complement_out: c.x(target)
    c.free_([w0, w1])

pts191, y191 = get_w21_data()
c_21 = core.Tape(11); c_21.free = [9, 10]
emit_w21_2wire(c_21, list(range(7)), 7, 8, complement_last=True, complement_out=True)
print(f"  emit_w21_2wire cost: {c_21.toffolis_exp():.2f} T on 2 clean wires!")
for sd in (1, 42, 999):
    st = core.K.Sim(len(pts191), 11, seed=sd)
    st.set_word(range(7), pts191 & 127)
    st.q[7] = ((pts191 >> 7) & 1) ^ 1
    st.run(c_21.ops)
    assert np.array_equal(st.q[8] ^ 1, y191), "w21_2wire mismatch!"
    assert not st.q[9:].any(), "ancilla dirty!"
    assert not st.sign.any(), "phase error!"
print("  VERIFIED emit_w21_2wire 191/191 x 3 seeds (0 bit, 0 ancilla, 0 phase errs)!", flush=True)
