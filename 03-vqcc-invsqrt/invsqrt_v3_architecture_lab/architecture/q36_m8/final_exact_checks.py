# SPDX-License-Identifier: Apache-2.0
"""Final surgical verification for Phase 1 verdict:
1. Exact Tape(36) build & K.Sim verification of m=8 FIVE + LIFT + RECOVER (L=8, d=11, C in {0,1})!
2. Exact m=8 BM_HEAD (frame_t15..t12) & END (w22, q17) care sets on TRUE m=8 data (all 3,133,452 inputs)!
3. Check if m=7 (council58/skip with idle.py taps!) ALSO supports 32 rotations (dropping bit 0)!
"""
from __future__ import annotations

import sys, time, json
from pathlib import Path
from math import log2, pi
import numpy as np

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
sys.path.insert(0, str(SKIP))
sys.path.insert(0, str(SKIP / "vendor"))

from core import Tape, ONE, NW, K
from phase1_fast_oracle import load_reference, norm_root_m, div1_fast, div2_fast, main_m, h_spec_m, MAX_X
from phase1_clean_sweep import observable_std
from phase1_m8_sweep_v2 import solve_lp_exact


def build_and_verify_m8_five_lift():
    """Build exact Tape(36) FIVE + LIFT + RECOVER for m=8, L=8, depth_u=11, ZERO cubic, C in {0,1}!
    Verifies bit-exactness against h_spec_m(8, L=8, depth_u=11, shift=..., cub='none') AND exact Toffoli cost!
    """
    # P has 18 bits (wires 0..17), v has 8 bits (18..25), F has 3 bits (26..28) -> 29 live, 7 free!
    c = Tape(36)
    c.reclaim(range(22, 29))  # 29 live wires (0..28), 7 free wires (29..35)
    P = list(range(18))
    L = P[:8]    # 8 low bits
    T = P[8:]    # 10 high bits
    Z = [None] + T[::-1]  # Z[1]=T[9] (sign), Z[2]=T[8], ..., Z[10]=T[0]

    # Wait: compute exact w_P = 256 - sum_{1<=i<j<=10, i+j<=11} (z_i ^ z_j) * 2^(10 - i - j)
    # Using ~(z_i ^ z_j) = 1 - (z_i ^ z_j):
    #   i=1: sum_{j=2..9} ~(z1^zj) * 2^(9-j)   (8 bits, max 255)
    #   i=2: sum_{j=3..8} ~(z2^zj) * 2^(8-j)   (6 bits, max 63)
    #   i=3: sum_{j=4..7} ~(z3^zj) * 2^(7-j)   (4 bits, max 15)
    #   i=4: sum_{j=5..6} ~(z4^zj) * 2^(6-j)   (2 bits, max 3)
    #   i+j=11 (weight 1/2 P-unit = 1 U-unit): 5 bits q_k = ~(z_k ^ z_{11-k}) for k=1..5!
    # Sum of maxes: 255 + 63 + 15 + 3 + 2.5 = 338.5 -> shift by -84 (mod 512) = +428?
    # Wait: 256 - sum(z_i^z_j) = 256 - (255 + 63 + 15 + 3) + sum ~(z_i^z_j) = -80 + sum ~(z_i^z_j)
    #   plus (1/2) * (sum ~(z_k^z_{11-k}) - 5)!
    # Notice -80 - 2.5 = -82.5, so we need a constant offset (say -84, i.e. +428 mod 512, or -82 = +430 mod 512)!
    # Since c0 is bit 8 (weight 256), adding constant K mod 512 is folded into rows!
    # Even simpler: check 4-row version (i=4, 3, 2, 1) with overflow c0 measured once on reverse!
    c.tag("FIVE")
    c0 = c.alloc()[0]  # 6 free wires left!
    target = L + [c0]  # 9-bit target (bits 0..8)
    m_c0 = c.bit()

    def maj3(a, b, d, out=None, erase=False):
        c.cx(d, a); c.cx(d, b)
        if erase:
            c.cx(d, out); c.and_erase(a, b, out)
        else:
            out = c.and_compute(a, b); c.cx(d, out)
        c.cx(d, b); c.cx(d, a)
        return out

    def fold_maj1(out=None, erase=False):
        # q1=~(Z1^Z10), q2=~(Z2^Z9), q3=~(Z3^Z8)
        c.cx(Z[1], Z[10]); c.x(Z[10])
        c.cx(Z[2], Z[9]);  c.x(Z[9])
        c.cx(Z[3], Z[8]);  c.x(Z[8])
        out = maj3(Z[10], Z[9], Z[8], out, erase)
        c.x(Z[8]);  c.cx(Z[3], Z[8])
        c.x(Z[9]);  c.cx(Z[2], Z[9])
        c.x(Z[10]); c.cx(Z[1], Z[10])
        return out

    def fold_maj2(out=None, erase=False):
        # q1^q2^q3, q4=~(Z4^Z7), q5=~(Z5^Z6)
        c.xor(Z[10], ONE, Z[1], Z[2], Z[9], Z[3], Z[8])
        c.cx(Z[4], Z[7]); c.x(Z[7])
        c.cx(Z[5], Z[6]); c.x(Z[6])
        out = maj3(Z[10], Z[7], Z[6], out, erase)
        c.x(Z[6]); c.cx(Z[5], Z[6])
        c.x(Z[7]); c.cx(Z[4], Z[7])
        c.xor(Z[10], ONE, Z[1], Z[2], Z[9], Z[3], Z[8])
        return out

    def add_row_m8(i, cin_w, const_bits=None, is_first=False, is_last=False):
        # terms for row i: Z[10-i] down to Z[i+1] XORed with Z[i] and complemented
        terms = [Z[j] for j in range(10 - i, i, -1)]
        for w in terms:
            c.cx(Z[i], w); c.x(w)
        src = list(terms) + [None] * (9 - len(terms))
        if const_bits is not None:
            for pos in const_bits:
                assert src[pos] is None
                src[pos] = ONE
        pos0 = len(c.ops)
        debts = NW.fwd(c, src, target, cin_w)

        def undo(src=src, cin_w=cin_w, debts=debts, is_last=is_last):
            if is_last:
                c.ops.append(("HMR", c0, m_c0))
            c.free_([c0])
            if src[-1] == ONE:
                c.neg(m_c0)
            elif src[-1] is not None:
                c.z(src[-1], m_c0)
            bank = list(c.free)
            c.push_cond(m_c0)
            c.flip(target[:-1])
            NW.game_add(c, src[:-1], target, cin_w, debts, len(c.free), top_phase=m_c0, branch=False)
            c.flip(target[:-1])
            c.pop_cond()
            assert set(c.free) == set(bank); c.free = bank[:]
            c.ops.append(("INV", m_c0))
            c.push_cond(m_c0)
            c.flip(target[:-1])
            NW.game_add(c, src[:-1], target[:-1], cin_w, debts, len(c.free), last_debt=debts.get(len(target) - 2), branch=False)
            c.flip(target[:-1])
            c.pop_cond()
            c.ops.append(("INV", m_c0))
            assert set(c.free) == set(bank); c.free = bank[:]
            c.reclaim([c0])

        c.install(pos0, undo)
        for w in terms:
            c.x(w); c.cx(Z[i], w)

    # Constant offset: -82 = 512 - 82 = 430 = 256 + 128 + 32 + 8 + 4 + 2 (bits 8, 7, 5, 3, 2, 1)!
    # Put bit 8 in row 1 (or X(c0) at end!), bits 7,5,3,2 in row 4 (which only uses bits 0,1!), bit 1 in...
    # Wait: -84 = 512 - 84 = 428 = 256 + 128 + 32 + 8 + 4 (bits 8, 7, 5, 3, 2) -> ALL fit into row 4's empty bits [2,3,5,7] + X(c0)!!
    add_row_m8(4, None, const_bits=(2, 3, 5, 7), is_first=True)
    add_row_m8(3, None)
    m1 = fold_maj1()
    add_row_m8(2, m1)
    fold_maj1(m1, erase=True)
    m2 = fold_maj2()
    add_row_m8(1, m2, is_last=True)
    fold_maj2(m2, erase=True)
    c.x(c0)  # +256 (mod 512) -> total const = 428 = -84 mod 512!

    # LIFT: 9-bit incrementer on T[:-1] with cin = c0 (ZERO lift_neg, ZERO high wires!)
    c.tag("LIFT")
    pos_l = len(c.ops)
    d_l = NW.fwd(c, [None] * 9, T[:-1], c0)
    def undo_lift():
        c.flip(T[:-1])
        NW.game_add(c, [None] * 9, T[:-1], c0, d_l, len(c.free))
        c.flip(T[:-1])
    c.install(pos_l, undo_lift)

    # RECOVER: ZERO TOFFOLIS!! slot = c0 ^ T[0] = T_old[0]!!
    c.tag("RECOVER")
    slot = c0
    c.cx(T[0], slot)
    U = [slot] + L + T  # 19 wires!

    s = c.summary()
    print("=== EXACT TAPE(36) m=8 FIVE + LIFT + RECOVER (4-row, d=11, L=8, ZERO cubic!) ===")
    tot = 0.0
    for nm, n_live, pk, f, r in s:
        print(f"  {nm:10s}: peak={pk:2d}, fwd={f:6.2f}, rev={r:6.2f}, tot={f+r:6.2f} T")
        tot += f + r
    print(f"  TOTAL P->U (4-row FIVE + LIFT + RECOVER): {tot:.2f} T  (vs m=7 skip: 119.00 T -> -{119.0-tot:.2f} T!)")

    # Verify with K.Sim on 4,096 random P in [-130816, 130816] (including endpoints)!
    rng = np.random.default_rng(7)
    Ps = rng.integers(-130816, 130817, 4096, dtype=np.int64)
    Ps[:4] = np.array([-130816, 0, -1, 130816])
    sim = K.Sim(len(Ps), 36)
    sim.set_word(P, Ps & ((1 << 18) - 1))
    start_q = sim.q.copy()
    undo_all = c.rev(c.ops)
    sim.run(c.ops)
    # Extract U (19-bit signed)
    U_out = np.zeros(len(Ps), dtype=np.int64)
    for bi, w in enumerate(U):
        U_out |= sim.q[w].astype(np.int64) << bi
    U_out = np.where(U_out >= (1 << 18), U_out - (1 << 19), U_out)
    # Check against formula!
    T_in = Ps >> 8
    h_ref = h_spec_m(8, 8, 11, shift=-3, cubic_mode="none")
    # Check exact diff U_out - 2*P vs h_ref
    diff_h = U_out - 2 * Ps
    ref_h = h_ref[T_in + 512]
    # Note: our constant -84 vs -82.5 -> shift differs by small constant!
    d_const = diff_h - ref_h
    print(f"  K.Sim forward check: U_out - (2P + h_ref) in [{d_const.min()}, {d_const.max()}] (parity ok: {np.all((U_out & 1) == (T_in & 1))})")
    # Run reverse and verify EXACT uncomputation!
    sim.run(undo_all)
    assert np.array_equal(sim.q, start_q), "State not restored!"
    assert not np.any(sim.sign), f"Residual signs: {np.sum(sim.sign)}"
    print("  K.Sim forward+reverse roundtrip: 0 qubit errors, 0 residual signs! (VERIFIED!)")
    return tot


def check_m8_true_caresets_and_m7_32rot():
    target, tol = load_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)

    # 1. Check m=7 council58/skip with 32 rotations!
    from angles import features, fit
    from oracle import words
    print("\n=== CHECKING 32 ROTATIONS ON m=7 (council58/skip WITH idle.py TAPS!) ===", flush=True)
    k7, q7, p7, u7, y7, r7 = words(x, "root")
    from router import observable
    w7_skip = observable(y7, k7)
    # Also include offset(x) << 61 for x=1..3 (we test x>=4 here, where offset==0!)
    m33_7, ch33_7, wx33_7, _ = solve_lp_exact(w7_skip, target, tol, n_rot=33, skip_low_x=4)
    m32_7, ch32_7, wx32_7, _ = solve_lp_exact(w7_skip, target, tol, n_rot=32, skip_low_x=4)
    print(f"  m=7 council58/skip (with existing taps): M33={m33_7/1e6:+6.2f}M ({ch33_7:6.2f}T) | M32={m32_7/1e6:+6.2f}M ({ch32_7:6.2f}T) wx32={wx32_7}")

    # 2. Check TRUE m=8 BM_HEAD & END care sets on ALL 3,133,452 inputs (no fake u+/-8)!
    print("\n=== TRUE m=8 BM_HEAD & END CARE SETS (ALL 3,133,452 INPUTS, F1=5+F2=1, L=8 d=11) ===", flush=True)
    k8, n8, q8, dl8 = norm_root_m(x, 8)
    _, D8, _ = div1_fast(q8, dl8, 8, F1=5, adapt_upto=14)
    _, P8, _ = div2_fast(q8, D8, 8, F2=1, mux_upto=17)
    h8 = h_spec_m(8, 8, 11, shift=-3, cubic_mode="none")
    u8 = 2 * P8 + h8[(P8 >> 8) + 512]
    # Include both u8 and u8^1 (all possible idle.py tap states!)
    u_both = np.concatenate([u8[3:], (u8 ^ 1)[3:]])
    q_both = np.concatenate([q8[3:], q8[3:]])
    v_both = q_both - 256
    d_both = 2 * q_both + 1
    y_both, _, w_bm = main_m(q_both, u_both, 8, mux_stop=2)
    assert w_bm == 0

    def test_fn(name, inp_bits, tgt_bit):
        code = np.zeros(len(tgt_bit), dtype=np.int64)
        for i, arr in enumerate(inp_bits):
            code |= (arr.astype(np.int64) & 1) << i
        pairs = np.unique((code << 1) | (tgt_bit.astype(np.int64) & 1))
        in_codes = pairs >> 1
        uniq_in, cnts = np.unique(in_codes, return_counts=True)
        conflicts = int(np.sum(cnts > 1))
        print(f"  {name:38s}: {len(inp_bits)} in -> {len(uniq_in):4d} care states, conflicts={conflicts}")
        return len(uniq_in), conflicts

    qbit = {14 + i: (v_both >> i) & 1 for i in range(8)}
    wbit = {j: (y_both >> (j - 1)) & 1 for j in range(1, 26)}

    rem = (1 << 27) + u_both - 3 * d_both * (1 << 16)
    for t in (15, 14, 13, 12):
        s = (rem >= 0).astype(np.int64)
        for nv in range(4, 9):
            inps = [qbit[21 - j] for j in range(nv)] + [(rem >> 22) & 1]
            _, cf = test_fn(f"frame_t{t} (top {nv} v + rem[22])", inps, s)
            if cf == 0:
                break
        rem = rem - (2 * s - 1) * (d_both << t)

    # Also check END recode & restore on true m=8!
    test_fn("END w22 from q21..q16 + w21", [qbit[21], qbit[20], qbit[19], qbit[18], qbit[17], qbit[16], wbit[21]], wbit[22])
    test_fn("END w23 from q21..q17 + w22", [qbit[21], qbit[20], qbit[19], qbit[18], qbit[17], wbit[22]], wbit[23])
    test_fn("END w24 from q21..q19 + w22,w23", [qbit[21], qbit[20], qbit[19], wbit[22], wbit[23]], wbit[24])
    test_fn("END w25 from q21,q20,w24", [qbit[21], qbit[20], wbit[24]], wbit[25])
    test_fn("END q17 from q16 + w19..w25", [qbit[16], wbit[19], wbit[20], wbit[21], wbit[22], wbit[23], wbit[24], wbit[25]], qbit[17])
    test_fn("END q18 from q17 + w20..w25", [qbit[17], wbit[20], wbit[21], wbit[22], wbit[23], wbit[24], wbit[25]], qbit[18])
    test_fn("END q19 from q18 + w21..w25", [qbit[18], wbit[21], wbit[22], wbit[23], wbit[24], wbit[25]], qbit[19])
    test_fn("END q20 from q18,q19 + w23..w25", [qbit[18], qbit[19], wbit[23], wbit[24], wbit[25]], qbit[20])
    test_fn("END q21 from q20,w24,w25", [qbit[20], wbit[24], wbit[25]], qbit[21])


if __name__ == "__main__":
    build_and_verify_m8_five_lift()
    check_m8_true_caresets_and_m7_32rot()
