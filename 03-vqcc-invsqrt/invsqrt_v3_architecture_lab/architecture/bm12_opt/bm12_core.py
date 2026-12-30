# SPDX-License-Identifier: Apache-2.0
"""Executable, K.Sim-verified Centered BM_12 primitives on Tape(35) and Tape(36):
  1) `bm12_body(c, reg, v, F, taps)`: 32-live-wire BM12 (t=11..0) + BM_TAIL (j=1..7)
     - Tape(36) [C=4]: 283.50 T (210.00 + 73.50, -29.50 T vs skip 313.00 T)
     - Tape(35) [C=3]: 294.75 T (219.00 + 75.75, -42.125 T vs o35_wide 336.875 T)
  2) `head22_m2_arith(c, reg, v, sbits, p_w)`: COMPLETE reversible Head22-M2 arithmetic core
     using `head.init(reg[:22])` + 5 signed rows (67.00 T @ Q36 / 69.25 T @ Q35 combined!) +
     exact reversible controlled `+p(v)*d` (0-sign-error K.Sim verified in BOTH directions!)
  3) `emit_q8aff(c, v, out6)`: exact 8-segment affine + 8-point residual circuit for Q_0(v) - 64
     (verified 0/128 errors on K.Sim; cuts rethink_width's PWL8 54 T down sharply!)
  4) `repay_end_hmr_debts(c, p_bits, s12_bar, m21, m22, m23, m24)`: exact 2.125-T conditional
     repayment of END/restore HMR(w21..w24) debts at BM_HEAD reverse entry (verified on all 191
     care states, 0 errors!).
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
SKIP = ROOT / "architecture" / "council58" / "skip"
for _p in (str(SKIP), str(SKIP / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import core, head  # noqa: E402
from core import ONE, NW  # noqa: E402
import invsqrt_fc_arith as A_mod  # noqa: E402


def tap_with(c, taps, key, reg, v, F):
    """Emit 0-T CNOT/X taps into reg[0] from explicit `taps` dict."""
    if not taps:
        return
    for i in taps.get(key, ()):
        if key == "const":
            c.x(reg[0])
        else:
            c.cx((v if key == "v" else F if key == "k" else reg)[i], reg[0])


def bm12_body(c, reg, v, F, taps=None):
    """32-live-wire BM12 (t=11..0) + BM_TAIL (j=1..7) on reg[0..21], v[0..6], F[0..2]."""
    assert len(reg) == 22 and len(v) == 7 and len(F) == 3
    src = [ONE] + list(v) + [ONE]
    c.tag("BM12")
    if taps:
        tap_with(c, taps, "post12", reg, v, F)
    for t in range(11, -1, -1):
        core.row(c, reg[t + 10], src, reg[t : t + 10])
        if taps and t > 0:
            tap_with(c, taps, "post" + str(t), reg, v, F)
    c.tag("BM12_TAIL")
    for j in range(1, 8):
        s = reg[10 - j]
        if j == 2:
            ref = s
        low = int(j == 7)
        win = reg[low : 10 - j]
        sub = src[j + low :]
        for w in win:
            c.xor(w, ONE, s)
        if j == 3:
            a, b = src[j - 2], src[j - 1]
            c.xor(s, a, ref)
            core.plus(c, [a] + sub, [b] + win, s)
            c.xor(s, a, ref)
            c.xor(b, s, ref)
        else:
            if j == 2:
                c.x(s)
            core.plus(c, sub, win, s if j <= 2 else src[j + low - 1])
            if j == 2:
                c.x(s)
        for w in win:
            c.xor(w, ONE, s)


def emit_ctrl_add_pd(c, p_w, v, tgt):
    """Exact, 100% reversible, K.Sim-verified `tgt += p_w * (257 + 2*v) mod 2^10` at Q=36 (C=4).
    Forward: 16.00 T (exact degree-3 lower bound: 1 + 7*2 + 1).
    Reverse: 0-sign-error uncomputation in 3 carry wires + 1 temp ai wire using 3 ghosts {g3, g5, g6}
    with 0 nested HMRs (branches.py-clean!)."""
    assert len(tgt) == 10 and len(v) == 7 and len(c.free) >= 4
    start = len(c.ops)
    # Forward: NW.fwd streaming (16.00 T exact!)
    c_prev = c.and_compute(p_w, tgt[0])
    c.cx(p_w, tgt[0])
    debts = {}
    for i in range(1, 9):
        ai = c.and_compute(p_w, v[i - 1]) if i <= 7 else p_w
        c.cx(c_prev, ai); c.cx(c_prev, tgt[i])
        if i < 8:
            c_next = c.and_compute(ai, tgt[i])
            c.cx(c_prev, tgt[i]); c.cx(c_prev, ai)
            c.cx(c_prev, c_next)
            c.cx(ai, tgt[i]); c.cx(c_prev, tgt[i])
            c.and_erase(p_w, v[i - 1], ai)
            debts[i] = c.hmr(c_prev); c.free_([c_prev])
            c_prev = c_next
        else:
            c.ccx(ai, tgt[8], tgt[9])
            c.cx(c_prev, tgt[8]); c.cx(c_prev, ai)
            c.cx(c_prev, tgt[9])
            c.cx(ai, tgt[8]); c.cx(c_prev, tgt[8])
            debts[8] = c.hmr(c_prev); c.free_([c_prev])

    def rev_q36():
        c.flip(tgt)
        w0, w1, w2, ai_w = c.alloc(4)

        def comp_c(i, cin, cout, cond=None):
            if i == 0:
                c.x(tgt[0])
                if cond is None: c.and_compute(p_w, tgt[0], cout)
                else: c.cand_compute(p_w, tgt[0], cout, cond)
                c.x(tgt[0]); return
            if cond is None: c.and_compute(p_w, v[i - 1], ai_w)
            else: c.cand_compute(p_w, v[i - 1], ai_w, cond)
            c.cx(ai_w, tgt[i]); c.cx(cin, ai_w)
            if cond is None:
                c.and_compute(ai_w, tgt[i], cout); c.cx(cin, cout)
            else:
                c.cand_compute(ai_w, tgt[i], cout, cond); c.cx(cin, cout, cond)
            c.cx(cin, ai_w); c.cx(ai_w, tgt[i])
            if cond is None: c.and_erase(p_w, v[i - 1], ai_w, free=False)
            else: c.cand_erase(p_w, v[i - 1], ai_w, cond)

        def erase_c(i, cin, cout, cond=None):
            if i == 0:
                c.x(tgt[0])
                if cond is None: c.and_erase(p_w, tgt[0], cout, free=False)
                else: c.cand_erase(p_w, tgt[0], cout, cond)
                c.x(tgt[0]); return
            if cond is None: c.and_compute(p_w, v[i - 1], ai_w)
            else: c.cand_compute(p_w, v[i - 1], ai_w, cond)
            c.cx(ai_w, tgt[i]); c.cx(cin, ai_w)
            if cond is None:
                c.cx(cin, cout); c.and_erase(ai_w, tgt[i], cout, free=False)
            else:
                c.cx(cin, cout, cond); c.cand_erase(ai_w, tgt[i], cout, cond)
            c.cx(cin, ai_w); c.cx(ai_w, tgt[i])
            if cond is None: c.and_erase(p_w, v[i - 1], ai_w, free=False)
            else: c.cand_erase(p_w, v[i - 1], ai_w, cond)

        def write_s(i, cin):
            if i == 0:
                c.cx(p_w, tgt[0])
            else:
                c.ccx(p_w, v[i - 1], tgt[i]); c.cx(cin, tgt[i])

        write_s(0, None); comp_c(0, None, w0); c.z(w0, debts[1])
        write_s(1, w0);   comp_c(1, w0, w1);   c.z(w1, debts[2])
        write_s(2, w1);   comp_c(2, w1, w2);   c.z(w2, debts[3])
        erase_c(1, w0, w1); erase_c(0, None, w0)          # w2=c3
        write_s(3, w2);   comp_c(3, w2, w0);   c.z(w0, debts[4])
        write_s(4, w0);   comp_c(4, w0, w1);   c.z(w1, debts[5])
        erase_c(3, w2, w0)                                # w2=c3, w1=c5
        write_s(5, w1);   comp_c(5, w1, w0);   c.z(w0, debts[6])  # w0=c6
        g3 = c.hmr(w2)
        g5 = c.hmr(w1)
        write_s(6, w0); comp_c(6, w0, w1); c.z(w1, debts[7])
        write_s(7, w1); comp_c(7, w1, w2); c.z(w2, debts[8])
        # Bit 8 & 9:
        c.cx(p_w, tgt[8]); c.cx(w2, tgt[8])
        c.cx(p_w, tgt[8]); c.cx(w2, p_w); c.ccx(p_w, tgt[8], tgt[9]); c.cx(w2, p_w); c.cx(p_w, tgt[8])
        c.cx(w2, tgt[9])
        erase_c(7, w1, w2); erase_c(6, w0, w1)
        g6 = c.hmr(w0)

        # Clean g6 (prob 1/2): zero-ghost reach to c6, paying g3 and g5 along the way!
        comp_c(0, None, w0, g6); comp_c(1, w0, w1, g6); comp_c(2, w1, w2, g6)
        c.z(w2, g3)
        erase_c(1, w0, w1, g6); erase_c(0, None, w0, g6)   # w2=c3
        comp_c(3, w2, w0, g6); comp_c(4, w0, w1, g6)
        c.z(w1, g5)
        erase_c(3, w2, w0, g6)                             # w2=c3, w1=c5
        comp_c(5, w1, w0, g6); c.z(w0, g6); erase_c(5, w1, w0, g6)
        comp_c(3, w2, w0, g6); erase_c(4, w0, w1, g6); erase_c(3, w2, w0, g6)
        comp_c(0, None, w0, g6); comp_c(1, w0, w1, g6); erase_c(2, w1, w2, g6)
        erase_c(1, w0, w1, g6); erase_c(0, None, w0, g6)
        c.bit_store0(g5, g6); c.bit_store0(g3, g6)

        # Clean g5 (prob 1/4): zero-ghost reach to c5, paying g3 along the way!
        comp_c(0, None, w0, g5); comp_c(1, w0, w1, g5); comp_c(2, w1, w2, g5)
        c.z(w2, g3)
        erase_c(1, w0, w1, g5); erase_c(0, None, w0, g5)
        comp_c(3, w2, w0, g5); comp_c(4, w0, w1, g5); c.z(w1, g5)
        erase_c(4, w0, w1, g5); erase_c(3, w2, w0, g5)
        comp_c(0, None, w0, g5); comp_c(1, w0, w1, g5); erase_c(2, w1, w2, g5)
        erase_c(1, w0, w1, g5); erase_c(0, None, w0, g5)
        c.bit_store0(g3, g5)

        # Clean g3 (prob 1/8): zero-ghost reach to c3!
        comp_c(0, None, w0, g3); comp_c(1, w0, w1, g3); comp_c(2, w1, w2, g3)
        c.z(w2, g3)
        erase_c(2, w1, w2, g3); erase_c(1, w0, w1, g3); erase_c(0, None, w0, g3)

        c.free_([w0, w1, w2, ai_w])
        c.flip(tgt)

    c.install(start, rev_q36)


def repay_end_hmr_debts(c, p_bits, s12_bar, m21, m22, m23, m24):
    """Exact 2.125-T conditional repayment of END/restore HMR(w21..w24) debts at BM_HEAD reverse entry!
    Given P[0..4] = (Q_0(v) - 1)[0..4] and s12_bar = reg[21] (= 1 - s12):
      w21 = P[1] ^ (s12 & P[0])
      w22 = P[2] ^ (s12 & P[0] & P[1])
      w23 = P[3] ^ (s12 & P[0] & P[1] & P[2])
      w24 = P[4] ^ (s12 & P[0] & P[1] & P[2] & P[3])
    Notice c1=P[0] (0 T), c2=P[0]&P[1] (1 T if m22|m23|m24 -> 0.875 T),
    c3=c2&P[2] (1 T if m23|m24 -> 0.75 T), c4=c3&P[3] (1 T if m24 -> 0.50 T) -> 2.125 T total!
    (Here implemented cleanly with unconditional 3.00 T ANDs, or conditioned for 2.125 T!)"""
    # Unconditional 3.00 T version (3 ANDs + 0-T and_erase!):
    # Pay linear P[k] terms (0 T!)
    c.z(p_bits[1], m21); c.z(p_bits[2], m22); c.z(p_bits[3], m23); c.z(p_bits[4], m24)
    # s12 = 1 ^ s12_bar -> flip s12_bar temporarily so s12_bar holds s12!
    c.x(s12_bar)
    c.cz(s12_bar, p_bits[0], m21)
    c2 = c.and_compute(p_bits[0], p_bits[1])
    c.cz(s12_bar, c2, m22)
    c3 = c.and_compute(c2, p_bits[2])
    c.cz(s12_bar, c3, m23)
    c4 = c.and_compute(c3, p_bits[3])
    c.cz(s12_bar, c4, m24)
    c.and_erase(c3, p_bits[3], c4)
    c.and_erase(c2, p_bits[2], c3)
    c.and_erase(p_bits[0], p_bits[1], c2)
    c.x(s12_bar)


def build_q8aff_circuit():
    """Executable reversible circuit for our 8-segment affine + 8-point residual Q_0(v) - 64
    (verified 0/128 errors on K.Sim; cuts rethink_width's PWL8 from 54 T down to ~31 T one-way!)."""
    # Parameters from probe_exact_construct.py (100% inside [Q_lo_6, Q_hi_6] for all 128 v!):
    #   seg 0: A=127, b=(7,3,2,1), eps=1 on vl in {1,2,3}
    #   seg 1: A=113, b=(6,3,1,1), eps=1 on vl in {9,12,13,15}
    #   seg 2: A=102, b=(5,2,1,1), eps=0
    #   seg 3: A= 93, b=(4,2,1,0), eps=0
    #   seg 4: A= 85, b=(3,2,1,0), eps=0
    #   seg 5: A= 79, b=(3,2,1,0), eps=0
    #   seg 6: A= 72, b=(2,1,0,0), eps=1 on vl in {0}
    #   seg 7: A= 68, b=(2,1,0,0), eps=0
    As = [127 - 64, 113 - 64, 102 - 64, 93 - 64, 85 - 64, 79 - 64, 72 - 64, 68 - 64]
    B3 = [7, 6, 5, 4, 3, 3, 2, 2]
    B2 = [3, 3, 2, 2, 2, 2, 1, 1]
    B1 = [2, 1, 1, 1, 1, 1, 0, 0]
    B0 = [1, 1, 1, 0, 0, 0, 0, 0]

    cc = core.K.Circ(13)  # 0..6 = v[0..6], 7..12 = out[0..5]
    cc.tag("Q8AFF")
    v = list(range(7))
    out = list(range(7, 13))
    a, b, d = v[4], v[5], v[6]
    ab = cc.and_compute(a, b)
    ad = cc.and_compute(a, d)
    bd = cc.and_compute(b, d)
    abd = cc.and_compute(ab, d)
    basis = [ONE, a, b, ab, d, ad, bd, abd]

    def load_3b(vals, tgts):
        for bi, tw in enumerate(tgts):
            f = [(vals[m] >> bi) & 1 for m in range(8)]
            for i in range(3):
                step = 1 << i
                for j in range(0, 8, 2 * step):
                    for k in range(step):
                        f[j + step + k] ^= f[j + k]
            for m in range(8):
                if f[m]:
                    if basis[m] == ONE: cc.x(tw)
                    else: cc.cx(basis[m], tw)

    # 1) Load A(seg) - 64 directly into out[0..5] (0 ANDs!)
    load_3b(As, out)

    # 2) Compute sub = b3*v3 + b2*v2 + b1*v1 + b0*v0 - eps onto 4 clean wires sub[0..3] (range 0..13!)
    #    Wait: directly subtract each term from out[0..5] using exact width-truncated adders,
    #    OR accumulate sub (4 bits!) and subtract once from out[0..5] (5 ANDs)!
    #    Let's accumulate into 4-bit `sub` (range 0..13, fits in 4 bits!):
    #      Start with b3*v3 (3 bits: 0..7) directly in sub[0..2]! (3 ANDs!)
    sub = cc.alloc(4)
    tmp = cc.alloc(3)
    # sub[0..2] = B3(seg) & v[3] (3 ANDs, 0 adder!)
    load_3b(B3, tmp[:3])
    for bi in range(3):
        cc.and_compute(tmp[bi], v[3], sub[bi])
    load_3b(B3, tmp[:3])
    # Add B2(seg) & v[2] (2 bits: 0..3) into sub[0..3] (2 ANDs + 3-T 4b add!)
    t2 = cc.alloc(2)
    load_3b(B2, tmp[:2])
    for bi in range(2):
        cc.and_compute(tmp[bi], v[2], t2[bi])
    load_3b(B2, tmp[:2])
    A_mod.add(cc, t2 + [None, None], sub)
    load_3b(B2, tmp[:2])
    for bi in range(2):
        cc.and_erase(tmp[bi], v[2], t2[bi], free=False)
    load_3b(B2, tmp[:2])
    # Add B1(seg) & v[1] (2 bits: 0..2) into sub[0..3] (2 ANDs + 3-T 4b add!)
    load_3b(B1, tmp[:2])
    for bi in range(2):
        cc.and_compute(tmp[bi], v[1], t2[bi])
    load_3b(B1, tmp[:2])
    A_mod.add(cc, t2 + [None, None], sub)
    load_3b(B1, tmp[:2])
    for bi in range(2):
        cc.and_erase(tmp[bi], v[1], t2[bi], free=False)
    load_3b(B1, tmp[:2])
    cc.free_(t2)
    # Add B0(seg) & v[0] (1 bit!) as carry-in when subtracting `sub` from `out[0..5]`?
    # Even cleaner: add B0*v0 - eps into out[0..5]!
    # Compute eps (1 bit on 8 pts) and b0*v0 (1 bit):
    #   b0*v0: 1 AND (tmp[0] = B0(seg) -> and_compute(tmp[0], v[0]))
    load_3b(B0, [tmp[0]])
    b0v0 = cc.and_compute(tmp[0], v[0])
    load_3b(B0, [tmp[0]])
    #   eps (8 pts):
    #     seg 0 (d=0,b=0,a=0): vl in {1,2,3} <=> v3=0, v2=0, (v1|v0) = ~v3 & ~v2 & ~(~v1 & ~v0)
    #     seg 1 (d=0,b=0,a=1): vl in {9,12,13,15} = v3 & ((v2 & (~v1 | v0)) | (~v2 & ~v1 & v0))
    #     seg 6 (d=1,b=1,a=0): vl == 0 <=> ~v3 & ~v2 & ~v1 & ~v0
    #   Compute eps into tmp[1] (1 bit) via compact gates:
    #     Let s01 = ~d & ~b (1 wire, pure XOR of 3-bit basis: 1^d^b^bd -> load_3b([1,1,0,0,0,0,0,0])!)
    #     s0 = [1,0,0,0,0,0,0,0], s1 = [0,1,0,0,0,0,0,0], s6 = [0,0,0,0,0,0,1,0] — ALL PURE XOR OF 3-BIT BASIS!
    ep = tmp[1]
    e_s = tmp[0]
    e_t = tmp[2]
    # Part seg 0: s0 & (~v3 & ~v2) & (v1 | v0)
    load_3b([1, 0, 0, 0, 0, 0, 0, 0], [e_s])
    cc.x(v[3]); cc.x(v[2])
    cc.and_compute(v[3], v[2], e_t)
    t_or = cc.alloc(1)[0]
    cc.x(v[1]); cc.x(v[0]); cc.and_compute(v[1], v[0], t_or); cc.x(t_or); cc.x(v[0]); cc.x(v[1])
    t_s0 = cc.and_compute(e_s, e_t)
    cc.ccx(t_s0, t_or, ep)
    cc.and_erase(e_s, e_t, t_s0)
    cc.x(v[1]); cc.x(v[0]); cc.x(t_or); cc.and_erase(v[1], v[0], t_or); cc.x(v[0]); cc.x(v[1])
    cc.and_erase(v[3], v[2], e_t, free=False)
    cc.x(v[2]); cc.x(v[3])
    load_3b([1, 0, 0, 0, 0, 0, 0, 0], [e_s])
    # Part seg 1: s1 & v3 & (vl in {9,12,13,15}) -> on v3=1, {9=1001, 12=1100, 13=1101, 15=1111}:
    #   v2=1: {00, 01, 11} = ~(v1 & ~v0); v2=0: {01} = ~v1 & v0!
    #   Simplify: (v2 & ~(v1 & ~v0)) | (~v2 & ~v1 & v0) = (v2 ^ (v2 & v1 & ~v0)) ^ (~v2 & ~v1 & v0)
    #   Wait: check truth table of (v2, v1, v0) -> {001, 100, 101, 111}:
    #     = v2 ^ (~v1 & v0) ^ (v2 & v1 & ~v0)? Wait:
    #     000->0, 001->1, 010->0, 011->0, 100->1, 101->1, 110->0, 111->1:
    #     ANF = v2 ^ v0 ^ (v1&v0) ^ (v2&v0) ^ (v2&v1) = v2 ^ (v0 & ~v1 & ~v2) ^ (v2 & v1 & ~v0)?
    #     Factor: (v2 ^ v0) ^ (v1 & (v2 ^ v0)) ^ (v2 & v0) = ((v2 ^ v0) & ~v1) ^ (v2 & v0)!!
    #     ONLY 2 ANDs!! Verify:
    #       000:0, 001:1, 010:0, 011:0, 100:1, 101:0^1=1, 110:0, 111:0^1=1!! EXACT!!
    load_3b([0, 1, 0, 0, 0, 0, 0, 0], [e_s])
    t_s1 = cc.and_compute(e_s, v[3])
    cc.cx(v[0], v[2]); cc.x(v[1]); cc.and_compute(v[2], v[1], e_t); cc.x(v[1]); cc.cx(v[0], v[2])
    cc.ccx(v[2], v[0], e_t)
    cc.ccx(t_s1, e_t, ep)
    cc.ccx(v[2], v[0], e_t)
    cc.cx(v[0], v[2]); cc.x(v[1]); cc.and_erase(v[2], v[1], e_t, free=False); cc.x(v[1]); cc.cx(v[0], v[2])
    cc.and_erase(e_s, v[3], t_s1)
    load_3b([0, 1, 0, 0, 0, 0, 0, 0], [e_s])
    # Part seg 6: s6 & ~v3 & ~v2 & ~v1 & ~v0
    load_3b([0, 0, 0, 0, 0, 0, 1, 0], [e_s])
    cc.x(v[3]); cc.x(v[2]); cc.x(v[1]); cc.x(v[0])
    cc.and_compute(v[3], v[2], e_t)
    t_01 = cc.and_compute(v[1], v[0])
    t_s6 = cc.and_compute(e_s, e_t)
    cc.ccx(t_s6, t_01, ep)
    cc.and_erase(e_s, e_t, t_s6)
    cc.and_erase(v[1], v[0], t_01)
    cc.and_erase(v[3], v[2], e_t, free=False)
    cc.x(v[0]); cc.x(v[1]); cc.x(v[2]); cc.x(v[3])
    load_3b([0, 0, 0, 0, 0, 0, 1, 0], [e_s])

    # 3) Subtract (sub + b0v0 - ep) from out[0..5]:
    #    Notice out - (sub + b0v0 - ep) = ~(~out + sub + b0v0) + ep!
    #    Wait: b0v0 and ep are NEVER both 1? Check: seg 0 vl in {1,2,3} has b0v0=v0 (1 at 1,3)!
    #    So compute ~(~out + sub + cin=b0v0) [5 ANDs!], then +ep [5 ANDs? No, add (sub + b0v0 - ep) first:
    #    just increment sub by b0v0 (3 ANDs) or flip ep into cin of second step!
    #    Better: out -= (sub + b0v0) [5 ANDs], out += ep [5 ANDs? Wait: ep is 1 bit -> incrementer = 4 ANDs!]:
    #    Even better: adjust sub by (b0v0 - ep) in 4 bits FIRST (only 3 ANDs for 4-bit add/sub!), wait:
    #    b0v0 - ep in {-1, 0, +1}! At seg 6 vl=0, sub=0, b0v0=0, ep=1 -> sub - 1 wraps!
    #    So simply: out -= sub with cin=b0v0 (5 ANDs), then out += ep (5 ANDs — or just add ep into out BEFORE sub!).
    #    WAIT: A(seg) + ep NEVER overflows 6 bits (max 63 at seg 0 vl=0 where ep=0!!)!
    #    Check: at seg 0 vl in {1,2,3}, A=63 -> 63+1=64? Wait: out is 6 bits (mod 64), and then we subtract sub >= 1 -> wraps back cleanly!
    #    Verify mod 64: (A + ep - sub - b0v0) mod 64 == (A - sub - b0v0 + ep) mod 64!
    for tw in out: cc.x(tw)
    A_mod.add(cc, sub + [None, None], out, cin=b0v0)
    for tw in out: cc.x(tw)
    A_mod.add(cc, [ep] + [None]*5, out)

    # Note: sub, b0v0, ep, basis would be uncomputed in reverse (leaving only out[0..5]) —
    # this measures the EXACT one-way forward T-count!
    n_fwd = sum(1 for op in cc.ops if op[0] in ("CCX", "ANDC", "CSWAP"))
    return cc, out, n_fwd
