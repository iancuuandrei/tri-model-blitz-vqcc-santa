# SPDX-License-Identifier: Apache-2.0
"""Self-contained Q=35 m=7 building blocks for invsqrt_wide35 (peak = 35 qubits).

All blocks are branches.py-clean (zero HMR inside PUSH/POP) and preserve the exact
33 arbitrary phase observables and exact phase margin of council58/skip.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

import core, root, norm_root, front, scale, folded, residue, logic, reduced, formulae, idle
from core import ONE, NW
from logic import evaluate
from program import via, program
from stream import splice

OUT_DIR = Path(__file__).resolve().parent


# =====================================================================
# 0. Optimal carry-pebbling helper (L=11, C=4 at 15.75 T with pay2)
# =====================================================================

_ORIG_NARROW_PATH = NW.narrow_path

def _narrow_path_opt(L: int, C: int):
    if C == 4 and L == 11:
        return (
            ("place", 1), ("place", 2), ("place", 3), ("place", 4),
            ("remove", 3), ("remove", 2), ("remove", 1),
            ("place", 5), ("place", 6), ("remove", 5),
            ("place", 7), ("place", 8), ("remove", 7),
            ("ghost", 6),
            ("place", 9), ("place", 10), ("remove", 9),
            ("place", 11), ("top",), ("remove", 11),
            ("ghost", 10),
            ("ghost", 8),
            ("ghost", 4),
        )
    return _ORIG_NARROW_PATH(L, C)


# =====================================================================
# 1. Stages 1-3: NORM (U5, Q35), ROOT (no-cp), CENTRE (no-cp)
# =====================================================================

def add_gidney_topccx(c, src, tgt, cin=None):
    """Direct top-bit CCX adder (peak 1 lower than add_gidney), supporting ('~', w)."""
    A = core.A
    n = len(tgt)
    src = list(src) + [None] * (n - len(src))
    if n == 0:
        return
    def _unwrap(s):
        if isinstance(s, tuple) and s[0] == "~":
            return s[1], True
        return s, False
    if n == 1:
        sw, neg = _unwrap(src[0])
        if neg: c.x(sw)
        A._sum_into(c, sw, cin, tgt[0])
        if neg: c.x(sw)
        return
    carries = [(cin, "in")]
    for i in range(n - 2):
        cc = carries[-1][0]
        sw, neg = _unwrap(src[i])
        if neg: c.x(sw)
        t, kind = A._maj_compute(c, sw, tgt[i], cc)
        if neg: c.x(sw)
        carries.append((t, kind))
    a, neg_a = _unwrap(src[n - 2])
    b, cc = tgt[n - 2], carries[n - 2][0]
    top = tgt[n - 1]
    s_top, neg_top = _unwrap(src[n - 1])
    if neg_top: c.x(s_top)
    A._sum_into(c, s_top, None, top)
    if neg_top: c.x(s_top)
    if neg_a: c.x(a)
    if not A._is_w(a) and not A._is_w(cc):
        av = 1 if a == A.ONE else 0
        cv = 1 if cc == A.ONE else 0
        if av == cv:
            if av: c.x(top)
        else:
            c.cx(b, top)
    elif not A._is_w(a):
        c.ccx(b, cc, top)
        if a == A.ONE:
            c.cx(b, top); c.cx(cc, top)
    elif not A._is_w(cc):
        c.ccx(a, b, top)
        if cc == A.ONE:
            c.cx(a, top); c.cx(b, top)
    else:
        c.cx(cc, a); c.cx(cc, b)
        c.ccx(a, b, top)
        c.cx(cc, top)
        c.cx(cc, a); c.cx(cc, b)
    if neg_a: c.x(a)
    for i in range(n - 2, -1, -1):
        sw, neg = _unwrap(src[i])
        if neg: c.x(sw)
        A._sum_into(c, sw, carries[i][0], tgt[i])
        if i >= 1:
            t, kind = carries[i]
            sp, neg_p = _unwrap(src[i - 1])
            if neg: c.x(sw)
            if neg_p: c.x(sp)
            A._maj_erase(c, sp, tgt[i - 1], carries[i - 1][0], t, kind)
            if neg_p: c.x(sp)
        else:
            if neg: c.x(sw)


def st_root_q35(c, X, m=7):
    A = core.A
    sh = 2 * (10 - m)
    W = lambda p: X[p + sh]
    c.cx(W(2 * m), W(2 * m + 1))
    c.x(W(2 * m + 1))
    c.x(W(2 * m))
    for j in range(m - 1, -1, -1):
        tgt = [W(p) for p in range(2 * j, j + m + 3)]
        if j == m - 1:
            for t in tgt: c.x(t)
            add_gidney_topccx(c, [A.ONE, None, A.ONE], tgt)
            for t in tgt: c.x(t)
            continue
        sig = W(j + m + 3)
        qsrc = [W(j + m + 3 + k) for k in range(0, m - 1 - j)]
        A.frame(c, sig, tgt)
        for w in qsrc: c.x(w)
        add_gidney_topccx(c, [A.ONE, ("~", sig)] + qsrc + [A.ONE], tgt)
        for w in qsrc: c.x(w)
        A.frame(c, sig, tgt)


def st_centre_q35(c, X, m=7):
    A = core.A
    lo = 2 * (9 - m)
    cw = X[22 - m]
    tgt = X[lo:22 - m]
    A.frame(c, cw, tgt)
    qs = [X[22 - m + t] for t in range(0, m)]
    for w in qs: c.x(w)
    add_gidney_topccx(c, [A.ONE, ("~", cw)] + qs + [A.ONE], tgt)
    for w in qs: c.x(w)
    A.frame(c, cw, tgt)
    for w in X[22 - m:22]: c.x(w)


def erase_excess_P_q35(c, P):
    """U5 NORM excess P erasure for width 35 (c.rare = 34)."""
    for j in range(2, 10): c.cx(P[j], P[1])
    c.cx(P[4], P[2]); c.cx(P[6], P[2]); c.cx(P[8], P[2]); c.cx(P[8], P[4])
    f0, f1, f2, f3 = P[1], P[2], P[4], P[8]
    c.rare = c.free[0]
    c.reclaim([c.rare])
    c.swap(P[9], c.rare)
    c.free_([P[9]])
    c.cx(f3, P[6]); c.cx(f3, P[7]); c.and_erase(P[6], f0, P[7])
    c.cx(f3, P[3]); c.cx(f2, P[3]); c.cx(P[6], f1); c.and_erase(f1, f0, P[3]); c.cx(P[6], f1)
    c.cx(f3, P[5]); c.cx(P[6], P[5]); c.cx(P[6], f2); c.and_erase(f2, f0, P[5]); c.cx(P[6], f2)
    c.and_erase(f2, f1, P[6])
    return [f0, f1, f2, f3]


# =====================================================================
# 2. Stage 4: Optimized Q35 DIV1 (bundled j=7,8 + cross4 deferral to j=6!)
# =====================================================================

def div1_q35_opt(c, delta, v):
    """Optimized m=7 DIV1 at Q=35:
    - j=6: pays deferred cross (c2_7) AND deferred cross4 (c4_7) via exact 1-CCZ (0.50 T)
    - j=7,8 bundled: j=8 frees rm5 early (paying d7[1] + c1_7 CZ -> C=4 for L=9 -> 12.50 T)
      and erases c2_8 via exact 1-CCZ (0.50 T); j=7 frees rm4 early (C=6 for L=8 -> 10.00 T)
      and defers c4_7 to j=6! Saves -1.50 T raw vs test_stages1to9.py!
    - j=14..17: 4-kept bundled tail replay.
    """
    c.tag("DIV1")
    r = dict(enumerate(delta))
    sig = {}
    cross = c.bit()
    cross4 = c.bit()
    _compute_s_carry = front._compute_s_carry
    _erase_s_carry = front._erase_s_carry

    def _step_params(j):
        a = sig[j]
        p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
        def dig(k):
            if k == 13 - j: return ONE
            i = k + j - 6
            return v[i] if i >= 0 else sig.get(-i)
        bits = [dig(k) for k in range(p, 14 - j)] + [None]
        neg = [dig(k) for k in range(p, 6 - j)]
        return a, p, dig, bits, neg

    def step(j, tgt, low=False):
        a = sig[j]
        p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
        def dig(k):
            if k == 13 - j: return ONE
            i = k + j - 6
            return v[i] if i >= 0 else sig.get(-i)
        bits = [dig(k) for k in range(p, 14 - j)] + [None]
        if j <= 2:
            bits[:2] = [ONE, -1]; assert bits[2] == a; bits[2] = -2
        cin = None; neg = []
        if j <= 2:
            neg = bits[2 : 2 + j]
        else:
            neg = [dig(k) for k in range(p, 6 - j)]
            if j <= 5: cin = dig(p - 1); neg.append(cin)
            elif j == 6: cin = a
            elif j <= 15:
                x, y = dig(-7), dig(-6)
                flip = [dig(k) for k in (-7, -6) if k + j < 6]
                for w in tgt: c.xor(w, ONE, a)
                c.flip(neg); c.flip(flip)
                c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                if low: NW.game_add(c, [x] + bits, [y] + tgt, a, {}, len(c.free))
                else: core.plus(c, [x] + bits, [y] + tgt, a)
                c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                c.xor(y, a, sig[6], ONE if sig[6] in flip else None)
                c.flip(flip); c.flip(neg)
                for w in tgt: c.xor(w, ONE, a)
                return
            else: cin = dig(-6)

        def frame():
            for t in tgt: c.xor(t, ONE, a)
        frame()
        neg = [z for z in neg if z != -2]; c.flip(neg)
        start = len(c.ops); blk = len(c.blocks)
        if j == 5:
            pos5 = len(c.ops); d5 = NW.fwd(c, bits, tgt, cin)
            def undo_div1_j5(bits=bits, tgt=tgt, cin=cin, d5=d5, a=a, s4=sig[4], s3=sig[3]):
                c.flip(tgt)
                NW._xor_src(c, bits[0], tgt[0]); NW._xor_lit(c, NW._lit(cin), tgt[0])
                c1 = _compute_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), d5.get(1))
                c.xor(tgt[0], ONE, a); c.free_([tgt[0]])
                NW._xor_src(c, bits[1], tgt[1]); c.cx(c1, tgt[1])
                c2 = _compute_s_carry(c, NW, bits[1], tgt[1], ("w", c1, 0), d5.get(2))
                c.xor(tgt[1], ONE, s4, s3, a); c.free_([tgt[1]])
                NW.game_add(c, bits[2:], tgt[2:], c2, {k-2:m for k,m in d5.items() if k>2}, len(c.free))
                c.reclaim([tgt[1]]); c.xor(tgt[1], ONE, s4, s3, a)
                _erase_s_carry(c, NW, bits[1], tgt[1], ("w", c1, 0), c2)
                c.reclaim([tgt[0]]); c.xor(tgt[0], ONE, a)
                _erase_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), c1)
                c.flip(tgt)
            c.install(pos5, undo_div1_j5)
        elif j == 6:
            pos6 = len(c.ops); d6 = NW.fwd(c, bits, tgt, cin)
            def undo_div1_j6(bits=bits, tgt=tgt, cin=cin, d6=d6, a=a,
                             s5=sig[5], s4=sig[4], s3=sig[3], s2=sig[2]):
                # Remember inside j=6 frame: neg=[s3, s2, s1] are FLIPPED (~s3, ~s2, ~s1)!
                # bits[0]=~s3, bits[1]=~s2, bits[2]=~s1; s4, s5, s6(=cin=a), s7(=tgt[-1]^1^s6? Wait: s7!)
                # Wait: what does tgt[-1] hold right before game_add?
                # After j=6 forward, tgt[-1] = r[8] = sig[7] (unframed!). Inside j=6 frame: r[8] = ~s7 ^ s6,
                # then c.flip(tgt) flips r[8] -> s7 ^ s6! Wait: check skip's undo_div1_j6 line 222!
                # In skip, s_top = tgt[-1] holds s7 ^ s6 ^ ... NO! At j=6, r[8] = sig[7] was the OUTPUT of j=6!
                # Wait: at entry to undo_div1_j6 (after c.flip(tgt)):
                #   In forward j=6: frame() XORed (1^s6) into tgt, so tgt[-1] ended as (sig[7] ^ 1 ^ s6) AFTER fwd?
                #   NO! At end of j=6, frame() un-XORed (1^s6), so r[8] == sig[7] (unframed!).
                #   Then in reverse, step 6 enters frame() -> tgt[-1] = sig[7] ^ 1 ^ s6, then c.flip(tgt) -> tgt[-1] = sig[7] ^ s6!
                #   WAIT A SECOND! Check skip's undo_div1_j6 line 222: s_top = tgt[-1] == s7 ^ s6!
                #   Let's pay cross AND cross4 using exact UNFRAMED s2..s7, c1_6(tgt[1]), c2_6(w_c2)!
                c.flip(tgt)
                NW._xor_src(c, bits[0], tgt[0]); NW._xor_lit(c, NW._lit(cin), tgt[0])
                c.xor(tgt[0], ONE, s5, s4, a); c.free_([tgt[0]])
                c.xor(tgt[1], a, s4, bits[0], bits[1])
                if 1 in d6: c.z(tgt[1], d6[1])
                c.xor(s4, ONE, a, bits[0])
                c.cx(tgt[1], bits[1]); c.cx(tgt[1], s4)
                w_c2 = c.and_compute(bits[1], s4)
                c.cx(tgt[1], w_c2); c.cx(tgt[1], s4); c.cx(tgt[1], bits[1])
                c.xor(s4, ONE, a, bits[0])
                if 2 in d6: c.z(w_c2, d6[2])
                s_top = tgt[-1]
                # 1. Pay cross (c2_7) — exact skip formula!
                c.neg(cross)
                for u, wv in ((cin, s5), (cin, s4), (s5, s4)): c.cz(u, wv, cross)
                for u in (s5, bits[1], bits[2], tgt[2], tgt[1], w_c2): c.cz(s_top, u, cross)
                # 2. Pay cross4 (c4_7) via exact 256/256 verified formula!
                # Temporarily recover unframed s2, s3, s7 on (bits[1], bits[0], s_top):
                #   bits[0] = ~s3, bits[1] = ~s2, s_top = s7 ^ s6 (cin == s6 == a)!
                c.x(bits[0]); c.x(bits[1]); c.cx(cin, s_top)
                # Now: bits[1]=s2, bits[0]=s3, s4=s4, s5=s5, cin=s6, s_top=s7, tgt[1]=c1_6, w_c2=c2_6!
                ws6 = {"s2": bits[1], "s3": bits[0], "s4": s4, "s5": s5, "s6": cin,
                       "s7": s_top, "c1": tgt[1], "c2": w_c2}
                # Exact 256/256 formula:
                #   c4_7 = (s3^s4)*(s2^s7)*(s5^s6^c1^c2)
                #        ^ 1 ^ s3 ^ s4 ^ s5
                #        ^ s2*s4 ^ s2*s5 ^ s2*s6 ^ s2*s7 ^ s2*c1 ^ s2*c2
                #        ^ s3*s6 ^ s3*s7 ^ s3*c1 ^ s3*c2 ^ s4*c2 ^ s5*c2
                c.neg(cross4)
                for k_l in ("s3", "s4", "s5"):
                    c.z(ws6[k_l], cross4)
                for k1, k2 in (("s2","s4"),("s2","s5"),("s2","s6"),("s2","s7"),("s2","c1"),("s2","c2"),
                               ("s3","s6"),("s3","s7"),("s3","c1"),("s3","c2"),("s4","c2"),("s5","c2")):
                    c.cz(ws6[k1], ws6[k2], cross4)
                # 1-CCZ: (s3^s4) * (s2^s7) * (s5^s6^c1^c2)
                c.cx(s4, bits[0])                      # bits[0] = s3 ^ s4
                c.cx(s_top, bits[1])                   # bits[1] = s2 ^ s7
                c.xor(s5, cin, tgt[1], w_c2)           # s5 = s5 ^ s6 ^ c1 ^ c2
                c.ccz(bits[0], bits[1], s5, cross4)
                c.xor(s5, cin, tgt[1], w_c2)
                c.cx(s_top, bits[1])
                c.cx(s4, bits[0])
                # Restore framed bits[0]=~s3, bits[1]=~s2, s_top=s7^s6!
                c.cx(cin, s_top); c.x(bits[1]); c.x(bits[0])
                # Continue standard skip j=6 reverse!
                m1 = c.hmr(tgt[1]); c.free_([tgt[1]])
                c.z(cin, m1)
                c.cx(cin, bits[0]); c.cx(s4, s5); c.cz(bits[0], s5, m1); c.cx(s4, s5); c.cx(cin, bits[0])
                NW.game_add(c, bits[2:], tgt[2:], w_c2, {k-2:m for k,m in d6.items() if k>2}, len(c.free))
                m2 = c.hmr(w_c2); c.free_([w_c2])
                c.z(cin, m2)
                c.xor(s4, ONE, bits[0]); c.cx(cin, bits[1]); c.cz(bits[1], s4, m2); c.cx(cin, bits[1]); c.xor(s4, ONE, bits[0])
                c.xor(bits[1], ONE, cin, s4, bits[0])
                c.cx(cin, bits[0]); c.cx(s4, s5); c.ccz(bits[1], bits[0], s5, m2); c.cx(s4, s5); c.cx(cin, bits[0])
                c.xor(bits[1], ONE, cin, s4, bits[0])
                c.reclaim([tgt[1]]); c.xor(tgt[1], a, s4, bits[0])
                c.reclaim([tgt[0]]); c.xor(tgt[0], ONE, s5, s4, a)
                c.flip(tgt)
            c.install(pos6, undo_div1_j6)
        else:
            core.plus(c, bits, tgt, cin)
        if j <= 2:
            def emit(slot, w):
                if slot == -2: c.x(w)
            c.ops[start+1:-1] = splice(c, c.ops[start+1:-1], {-1, -2}, a, emit)
            c.blocks[blk] = splice(c, c.blocks[blk], {-1, -2}, a, emit)
        c.flip(neg); frame()

    # Rows j = 1..6
    for j in range(1, 7):
        sig[j] = r[15 - j]
        if j == 5:
            r[-1], r[-2] = c.alloc(2); c.xor(r[-1], ONE, sig[4], sig[3]); c.x(r[-2])
        if j == 6:
            r[-3] = c.alloc()[0]; c.xor(r[-3], ONE, sig[5], sig[4])
        p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}[j]
        step(j, [r[k] for k in range(p, 15 - j)])

    # Bundled j=7 and j=8! (allocates r[-4], r[-5] inside j=7, runs fwd j=7 and fwd j=8;
    # reverse runs j=8 freeing r[-5] early [C=4, L=9 -> 12.50 T] + 1-CCZ c2_8 [0.50 T],
    # then j=7 freeing r[-4] early [C=6, L=8 -> 10.00 T] + deferring c4_7 to j=6 [0.50 T]!)
    r[-4], r[-5] = c.alloc(2)
    c.xor(r[-4], sig[6], sig[4]); c.xor(r[-5], sig[6], sig[5])
    sig[7] = r[8]
    a7, p7, dig7, bits7, neg7 = _step_params(7)
    tgt7 = [r[k] for k in range(-5, 8)]
    x7, y7 = dig7(-7), dig7(-6)
    flip7 = [dig7(k) for k in (-7, -6) if k + 7 < 6]
    pos78 = len(c.ops)
    for w in tgt7: c.xor(w, ONE, a7)
    c.flip(neg7); c.flip(flip7)
    c.xor(a7, x7, sig[6], ONE if sig[6] in flip7 else None)
    d7 = NW.fwd(c, [x7] + bits7, [y7] + tgt7, a7)
    c.xor(a7, x7, sig[6], ONE if sig[6] in flip7 else None)
    c.xor(y7, a7, sig[6], ONE if sig[6] in flip7 else None)
    c.flip(flip7); c.flip(neg7)
    for w in tgt7: c.xor(w, ONE, a7)

    sig[8] = r[7]
    a8, p8, dig8, bits8, neg8 = _step_params(8)
    tgt8 = [r[k] for k in range(-5, 7)]
    x8, y8 = dig8(-7), dig8(-6)
    flip8 = [dig8(k) for k in (-7, -6) if k + 8 < 6]
    for w in tgt8: c.xor(w, ONE, a8)
    c.flip(neg8); c.flip(flip8)
    c.xor(a8, x8, sig[6], ONE if sig[6] in flip8 else None)
    d8 = NW.fwd(c, [x8] + bits8, [y8] + tgt8, a8)
    c.xor(a8, x8, sig[6], ONE if sig[6] in flip8 else None)
    c.xor(y8, a8, sig[6], ONE if sig[6] in flip8 else None)
    c.flip(flip8); c.flip(neg8)
    for w in tgt8: c.xor(w, ONE, a8)

    def undo_div1_j78():
        rm5, rm4, rm3 = r[-5], r[-4], r[-3]
        s2, s3, s4, s5, s6, s7, s8 = sig[2], sig[3], sig[4], sig[5], sig[6], sig[7], sig[8]
        # --- PART A: Reverse j=8 (unframed entry -> frame -> early free rm5 -> L=9 C=4 -> unframe -> 1-CCZ c2_8) ---
        src8_f = [x8] + bits8
        tgt8_f = [y8] + tgt8
        for w in tgt8: c.xor(w, ONE, a8)
        c.flip(neg8); c.flip(flip8)
        c.xor(y8, a8, s6, ONE if s6 in flip8 else None)
        c.xor(a8, x8, s6, ONE if s6 in flip8 else None)
        c.flip(tgt8_f)
        # Bit 0 (y8 = ~s4 -> flipped to s4)
        NW._xor_src(c, src8_f[0], tgt8_f[0]); NW._xor_lit(c, NW._lit(a8), tgt8_f[0])
        c1_8 = _compute_s_carry(c, NW, src8_f[0], tgt8_f[0], NW._lit(a8), d8.get(1))
        # Bit 1 (rm5): restore rm5 to ~rm5_pre8 = rm5_post7 ^ s8
        NW._xor_src(c, src8_f[1], rm5); c.cx(c1_8, rm5)
        c2_8 = _compute_s_carry(c, NW, src8_f[1], rm5, ("w", c1_8, 0), d8.get(2))
        _erase_s_carry(c, NW, src8_f[0], tgt8_f[0], NW._lit(a8), c1_8)
        # Free rm5 right now! Currently rm5 = rm5_post7 ^ s8, and a8 = s8 ^ (~s5) ^ s6 = s8 ^ x8 ^ s6!
        # Also rm5_post7 = 1 ^ s4 ^ s5 ^ s6 ^ c1_7 (where c1_7 = 1 ^ s5*s6 ^ s5*s7 ^ s6*s7)!
        # Let's check: currently x8 = ~s5, y8 = s4 (flipped twice: flip8 + flip(tgt8_f)!), s6 = s6, s7 = s7!
        # Transform rm5 -> c1_7 directly:
        #   rm5 ^ (a8 ^ x8 ^ s6) = rm5_post7
        #   rm5_post7 ^ (s4 ^ s5 ^ s6 ^ 1) = rm5_post7 ^ y8 ^ (~x8) ^ s6 ^ 1 = rm5_post7 ^ y8 ^ x8 ^ s6
        #   => rm5 ^ a8 ^ y8 = c1_7!! (WAIT: check! x8 cancels x8 and s6 cancels s6!
        #      Let's verify: (rm5_post7 ^ s8) ^ (s8 ^ x8 ^ s6) ^ s4 = rm5_post7 ^ (~s5) ^ s6 ^ s4
        #      = (s4^s5^s6^s5*s6^s5*s7^s6*s7) ^ (1^s5) ^ s6 ^ s4 = 1 ^ s5*s6 ^ s5*s7 ^ s6*s7 == c1_7!! WHOA!!)
        c.xor(rm5, a8, y8)
        if 1 in d7: c.z(rm5, d7[1])
        m_c17 = c.hmr(rm5); c.free_([rm5])
        # Pay (-1)^(m_c17 * c1_7) = (-1)^(m_c17 * (1 ^ s5*s6 ^ s5*s7 ^ s6*s7)):
        # Wait: currently x8 = ~s5, s6 = s6, s7 = s7! Temporarily flip x8 -> s5:
        c.x(x8)
        c.neg(m_c17); c.cz(x8, s6, m_c17); c.cz(x8, s7, m_c17); c.cz(s6, s7, m_c17)
        c.x(x8)
        # Upper j=8 adder: L=9 in C=4 clean wires (12.50 T)!
        NW.game_add(c, src8_f[2:], tgt8_f[2:], c2_8, {k-2:m for k,m in d8.items() if k>2}, len(c.free))
        # Unflip and unframe j=8 (skipping rm5 which stays FREE!)
        c.flip([y8] + tgt8[1:])
        c.xor(a8, x8, s6, ONE if s6 in flip8 else None)
        c.flip(flip8); c.flip(neg8)
        for w in tgt8[1:]: c.xor(w, ONE, a8)
        # Now ALL wires s2..s8, rm4, rm3 hold their EXACT UNFRAMED post7 values!
        # Erase c2_8 via HMR + exact 256/256 1-CCZ formula (0.50 T)!
        # c2_8 = (s3^s5)*(s6^s8)*(s4^s7^rm4) ^ 1 ^ s3 ^ s4 ^ s6 ^ rm4
        #      ^ s2*s5 ^ s2*s8 ^ s3*s4 ^ s3*s5 ^ s3*s6 ^ s3*s8
        #      ^ s4*s6 ^ s4*s7 ^ s4*s8 ^ s5*s6 ^ s5*s7 ^ s5*rm3 ^ s6*s8 ^ s8*rm3
        m_c28 = c.hmr(c2_8); c.free_([c2_8])
        ws8 = {"s2": s2, "s3": s3, "s4": s4, "s5": s5, "s6": s6, "s7": s7, "s8": s8, "rm4": rm4, "rm3": rm3}
        c.neg(m_c28)
        for kl in ("s3", "s4", "s6", "rm4"):
            c.z(ws8[kl], m_c28)
        for k1, k2 in (("s2","s5"),("s2","s8"),("s3","s4"),("s3","s5"),("s3","s6"),("s3","s8"),
                       ("s4","s6"),("s4","s7"),("s4","s8"),("s5","s6"),("s5","s7"),("s5","rm3"),
                       ("s6","s8"),("s8","rm3")):
            c.cz(ws8[k1], ws8[k2], m_c28)
        c.cx(s5, s3); c.cx(s8, s6); c.xor(rm4, s4, s7)
        c.ccz(s3, s6, rm4, m_c28)
        c.xor(rm4, s4, s7); c.cx(s8, s6); c.cx(s5, s3)

        # --- PART B: Reverse j=7 (rm5 ALREADY free! Free rm4 BEFORE game_add -> C=6, L=8 = 10.00 T! Defer c4_7!) ---
        src7_f = [x7] + bits7
        tgt7_f = [y7] + tgt7
        for w in tgt7[1:]: c.xor(w, ONE, a7)
        c.flip(neg7); c.flip(flip7)
        c.xor(y7, a7, s6, ONE if s6 in flip7 else None)
        c.xor(a7, x7, s6, ONE if s6 in flip7 else None)
        c.flip([y7] + tgt7[1:])
        # Bit 0: restore y7 = ~pre_0
        NW._xor_src(c, src7_f[0], tgt7_f[0]); NW._xor_lit(c, NW._lit(a7), tgt7_f[0])
        # Bit 1 (rm5): ALREADY freed and d7[1] ALREADY paid!
        # Bit 2 (rm4): transform in-place to c2_7, pay d7[2]
        c.xor(rm4, ONE, a7, x7, src7_f[1], src7_f[2])
        if 2 in d7: c.z(rm4, d7[2])
        # Bit 3 (rm3): transform in-place to c3_7, pay d7[3]
        c.xor(rm3, a7, x7, y7, src7_f[1], src7_f[2], src7_f[3])
        if 3 in d7: c.z(rm3, d7[3])
        # Compute w_c4 = MAJ(src7_f[3], pre_3, c3_7) onto clean wire (1 T), pay d7[4]
        c.xor(a7, ONE, x7, y7, src7_f[1], src7_f[2])
        c.cx(rm3, src7_f[3]); c.cx(rm3, a7)
        w_c4 = c.and_compute(src7_f[3], a7)
        c.cx(rm3, w_c4); c.cx(rm3, a7); c.cx(rm3, src7_f[3])
        c.xor(a7, ONE, x7, y7, src7_f[1], src7_f[2])
        if 4 in d7: c.z(w_c4, d7[4])
        # Erase c3_7 on rm3 using c2_7 on rm4 (0 T) & free rm3
        c.xor(a7, x7, src7_f[1])
        c.cx(rm4, rm3); c.cx(rm4, src7_f[2]); c.cx(rm4, a7)
        c.and_erase(src7_f[2], a7, rm3)
        c.cx(rm4, a7); c.cx(rm4, src7_f[2]); c.xor(a7, x7, src7_f[1])
        # EARLY FREE rm4 (c2_7) via cross -> C = 6 for L = 8 (10.00 T vs 10.50 T!!)!
        c.ops.append(("HMR", rm4, cross)); c.free_([rm4])
        # Upper j=7 adder: L=8 in C=6 clean wires (10.00 T, 0.50 T cheaper!)
        NW.game_add(c, src7_f[4:], tgt7_f[4:], w_c4, {k-4:m for k,m in d7.items() if k>4}, len(c.free))
        # DEFER w_c4 (c4_7) via cross4 -> paid in j=6 (0.50 T)!
        c.ops.append(("HMR", w_c4, cross4)); c.free_([w_c4])
        # Reclaim rm3, rm4, rm5 and restore framed ~pre_3, ~pre_2, ~pre_1!
        c.reclaim([rm3]); c.xor(rm3, a7, x7, y7, src7_f[1], src7_f[2])
        c.reclaim([rm4]); c.xor(rm4, ONE, a7, x7, src7_f[1])
        c.reclaim([rm5]); c.xor(rm5, a7, x7, y7)
        c.flip(tgt7_f)
        c.xor(a7, x7, s6, ONE if s6 in flip7 else None)
        c.flip(flip7); c.flip(neg7)
        for w in tgt7: c.xor(w, ONE, a7)

    c.install(pos78, undo_div1_j78)

    # Rows j = 9..13
    for j in range(9, 14):
        sig[j] = r[15 - j]
        step(j, [r[k] for k in range(-5, 15 - j)])

    # Bundled tail j = 14..17 (4-kept restore_bundle)
    bundle_start = len(c.ops); debts_tail = {}
    for j in range(14, 18):
        sig[j] = r[15 - j]
        a, p, dig, bits, neg = _step_params(j)
        tgt = [r[k] for k in range(p, 15 - j)]
        if j <= 15:
            x, y = dig(-7), dig(-6)
            flip = [dig(k) for k in (-7, -6) if k + j < 6]
            for w in tgt: c.xor(w, ONE, a)
            c.flip(neg); c.flip(flip)
            c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            debts_tail[j] = NW.fwd(c, [x] + bits, [y] + tgt, a)
            c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            c.xor(y, a, sig[6], ONE if sig[6] in flip else None)
            c.flip(flip); c.flip(neg)
            for w in tgt: c.xor(w, ONE, a)
        else:
            cin = dig(-6)
            for w in tgt: c.xor(w, ONE, a)
            c.flip(neg)
            debts_tail[j] = NW.fwd(c, bits, tgt, cin)
            c.flip(neg)
            for w in tgt: c.xor(w, ONE, a)
    sig[18] = r[-3]
    b0, b1 = c.hmr(r[-5]), c.hmr(r[-4])
    c.free_([r[-5], r[-4]])

    def restore_bundle():
        c.reclaim([r[-5], r[-4]])
        c.xor(r[-4], sig[6], sig[4]); c.xor(r[-5], sig[6], sig[5])
        for j in range(7, 14): step(j, [r[-5], r[-4]], True)
        kept = {}
        for j in (14, 15, 16, 17):
            a, p, dig, bits, neg = _step_params(j)
            low = [r[-5], r[-4]]
            for w in low: c.xor(w, ONE, a)
            c.flip(neg)
            if j < 16:
                x, y = dig(-7), dig(-6)
                c.cx(x, y); c.cx(sig[6], a)
                cb = c.and_compute(a, y)
                c.cx(sig[6], a); c.cx(x, y); c.cx(x, cb)
            else: cb = dig(-6)
            c.cx(cb, bits[0]); c.cx(cb, low[0])
            if j > 14:
                carry = c.and_compute(bits[0], low[0])
                c.cx(cb, carry); c.xor(low[1], bits[1], carry)
            else:
                carry = None
                c.ccx(bits[0], low[0], low[1]); c.xor(low[1], bits[1], cb)
            c.cx(cb, low[0]); c.cx(cb, bits[0]); c.xor(low[0], bits[0], cb)
            if j == 14 and len(c.free) < 4:
                x, y = dig(-7), dig(-6)
                c.cx(x, cb); c.cx(x, y); c.cx(sig[6], a)
                c.and_erase(a, y, cb)
                c.cx(sig[6], a); c.cx(x, y)
                cb = None
            c.flip(neg)
            for w in low: c.xor(w, ONE, a)
            kept[j] = (cb, carry)
        c.z(r[-5], b0); c.z(r[-4], b1)
        for j in (17, 16, 15, 14):
            a, p, dig, bits, neg = _step_params(j)
            cb, carry = kept[j]
            tgt = [r[k] for k in range(p, 15 - j)]
            debts = debts_tail[j]
            virtual = int(j < 16)
            for w in tgt: c.xor(w, ONE, a)
            c.flip(neg); c.flip(tgt)
            if j == 14 and cb is None:
                x, y = dig(-7), dig(-6)
                c.cx(x, y); c.cx(sig[6], a)
                cb = c.and_compute(a, y)
                c.cx(sig[6], a); c.cx(x, y); c.cx(x, cb)
            if virtual: c.z(cb, debts[1])
            n = virtual + int(carry is not None)
            remaining = {s - n: m for s, m in debts.items() if s > n}
            if carry is not None:
                c.z(carry, debts[n])
                NW.game_add(c, bits[1:], tgt[1:], carry, remaining, len(c.free))
                c.xor(tgt[0], bits[0], cb)
            else:
                NW.game_add(c, bits, tgt, cb, remaining, len(c.free))
            c.flip(tgt)
            if carry is not None:
                c.cx(cb, carry); c.cx(cb, bits[0]); c.cx(cb, tgt[0])
                c.and_erase(bits[0], tgt[0], carry)
                c.cx(cb, tgt[0]); c.cx(cb, bits[0])
            if virtual:
                x, y = dig(-7), dig(-6)
                c.cx(x, cb); c.cx(x, y); c.cx(sig[6], a)
                c.and_erase(a, y, cb)
                c.cx(sig[6], a); c.cx(x, y)
            c.flip(neg)
            for w in tgt: c.xor(w, ONE, a)

    c.install(bundle_start, restore_bundle)
    c.tag("DIV1_LOW")
    c.x(sig[1])
    return [sig[i] for i in range(18, 0, -1)]


# =====================================================================
# 3. Stage 5: FOLD_K (Q35, 9.50 T)
# =====================================================================

def saturate_q35(c, F, D, v):
    c.tag("FOLD_K")
    a, b, d, g = F
    start = len(c.ops)
    c.low_debt = c.bit(); c.scale_debt = c.bit()
    i = c.alloc()[0]
    c.swap(c.rare, i); c.cx(g, i); c.free_([c.rare]); c.free.insert(0, c.free.pop())
    c.cx(i, a); c.cx(g, b); c.cx(g, d)
    c.cx(i, D[0]); c.xor(D[1], g, i)
    c.cx(g, i); c.zp(i, 1 << 62); c.cx(g, i)
    mg = c.hmr(g); mi = c.hmr(i)
    c.free_([g, i])
    c.scale_holds = c.free[:3]
    assert g not in c.scale_holds

    def rebuild():
        c.reclaim([g] + c.scale_holds)
        tree, fi = scale.specs(c.variant)[0]
        joint = D + v
        low = c.scale_holds
        inputs = joint + low[:1]
        aux_i = scale.project(c, inputs, fi)
        first = c.and_compute(a, b)
        e = c.and_compute(first, d)
        c.and_erase(a, b, first)
        e1 = c.and_compute(e, aux_i)
        c.cx(e1, e)
        scale.drop(c, inputs, fi, aux_i)
        st1 = len(c.ops)
        t = c.alloc()[0]
        scale._and_affine_pair(c, joint + low, *scale.PRE_NINE, t)
        undo1 = c.mirror(c.ops[st1:])
        c.ccx(e, t, g)
        c.ops.extend(undo1); c.free_([t])
        scale.retire(c, joint, low, 2)
        scale.retire(c, joint, low, 1)
        i_r = c.alloc()[0]
        l, w, vv, A_m, B_m = scale.PRE_EIGHT
        st2 = len(c.ops)
        t, u = c.alloc(2)
        scale._and_affine_pair(c, inputs, A_m, B_m, t)
        scale._xor_mask(c, inputs, vv, t)
        scale._and_wire_affine(c, inputs, t, w, u)
        scale._xor_mask(c, inputs, l, u)
        undo2 = c.mirror(c.ops[st2:])
        c.ccx(e1, u, i_r)
        c.ops.extend(undo2); c.free_([t, u])
        c.cx(i_r, g); c.cx(e1, e)
        m_e1 = c.hmr(e1); c.free_([e1])
        L0_fi, La_fi, Lb_fi = scale.PRE_FI
        if L0_fi & 1: c.z(e, m_e1)
        for k_i, w_i in enumerate(inputs):
            if (L0_fi >> (k_i + 1)) & 1: c.cz(e, w_i, m_e1)
        e_bit = 1 << (len(inputs) + 1)
        scale._ccz_affine_triple(c, inputs + [e], e_bit, La_fi, Lb_fi, m_e1)
        c.ops.append(("HMR", e, c.fold_e_phase)); c.free_([e])
        scale.retire(c, joint, low, 0)
        c.z(i_r, mi); c.z(g, mg); c.z(g, c.scale_debt)
        c.cx(i_r, D[0]); c.xor(D[1], g, i_r)
        c.cx(i_r, a); c.cx(g, b); c.cx(g, d)
        c.z(a, c.low_debt)
        c.x(a); c.and_erase(a, g, i_r); c.x(a)

    c.install(start, rebuild)
    return F[:3]


# =====================================================================
# 4. Stage 6: Optimized Q35 DIV2 (j=12 in-place c1 + free u[-1] + 1-CCZ c2!)
# =====================================================================

def div2_q35_opt(c, D, v):
    """m=7 DIV2 at Q=35 with o35_div2's j=12 in-place c1 + free u[-1] + 1-CCZ c2 (-1.00 T!)."""
    c.tag("DIV2")
    _compute_s_carry = front._compute_s_carry
    _erase_s_carry = front._erase_s_carry
    sign = c.alloc()[0]
    c.cx(D[-1], sign)
    u = dict(enumerate(D + [sign]))
    div = [ONE] + v + [ONE]
    for j in range(1, 12):
        t = 9 - j
        lo = t if j <= 9 else 0
        s = u[19 - j]
        win = [u[i] for i in range(lo, 19 - j)]
        if j <= 9: cin = None
        elif j == 10: cin = s
        else: cin = v[0]
        if j == 1:
            for z in win: c.xor(z, ONE, s)
            pos = len(c.ops)
            debts = NW.fwd(c, div, win, None)
            def undo_first(win=win, debts=debts):
                top = win[-1]
                bit = c.hmr(top)
                c.neg(bit)
                c.free_([top])
                low = win[:-1]
                c.flip(low)
                keep = c.scale_holds
                c.free[:] = [w for w in c.free if w not in keep] + keep[::-1]
                c.x(low[0])
                cw = {1: ("w", low[0], 1)}
                for i in range(1, 9):
                    NW._xor_src(c, div[i], low[i])
                    NW._xor_lit(c, cw[i], low[i])
                    if i < 8:
                        p = _compute_s_carry(c, NW, div[i], low[i], cw[i], debts.get(i+1))
                        cw[i+1] = ("w", p, 0)
                assert [cw[i][1] for i in (2,3,4)] == keep
                t8 = cw[8][1]
                c.z(t8, bit)
                c.x(t8); c.x(low[8]); c.cz(t8, low[8], bit); c.x(t8); c.x(low[8])
                for i in (7,6,5,4):
                    _erase_s_carry(c, NW, div[i], low[i], cw[i], cw[i+1][1])
                c.flip(low)
                c.reclaim([top])
                c.x(top)
            c.install(pos, undo_first)
            for z in win: c.xor(z, ONE, s)
        else:
            core.row(c, s, div[lo - t :], win, cin)

    # j=12: allocate u[-1] = u[8] ^ v[0], in-place c1 on u[-1] + free u[-1] + 1-CCZ c2 (-1.00 T!)
    pos12 = len(c.ops)
    u[-1] = c.alloc()[0]
    c.xor(u[-1], u[8], v[0])
    s12 = u[7]
    win12 = [u[i] for i in range(-1, 7)]   # [u[-1], u0..u6] (8 bits)
    a12, b12 = div[0], div[1]              # ONE, v[0]
    sub12 = div[2:]                        # [v[1], v[2], v[3], v[4], v[5], v[6], ONE]
    for w_i in win12: c.xor(w_i, ONE, s12)
    c.xor(s12, a12)
    d12 = NW.fwd(c, [a12] + sub12, [b12] + win12, s12)
    c.xor(s12, a12); c.cx(s12, b12)
    for w_i in win12: c.xor(w_i, ONE, s12)

    def undo_div2_j12(u=u, v=v, s12=s12, d12=d12, sub12=sub12):
        um1 = u[-1]; u8 = u[8]; v0, v1 = v[0], v[1]
        tgt_hi = [u[i] for i in range(7)]  # u[0..6] (7 bits, L=5)
        src_hi = sub12[1:] + [None]        # [v[2]..v[6], ONE, None]
        # 1. Recover c1 = 1 ^ (~v0 & s12) in-place on um1 (0 T)
        c.xor(um1, v1, u8, v0)
        if 1 in d12: c.z(um1, d12[1])
        # 2. Compute c2 = MAJ(v1, b1, c1) onto clean w_c2 (1 T), where b1 = u8 ^ v0 ^ 1 ^ s12
        c.cx(v0, u8); c.xor(u8, ONE, s12)
        c.cx(um1, v1); c.cx(um1, u8)
        w_c2 = c.and_compute(v1, u8)
        c.cx(um1, u8); c.cx(um1, v1); c.cx(um1, w_c2)
        c.xor(u8, ONE, s12); c.cx(v0, u8)
        if 2 in d12: c.z(w_c2, d12[2])
        # 3. Erase c1 = 1 ^ (~v0 & s12) on um1 & PERMANENTLY FREE um1 (0 T -> C=5 for L=5 -> 6.00 T!)
        c.x(um1); c.x(v0)
        c.and_erase(v0, s12, um1)
        c.x(v0)
        # 4. Reverse upper 7 bits u[0..6] (L=5 in C=5 -> 6.00 T, 0 ghosts!)
        for w_i in tgt_hi: c.xor(w_i, ONE, s12)
        c.flip(tgt_hi)
        NW.game_add(c, src_hi, tgt_hi, w_c2, {k-2:m for k,m in d12.items() if k>2}, len(c.free))
        c.flip(tgt_hi)
        for w_i in tgt_hi: c.xor(w_i, ONE, s12)
        # 5. Erase c2 via exact cubic ANF HMR + 1 conditioned CCZ (0.50 T):
        #    c2 = 1 ^ s12 ^ u8 ^ v0 ^ (v1&u8) ^ (v1&v0) ^ (u8&s12) ^ (v0 & s12 & (v1^u8))
        m2 = c.hmr(w_c2); c.free_([w_c2])
        c.neg(m2); c.z(s12, m2); c.z(u8, m2); c.z(v0, m2)
        c.cz(v1, u8, m2); c.cz(v1, v0, m2); c.cz(u8, s12, m2)
        c.cx(u8, v1); c.ccz(v0, s12, v1, m2); c.cx(u8, v1)

    c.install(pos12, undo_div2_j12)

    # j=13..18 with keep_count = min(len(c.free) - 1, 5) = 4 at Q35 (keep 17, 16, 15, 14)
    keep_count = min(len(c.free) - 1, 5)
    keep_js = list(range(17, 17 - keep_count, -1))
    for j in range(13, 18 - keep_count):
        t = 9 - j; lo = -1; s = u[19 - j]
        win = [u[i] for i in range(lo, 19 - j)]
        a, b = div[lo - 2 - t : lo - t]
        for w_i in win: c.xor(w_i, ONE, s)
        c.xor(s, a)
        core.plus(c, [a] + div[lo - t :], [b] + win, s)
        c.xor(s, a); c.cx(s, b)
        for w_i in win: c.xor(w_i, ONE, s)

    bundle_start = len(c.ops)
    debts2 = {}
    for j in range(18 - keep_count, 18):
        t = 9 - j; lo = -1; s = u[19 - j]
        win = [u[i] for i in range(lo, 19 - j)]
        a, b = div[lo - 2 - t : lo - t]
        for w_i in win: c.xor(w_i, ONE, s)
        c.xor(s, a)
        debts2[j] = NW.fwd(c, [a] + div[lo - t :], [b] + win, s)
        c.xor(s, a); c.cx(s, b)
        for w_i in win: c.xor(w_i, ONE, s)

    t18 = 9 - 18; s18 = u[1]; x18, y18 = u[-1], u[0]
    a18, b18 = div[-1 - 2 - t18 : -1 - t18]
    def do_j18():
        i18 = len(c.ops)
        c.cx(a18, b18); h18 = c.and_compute(s18, b18); c.xor(h18, a18); c.xor(x18, ONE, s18)
        undo18 = c.mirror(c.ops[i18:])
        c.xor(y18, x18, h18); c.ccx(x18, h18, y18)
        c.ops.extend(undo18); c.free_([h18])
    do_j18()
    b_um1 = c.hmr(u[-1]); c.free_([u[-1]])

    def restore_div2():
        c.reclaim([u[-1]])
        c.xor(u[-1], u[8], v[0])
        kept = {}
        for j in range(12, 18):
            pos = j - 10; a, b = div[pos - 2], div[pos - 1]
            if j in keep_js:
                c.xor(b, a); wj = c.and_compute(u[19 - j], b); c.xor(b, a)
                c.xor(wj, a); c.xor(u[-1], wj, div[pos])
                kept[j] = wj
            else:
                c.xor(u[-1], a, div[pos]); c.xor(b, a)
                c.ccx(u[19 - j], b, u[-1]); c.xor(b, a)
        c.z(u[-1], b_um1)
        do_j18()
        for j in keep_js:
            t = 9 - j; lo = -1; s = u[19 - j]
            win = [u[i] for i in range(lo, 19 - j)]
            a, b = div[lo - 2 - t : lo - t]
            wj = kept[j]; d = debts2[j]
            for w_i in win: c.xor(w_i, ONE, s)
            c.flip(win)
            if 1 in d: c.z(wj, d[1])
            NW.game_add(c, div[lo - t :], win, wj, {k-1:m for k,m in d.items() if k>1}, len(c.free))
            c.flip(win)
            for w_i in win: c.xor(w_i, ONE, s)
            c.xor(wj, a); c.xor(b, a); c.and_erase(s, b, wj); c.xor(b, a)

    c.install(bundle_start, restore_div2)
    c.tag("DIV2_LOW")
    c.flip(D)
    return D + [sign]


# =====================================================================
# 5. Stages 7-9: FIVE (fwd_topzero), LIFT (branches.py-clean!), RECOVER
# =====================================================================

def fwd_topzero(c, src, tgt, cin):
    n = len(tgt)
    assert n == 6 and len(c.free) >= 1
    src = list(src) + [None] * (n - len(src))
    top = tgt[-1]; w0 = c.alloc(1)[0]; debts = {}
    cur = NW._lit(cin); cur_fresh = False
    slots = [top, w0, top, w0]
    for i in range(n - 1):
        a, bw = src[i], tgt[i]
        f = NW._form_b(a, bw, cur)
        nxt, nfresh = None, False
        if i < n - 2:
            _, xw, yw, ops = f
            NW._emit(c, ops); t = slots[i]; c.and_compute(xw, yw, t); NW._emit(c, ops[::-1])
            NW._xor_lit(c, cur, t); nxt, nfresh = ("w", t, 0), True
        else:
            _, xw, yw, ops = f
            NW._emit(c, ops); c.ccx(xw, yw, top); NW._emit(c, ops[::-1])
            NW._xor_lit(c, cur, top); NW._xor_src(c, src[n - 1], top)
        NW._xor_src(c, a, bw); NW._xor_lit(c, cur, bw)
        if cur_fresh: debts[i] = c.hmr(cur[1])
        cur, cur_fresh = nxt, nfresh
    c.free_([w0])
    return debts


def last_word_q35_fast(c, T, low, m5, m6, m7a, m7b, m8):
    s = T[-1]
    start_all = len(c.ops)
    D, B, A_w = folded.fold(c, T, 3)
    a, b = T[-7], T[-6]
    for q in (a, b): c.cx(T[-5], q); c.x(q)
    x = c.and_compute(A_w, D); c.cx(s, x)
    y = c.and_compute(A_w, B); c.cx(s, y)
    v = c.and_compute(b, y)
    c.x(s); r = c.and_compute(v, s)
    c.cx(y, b); c.cx(s, v)
    src = [a, b, v, -1, -2, None, None, None]
    pos = len(c.ops)
    debts = fwd_topzero(c, src, low[:5] + [low[-1]], x)
    debts.update({5: m5, 6: m6})
    def orient(q, t):
        if q == -1: c.x(t)
    c.ops[pos:] = splice(c, c.ops[pos:], {-1, -2}, r, orient)
    c.cx(s, v); c.cx(y, b)
    c.and_erase(v, s, r); c.x(s)
    c.and_erase(b, y, v)
    c.cx(s, y); c.and_erase(A_w, B, y)
    c.cx(s, x); c.and_erase(A_w, D, x)
    for q in (a, b): c.x(q); c.cx(T[-5], q)
    folded.fold(c, T, 3)

    def reverse_all():
        D2, B2, A2 = folded.fold(c, T, 3)
        a2, b2 = T[-7], T[-6]
        for q in (a2, b2): c.cx(T[-5], q); c.x(q)
        x2 = c.and_compute(A2, D2); c.cx(s, x2)
        y2 = c.and_compute(A2, B2); c.cx(s, y2)
        v2 = c.and_compute(b2, y2)
        c.x(s); r2 = c.and_compute(v2, s)
        c.cx(y2, b2); c.cx(s, v2)
        c.x(y2); c.cx(s, y2); c.and_erase(A2, B2, y2)
        top = low[-1]
        c.free_([top])
        c.flip(low[:-1])
        pos_u = len(c.ops)
        folded._game_add_m7(c, [a2, b2, v2, -1, -2, None, None, None], low, x2, debts, len(c.free), m8, m7a, m7b)
        c.ops[pos_u:] = splice(c, c.ops[pos_u:], {-1, -2}, r2, orient)
        c.flip(low[:-1])
        c.reclaim([top])
        y2 = c.and_compute(A2, B2); c.cx(s, y2); c.x(y2)
        c.cx(s, v2); c.cx(y2, b2)
        c.and_erase(v2, s, r2); c.x(s)
        c.and_erase(b2, y2, v2)
        c.cx(s, y2); c.and_erase(A2, B2, y2)
        c.cx(s, x2); c.and_erase(A2, D2, x2)
        for q in (a2, b2): c.x(q); c.cx(T[-5], q)
        folded.fold(c, T, 3)

    c.install(start_all, reverse_all)


def _roll6_two_clean_bclean(c, src, tgt, cin, debts):
    """Two-clean reverse adder on 8-bit block (L=6) — branches.py-clean (zero HMR inside PUSH/POP!)."""
    assert len(tgt) == 8 and len(c.free) == 2
    L = 6
    def xadd(a, t):
        if a == ONE: c.x(t)
        elif a is not None: c.cx(a, t)
    def basis(i, cw, undo=False):
        a, b = src[i], tgt[i]
        assert isinstance(a, int)
        if not undo: xadd(a, b)
        xadd(cw, a)
        if undo: xadd(a, b)
    def write_sum(i, cw):
        xadd(src[i], tgt[i]); xadd(cw, tgt[i])
    def place(i, cw, tw, cond=None):
        k = i - 1
        basis(k, cw)
        if cond is None: c.and_compute(src[k], tgt[k], tw)
        else: c.cand_compute(src[k], tgt[k], tw, cond)
        basis(k, cw, True)
        if cw is not None: c.cx(cw, tw, cond)
    def clear(i, cw, tw, cond=None):
        k = i - 1
        if cw is not None: c.cx(cw, tw, cond)
        basis(k, cw)
        if cond is None: c.and_erase(src[k], tgt[k], tw, free=False)
        else: c.cand_erase(src[k], tgt[k], tw, cond)
        basis(k, cw, True)
    def pay(i, cw, bit, guard=None):
        k = i - 1
        if cw is not None:
            if guard is not None: c.push_cond(guard)
            c.z(cw, bit)
            if guard is not None: c.pop_cond()
        basis(k, cw)
        if guard is not None: c.push_cond(guard)
        c.cz(src[k], tgt[k], bit)
        if guard is not None: c.pop_cond()
        basis(k, cw, True)
    def pay2(j, cw, bit, guard=None):
        i = j - 2; v, b = tgt[i + 1], src[i + 1]
        pay(j, cw, bit, guard=guard)
        xadd(b, v); c.x(v); basis(i, cw)
        if guard is not None: c.push_cond(guard)
        c.ccz(src[i], tgt[i], v, bit)
        if guard is not None: c.pop_cond()
        basis(i, cw, True); c.x(v); xadd(b, v)

    free = c.alloc(2); G = {}; cw = {0: cin}
    write_sum(0, cw[0])
    for i in range(1, L + 1):
        cw[i] = free[(i - 1) % 2]
        place(i, cw[i - 1], cw[i])
        if i in debts: c.z(cw[i], debts[i])
        write_sum(i, cw[i])
        if i == 2: clear(1, cw[0], cw[1])
        elif 3 <= i < L: G[i - 1] = c.hmr(cw[i - 1])
    # Top bit (i = L = 6)
    basis(L, cw[L])
    c.ccx(src[L], tgt[L], tgt[L + 1])
    basis(L, cw[L], True)
    xadd(cw[L], tgt[L + 1]); xadd(src[L + 1], tgt[L + 1])
    clear(L, cw[L - 1], cw[L])
    G[L - 1] = c.hmr(cw[L - 1])

    # j = 5 (prob 1/2): branches.py-clean! Note: free[1] holds rc[2] iff g5==1 (and |0> iff g5==0!),
    # so HMR(free[1]) OUTSIDE push_cond(g5) is 100% equivalent and satisfies branches.py (`not z.stack`)!
    # Wait: when g5 == 0, free[1] is |0>, so h2 measurement outcome has 0 phase effect, AND wrapping
    # ONLY pay2(2, cin, h2, guard=g5)'s diagonal ops in push_cond(g5) keeps exact prob 1/4 = 0.25 T!
    g5 = G[5]
    place(1, cin, free[0], cond=g5)
    place(2, free[0], free[1], cond=g5)
    clear(1, cin, free[0], cond=g5)
    c.push_cond(g5); c.z(free[1], G[2]); c.pop_cond()
    place(3, free[1], free[0], cond=g5)
    c.push_cond(g5); c.z(free[0], G[3]); c.pop_cond()
    pay(4, free[0], G[4], guard=g5)
    pay2(5, free[0], g5)
    clear(3, free[1], free[0], cond=g5)
    h2 = c.hmr(free[1])
    pay2(2, cin, h2, guard=g5)
    for k in (2, 3, 4): c.bit_store0(G[k], g5)

    for j in (4, 3, 2):
        g = G[j]; L_sub = j - 2; rc = {0: cin}
        for i in range(1, L_sub + 1):
            rc[i] = free[(i - 1) % 2]
            place(i, rc[i - 1], rc[i], cond=g)
            if i in G:
                c.push_cond(g); c.z(rc[i], G[i]); c.pop_cond()
        if (j - 1) in G:
            pay(j - 1, rc[L_sub], G[j - 1], guard=g)
        pay2(j, rc[L_sub], g)
        if L_sub >= 1: clear(L_sub, rc[L_sub - 1], rc[L_sub], cond=g)
        if L_sub >= 2: clear(1, rc[0], rc[1], cond=g)
        for k in (2, 3, 4):
            if k < j: c.bit_store0(G[k], g)
    c.free_(free)


def rebuild_q35(c, inputs, target, high):
    xs = inputs[:5] + [inputs[6]]
    s = inputs[5]
    others = [w for w in c.free if w not in high]
    assert len(others) >= 2 and all(w in c.free for w in high)
    c.reclaim(others[:2] + [high[1]])
    a, b, z = others[0], others[1], high[1]
    for i in (2, 3, 4): c.cx(s, xs[i])
    gates = residue.carry_pair["gates"]
    def term(j, tgt):
        g = gates[j]
        evaluate(c, xs, g["left"], g["right"], lambda x, y: c.and_compute(x, y, tgt))
    def unterm(j, tgt):
        g = gates[j]
        evaluate(c, xs, g["left"], g["right"], lambda x, y: c.and_erase(x, y, tgt, free=False))
    for j, w in enumerate((a, b, z)):
        term(j, w); xs.append(w)
    c.reclaim([high[0]])
    prep = len(c.ops)
    term(4, high[0]); c.xor(high[0], ONE, xs[2])
    unprep = c.mirror(c.ops[prep:])
    c.x(s); c.ccx(s, high[0], target); c.x(s)
    c.ops.extend(unprep)
    base = high[0]
    term(3, base); c.xor(base, ONE, xs[4], b, z); c.cx(base, target)
    unterm(2, z); c.free_([z])
    c.reclaim([high[1]])
    V = xs[:6] + [target, base, s]
    evaluate(c, V, [3, 5, 6, 8], [2, 5, 7, 8], lambda x, y: c.and_compute(x, y, high[1]))
    c.xor(high[1], xs[4], s, xs[5], target)
    mb = c.hmr(base)
    c.neg(mb); c.z(xs[4], mb); c.z(b, mb); c.cz(xs[4], b, mb)
    g3 = gates[3]
    evaluate(c, xs, g3["left"], g3["right"], lambda x, y: c.cz(x, y, mb))
    unterm(1, b); c.free_([b])
    unterm(0, a); c.free_([a])
    for i in (2, 3, 4): c.cx(s, xs[i])
    evaluate(c, V, [4], [5, 6], lambda x, y: c.and_compute(x, y, high[0]))
    c.xor(high[0], xs[4], xs[5], target)
    c.swap(high[0], high[1])


def h1_q35_fast(c, P):
    c.tag("FIVE")
    orig_lw = folded.last_word
    folded.last_word = last_word_q35_fast
    try:
        T, L, carry = folded.low_words(c, P)
    finally:
        folded.last_word = orig_lw

    c.tag("LIFT")
    high = c.alloc(2)
    def populate():
        from program import CP
        CP.emit_acc(c, formulae.lift_neg, carry + folded.fold(c, T, 3), high, len(c.free))
        folded.fold(c, T, 3)
    init = len(c.ops)
    populate()
    target = T[:-1]
    c.cx(carry[0], carry[1]); c.flip(target)
    src = carry + high + [high[1]] * (len(target) - 4)
    debts = NW.fwd(c, src, target, None)
    c.flip(target); c.cx(carry[0], carry[1])

    def reverse_lift_q35():
        p = formulae.lift_neg
        c.cx(carry[0], carry[1])
        c.cx(carry[0], target[0])
        c1 = c.alloc()[0]
        c.cx(carry[0], target[0]); c.and_compute(carry[0], target[0], c1); c.cx(carry[0], target[0])
        c.cx(carry[1], target[1]); c.cx(c1, target[1])
        if 1 in debts: c.z(c1, debts[1])
        c2 = c.alloc()[0]
        c.cx(carry[1], target[1]); c.cx(c1, carry[1])
        c.and_compute(carry[1], target[1], c2)
        c.cx(c1, carry[1]); c.cx(carry[1], target[1]); c.cx(c1, c2)
        m_c1 = c.hmr(c1); c.free_([c1])
        c.cx(carry[0], target[0]); c.cz(carry[0], target[0], m_c1); c.cx(carry[0], target[0])
        c.cx(high[0], target[2]); c.cx(c2, target[2])
        if 2 in debts: c.z(c2, debts[2])
        c3 = c.alloc()[0]
        c.cx(high[0], target[2]); c.cx(c2, high[0])
        c.and_compute(high[0], target[2], c3)
        c.cx(c2, high[0]); c.cx(high[0], target[2]); c.cx(c2, c3)
        if 3 in debts: c.z(c3, debts[3])
        m_c2 = c.hmr(c2); c.free_([c2])
        c.cx(carry[1], target[1]); c.cz(carry[1], target[1], m_c2)
        c.x(target[1]); c.cx(carry[0], target[0]); c.ccz(carry[0], target[0], target[1], m_c2)
        c.cx(carry[0], target[0]); c.x(target[1]); c.cx(carry[1], target[1])
        c.cx(carry[0], carry[1])
        m_h0 = c.hmr(high[0]); c.free_([high[0]])
        sub_debts = {k - 3: m for k, m in debts.items() if k > 3}
        _roll6_two_clean_bclean(c, [high[1]] * 8, target[3:], c3, sub_debts)
        g3 = c.hmr(c3); c.free_([c3])
        c.reclaim([high[0]])
        w_c1, w_c2 = c.alloc(2)
        c.cx(carry[0], carry[1])
        c.cx(carry[0], target[0]); c.cand_compute(carry[0], target[0], w_c1, g3); c.cx(carry[0], target[0])
        c.cx(carry[1], target[1]); c.cx(w_c1, carry[1])
        c.cand_compute(carry[1], target[1], w_c2, g3)
        c.cx(w_c1, carry[1]); c.cx(carry[1], target[1]); c.cx(w_c1, w_c2, g3)
        c.cx(carry[0], target[0]); c.cand_erase(carry[0], target[0], w_c1, g3); c.cx(carry[0], target[0])
        c.cx(carry[0], carry[1])
        w_b = w_c1
        xs2 = carry + folded.fold(c, T, 3)
        c.xor(high[1], xs2[0], xs2[1], xs2[4])
        xs2.append(high[1])
        def term2(j, fn):
            g = p["gates"][j]
            evaluate(c, xs2, g["left"], g["right"], fn)
        term2(1, lambda x, y: c.cand_compute(x, y, w_b, g3))
        xs2.append(w_b)
        term2(2, lambda x, y: c.cand_compute(x, y, high[0], g3))
        c.cx(xs2[0], high[0], g3); c.cx(xs2[1], high[0], g3); c.cx(xs2[4], high[0], g3)
        c.z(high[0], m_h0); c.z(w_c2, g3)
        c.cx(high[0], target[2]); c.cx(w_c2, high[0]); c.cz(high[0], target[2], g3)
        c.cx(w_c2, high[0]); c.cx(high[0], target[2])
        c.cx(xs2[4], high[0], g3); c.cx(xs2[1], high[0], g3); c.cx(xs2[0], high[0], g3)
        term2(2, lambda x, y: c.cand_erase(x, y, high[0], g3))
        term2(1, lambda x, y: c.cand_erase(x, y, w_b, g3))
        c.bit_store0(m_h0, g3)
        for i in (0, 1, 4): c.z(xs2[i], m_h0)
        term2(1, lambda x, y: c.cand_compute(x, y, w_b, m_h0))
        term2(2, lambda x, y: c.cz(x, y, m_h0))
        term2(1, lambda x, y: c.cand_erase(x, y, w_b, m_h0))
        term2(0, lambda x, y: c.and_erase(x, y, high[1], free=False))
        folded.fold(c, T, 3)
        # branches.py-clean fix: HMR(w_c2) OUTSIDE push_cond(g3) (w_c2 == 0 whenever g3 == 0!),
        # and ONLY diagonal CZ/CCZ inside push_cond(g3) (basis X/CX outside)!
        m_wc2 = c.hmr(w_c2)
        c.cx(carry[0], carry[1]); c.cx(carry[1], target[1])
        c.push_cond(g3); c.cz(carry[1], target[1], m_wc2); c.pop_cond()
        c.x(target[1]); c.cx(carry[0], target[0])
        c.push_cond(g3); c.ccz(carry[0], target[0], target[1], m_wc2); c.pop_cond()
        c.cx(carry[0], target[0]); c.x(target[1]); c.cx(carry[1], target[1]); c.cx(carry[0], carry[1])
        c.free_([w_b, w_c2])

    c.install(init, reverse_lift_q35)
    start = len(c.ops)
    p_m, q_m = c.hmr(high[0]), c.hmr(high[1])
    def undo(): c.z(high[0], p_m); c.z(high[1], q_m)
    c.install(start, undo)
    c.free_(high)
    slot = carry[0]
    c.cx(T[0], slot)
    c.tag("RECOVER")
    def repair():
        z = folded.fold(c, T, 5)
        c.cx(slot, T[0])
        rebuild_q35(c, z + [L[6], T[0]], carry[1], high)
        c.cx(slot, T[0])
        folded.fold(c, T, 5)
    c.erase_later(carry[1], repair)
    return [slot] + L + T


# =====================================================================
# 6. Stages 10-13 primitives: SPEC[16..13], w22, w23, w21/q17, q18, q19
# =====================================================================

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

@functools.lru_cache(None)
def _spec_s1_data():
    d = dict(json.loads((OUT_DIR / "spec_and_stump.json").read_text())["specs"])
    r2 = OUT_DIR / "opt_round2.json"
    if r2.exists():
        sp2 = json.loads(r2.read_text()).get("specs", {})
        if sp2.get("SPEC_15"):
            d["SPEC_15"] = sp2["SPEC_15"]
    return d

@functools.lru_cache(None)
def _unscale29_data():
    return json.loads((OUT_DIR / "unscale_29.json").read_text())

def emit_s1_spec(c, ins, pivot, spec):
    """2-clean-wire S1 emitter for SPEC[16] / SPEC[15] (4.50 T)."""
    assert len(ins) == spec["n"] and len(c.free) >= 2
    a, b = c.alloc(2)
    g0, g1, g2 = spec["gates"]
    _apply_pair(c, ins, g0[0], g0[1], lambda u, v: c.and_compute(u, v, a))
    _apply_pair(c, ins + [a], g1[0], g1[1], lambda u, v: c.and_compute(u, v, b))
    c.cx(a, b)
    _apply_pair(c, ins + [b], g2[0], g2[1], lambda u, v: c.ccx(u, v, a))
    xsba = ins + [b, a]
    for ma, mb in spec["prods"]:
        _apply_pair(c, xsba, ma, mb, lambda u, v: c.ccx(u, v, pivot))
    _xor_lin(c, xsba, spec["const"], spec["lin"], pivot)
    p = c.hmr(a)
    _apply_pair(c, ins, g0[0], g0[1], lambda u, v: c.cz(u, v, p))
    _apply_pair(c, ins + [b], g2[0], g2[1], lambda u, v: c.cz(u, v, p))
    g = c.hmr(b)
    _apply_pair(c, ins, g0[0], g0[1], lambda u, v: c.cz(u, v, g))
    _apply_pair(c, ins, g0[0], g0[1], lambda u, v: c.cand_compute(u, v, a, g))
    _apply_pair(c, ins + [a], g1[0], g1[1], lambda u, v: c.cz(u, v, g))
    _apply_pair(c, ins, g0[0], g0[1], lambda u, v: c.cand_erase(u, v, a, g))
    c.free_([a, b])

def emit_spec_dirty(c, ins, pivot, g, dirty):
    """2-clean + 1-dirty emitter for SPEC[14] (6.00 T) and SPEC[13] (7.00 T)."""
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
    lin = z[-1]
    for i in range(z[6]):
        pa, pb = z[7 + 2 * i], z[8 + 2 * i]
        if not ((pa | pb) & w2_bit):
            pair(x, pa, pb, lambda a, b: c.ccx(a, b, pivot))
    pair(x, z[4], z[5], lambda a, b: c.ccx(a, b, dirty))
    xd = x + [dirty]
    diff_mask = 0; diff_const = 0
    if lin & w2_bit:
        c.cx(dirty, pivot)
        diff_const ^= 1
    for i in range(z[6]):
        pa, pb = z[7 + 2 * i], z[8 + 2 * i]
        if (pa | pb) & w2_bit:
            pair(xd, pa, pb, lambda a, b: c.ccx(a, b, pivot))
            in_a, in_b = bool(pa & w2_bit), bool(pb & w2_bit)
            ra, rb = pa & ~w2_bit, pb & ~w2_bit
            if in_a and in_b: diff_mask ^= (ra ^ rb); diff_const ^= 1
            elif in_a: diff_mask ^= rb
            else: diff_mask ^= ra
    pair(x, z[4], z[5], lambda a, b: c.ccx(a, b, dirty))
    if diff_const: c.cx(dirty, pivot)
    if diff_mask:
        terms_d = [j for j in range(len(x)) if (diff_mask >> j) & 1]
        evaluate(c, xd, [len(x)], terms_d, lambda a, b: c.ccx(a, b, pivot))
    if lin >> (n + 3): c.x(pivot)
    for j, r_w in enumerate(x):
        if (lin >> j) & 1: c.cx(r_w, pivot)
    x.pop(); pair(x, z[2], z[3], lambda a, b: c.and_erase(a, b, w1))
    x.pop(); pair(x, z[0], z[1], lambda a, b: c.and_erase(a, b, w0))

def emit_spec_2wire(c, t, ins, pivot, dirty):
    if t in (16, 15):
        emit_s1_spec(c, ins, pivot, _spec_s1_data()[f"SPEC_{t}"])
    else:
        emit_spec_dirty(c, ins, pivot, reduced.SPEC[t], dirty)

def emit_w22_2wire(c, xs, target):
    """Exact 6.50-T 2-clean-wire shear circuit for formulae.w22 -> target ^= w22."""
    assert len(xs) == 7 and len(c.free) >= 2
    a, b = c.alloc(2)
    def term(arr, A, B, tgt=None, phase=None):
        if phase is None: evaluate(c, arr, A, B, lambda u, v: c.ccx(u, v, tgt))
        else: evaluate(c, arr, A, B, lambda u, v: c.cz(u, v, phase))
    m0 = ([0, 1, 2, 4, 5, 6], [3, 5, 6])
    m1 = ([0, 1], [2, 4, 7])
    m2 = ([0, 3, 7], [5, 6, 7])
    m3 = ([1, 3], [2, 4])
    m4 = ([1, 3, 4, 5, 7], [2, 7])
    m5 = ([0, 4, 5, 8], [2, 5, 6, 7])
    evaluate(c, xs, *m0, lambda u, v: c.and_compute(u, v, a))
    evaluate(c, xs + [a], *m1, lambda u, v: c.and_compute(u, v, b))
    c.cx(b, target); c.cx(a, b)
    term(xs + [b], *m2, tgt=a)
    term(xs, *m3, tgt=target)
    term(xs + [b], *m4, tgt=target)
    term(xs + [b, a], *m5, tgt=target)
    for j in (0, 1, 4, 5): c.cx(xs[j], target)
    p = c.hmr(a)
    term(xs, *m0, phase=p); term(xs + [b], *m2, phase=p)
    g = c.hmr(b)
    term(xs, *m0, phase=g)
    evaluate(c, xs, *m0, lambda u, v: c.cand_compute(u, v, a, g))
    term(xs + [a], *m1, phase=g)
    evaluate(c, xs, *m0, lambda u, v: c.cand_erase(u, v, a, g))
    c.free_([a, b])

def emit_w22_1clean_1dirty(c, xs, target, dirty):
    """Exact 9.50-T 1-clean + 1-dirty circuit for formulae.w22 onto clean `target`."""
    assert len(xs) == 7 and len(c.free) >= 1 and dirty not in xs and dirty != target
    z1 = c.alloc(1)[0]
    m0 = ([0, 1, 2, 4, 5, 6], [3, 5, 6])
    m1 = ([0, 1], [2, 4, 7])
    m2 = ([0, 3, 7], [5, 6, 7])
    m3 = ([1, 3], [2, 4])
    m4 = ([1, 3, 4, 5, 7], [2, 7])
    evaluate(c, xs, *m0, lambda u, v: c.and_compute(u, v, z1))
    c.cx(z1, dirty)
    evaluate(c, xs + [z1], *m1, lambda u, v: c.and_compute(u, v, target))
    c.cx(target, z1)
    evaluate(c, xs + [z1], *m2, lambda u, v: c.ccx(u, v, dirty))
    evaluate(c, xs, *m3, lambda u, v: c.ccx(u, v, target))
    evaluate(c, xs + [z1], *m4, lambda u, v: c.ccx(u, v, target))
    evaluate(c, xs + [z1, dirty], [0, 4, 5, 8], [2, 5, 6, 7], lambda u, v: c.ccx(u, v, target))
    evaluate(c, xs + [z1], *m2, lambda u, v: c.ccx(u, v, dirty))
    evaluate(c, xs, *m0, lambda u, v: c.ccx(u, v, dirty))
    evaluate(c, xs + [z1, dirty], [8], [2, 5, 6, 7], lambda u, v: c.ccx(u, v, target))
    for j in (0, 1, 4, 5): c.cx(xs[j], target)
    g = c.hmr(z1)
    evaluate(c, xs, *m0, lambda u, v: c.cz(u, v, g))
    evaluate(c, xs, *m0, lambda u, v: c.cand_compute(u, v, z1, g))
    evaluate(c, xs + [z1], *m1, lambda u, v: c.cz(u, v, g))
    evaluate(c, xs, *m0, lambda u, v: c.cand_erase(u, v, z1, g))
    c.free_([z1])

def emit_w23_0clean_2dirty(c, xs, target, d0, d1):
    """Exact 14.00-T 0-clean + 2-dirty circuit for formulae.w23 -> target ^= w23."""
    assert len(xs) == 6 and len({target, d0, d1}) == 3
    evaluate(c, xs, [1], [0, 2, 3], lambda u, v: c.ccx(u, v, target))
    evaluate(c, xs, [4, 5], [3, 5], lambda u, v: c.ccx(u, v, target))
    evaluate(c, xs, [0, 1, 4, 5], [2, 3, 4, 5], lambda u, v: c.ccx(u, v, d0))
    evaluate(c, xs + [d0], [6], [4, 5], lambda u, v: c.ccx(u, v, target))
    evaluate(c, xs + [d0], [1, 2, 6], [4, 5, 6], lambda u, v: c.ccx(u, v, d1))
    c.x(xs[1]); c.ccx(xs[1], d1, target); c.x(xs[1])
    evaluate(c, xs + [d0], [1, 2, 6], [4, 5, 6], lambda u, v: c.ccx(u, v, d1))
    c.x(xs[1]); c.ccx(xs[1], d1, target); c.x(xs[1])
    evaluate(c, xs, [0, 1, 4, 5], [2, 3, 4, 5], lambda u, v: c.ccx(u, v, d0))
    evaluate(c, xs + [d0], [6], [4, 5], lambda u, v: c.ccx(u, v, target))
    def toggle_c():
        c.x(xs[1]); c.x(xs[2])
        evaluate(c, xs, [1], [2, 4, 5], lambda u, v: c.ccx(u, v, d1))
        c.x(xs[2]); c.x(xs[1])
    toggle_c(); c.ccx(d0, d1, target); toggle_c(); c.ccx(d0, d1, target)
    c.cx(xs[3], target); c.cx(xs[5], target)

def restore18_1clean_1dirty(c, inputs, target, dirty):
    """Exact 9.50-T 1-clean + 1-dirty circuit for shear.restore18 onto clean `target`."""
    assert len(inputs) == 7 and len(c.free) >= 1 and dirty not in inputs and dirty != target
    x = list(inputs); b = c.alloc(1)[0]
    m0 = ([0, 1, 3, 5], [4])
    m1 = ([0, 1, 2, 4, 6, 7], [5, 6])
    m2p = ([0, 1, 3, 4, 5, 7], [2, 3, 4])
    prods01 = [([0, 4, 5, 7], [1, 4, 5, 7]), ([3, 4, 6], [5, 6])]
    lin = [0, 1, 2, 4, 6]
    evaluate(c, x, *m0, lambda u, v: c.and_compute(u, v, b))
    c.cx(b, dirty)
    evaluate(c, x + [b], *m1, lambda u, v: c.and_compute(u, v, target))
    c.cx(target, b); c.cx(b, target)
    # target now holds exact m0(x) -> erase with 0-T and_erase!
    evaluate(c, x, *m0, lambda u, v: c.and_erase(u, v, target, free=False))
    evaluate(c, x + [b], *m2p, lambda u, v: c.ccx(u, v, dirty))
    for A, B in prods01:
        evaluate(c, x + [b], A, B, lambda u, v: c.ccx(u, v, target))
    c.ccx(x[6], dirty, target)
    for j in lin: c.cx(x[j], target)
    evaluate(c, x + [b], *m2p, lambda u, v: c.ccx(u, v, dirty))
    evaluate(c, x, *m0, lambda u, v: c.ccx(u, v, dirty))
    c.ccx(x[6], dirty, target)
    g = c.hmr(b)
    evaluate(c, x, *m0, lambda u, v: c.cz(u, v, g))
    evaluate(c, x, *m0, lambda u, v: c.cand_compute(u, v, b, g))
    evaluate(c, x + [b], *m1, lambda u, v: c.cz(u, v, g))
    evaluate(c, x, *m0, lambda u, v: c.cand_erase(u, v, b, g))
    c.free_([b])

def emit_q19_0clean_2dirty(c, xs, target, d0, d1):
    """Exact 10.00-T 0-clean + 2-dirty circuit for formulae.q19 -> target ^= q19.
    Cancels d1_0 & g0 before toggling d1 so g0 toggle is reused (-2.00 T vs 12.00 T!)."""
    assert len(xs) == 6 and len({target, d0, d1}) == 3
    # 1. g3 directly into target (1 T)
    evaluate(c, xs, [0, 2, 5], [1, 2, 5], lambda u, v: c.ccx(u, v, target))
    # 2-4. Pre-add d1_0 & g0 while leaving d0 = d0_0 ^ g0! (3 T)
    c.ccx(d0, d1, target)
    c.ccx(xs[2], xs[4], d0)
    c.ccx(d0, d1, target)
    # 5-6. d1 ^= g1 (1 T), target ^= (A8 ^ d0) & (B8 ^ d1) (1 T)
    evaluate(c, xs, [0, 1, 5], [2, 3, 5], lambda u, v: c.ccx(u, v, d1))
    evaluate(c, xs + [d0, d1], [0, 1, 3, 5, 6], [4, 5, 7], lambda u, v: c.ccx(u, v, target))
    # 7-8. Restore d0 = d0_0 (1 T), cancel d0_0 & (B8 ^ d1_0 ^ g1) (1 T)
    c.ccx(xs[2], xs[4], d0)
    evaluate(c, xs + [d0, d1], [6], [4, 5, 7], lambda u, v: c.ccx(u, v, target))
    # 9-10. Restore d1 = d1_0 (1 T), cancel d1_0 & A8 (1 T); d1_0 & g0 already cancelled!
    evaluate(c, xs, [0, 1, 5], [2, 3, 5], lambda u, v: c.ccx(u, v, d1))
    evaluate(c, xs + [d0, d1], [0, 1, 3, 5], [7], lambda u, v: c.ccx(u, v, target))
    for j in (0, 1, 5): c.cx(xs[j], target)

def _emit_quad_2wire(c, xs, h_gate, const, lin, prod, sel_a, inv_a, sel_b, inv_b, target, w0, w1):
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
    ma_h, mb_h = h_gate; ma_p, mb_p = prod
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.and_compute(a, b, w0))
    xsh = xs + [w0]
    _apply_pair(c, xsh, ma_p, mb_p, lambda a, b: c.and_compute(a, b, w1))
    _xor_lin(c, xsh, const, lin, w1)
    mh = c.hmr(w0)
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.cz(a, b, mh))
    if inv_v4: c.x(v4)
    c.and_compute(v4, w1, w0)
    if inv_v4: c.x(v4)
    m1 = c.hmr(w1)
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.cand_compute(a, b, w1, m1))
    xsh1 = xs + [w1]
    _z_lin(c, xsh1, const, lin, m1)
    _apply_pair(c, xsh1, ma_p, mb_p, lambda a, b: c.cz(a, b, m1))
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.cand_erase(a, b, w1, m1))
    c.x(v6); c.x(v5); c.and_compute(v6, v5, w1); c.x(v5); c.x(v6)
    c.ccx(w1, w0, target)
    c.x(v6); c.x(v5); c.and_erase(v6, v5, w1, free=False); c.x(v5); c.x(v6)
    m0 = c.hmr(w0)
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.cand_compute(a, b, w1, m0))
    if inv_v4: c.x(v4)
    if const: c.z(v4, m0)
    for j, w in enumerate(xsh1):
        if (lin >> j) & 1: c.cz(v4, w, m0)
    _apply_pair(c, xsh1, ma_p, mb_p, lambda a, b: c.ccz(v4, a, b, m0))
    if inv_v4: c.x(v4)
    _apply_pair(c, xs, ma_h, mb_h, lambda a, b: c.cand_erase(a, b, w1, m0))

def _accum_octant_into_w1(c, xs5, h_gate, const, lin, prod, v4, inv_v4, w1, w0, tmp):
    """Using 2 clean helper wires (w0, tmp — e.g. initially-|0> target!), accumulate
    w1 ^= (v4^inv_v4) & leaf(xs5) in 3.50 T (leaving w0=tmp=|0>!)."""
    ma_h, mb_h = h_gate; ma_p, mb_p = prod
    _apply_pair(c, xs5, ma_h, mb_h, lambda a, b: c.and_compute(a, b, w0))
    xsh = xs5 + [w0]
    _apply_pair(c, xsh, ma_p, mb_p, lambda a, b: c.and_compute(a, b, tmp))
    _xor_lin(c, xsh, const, lin, tmp)
    _apply_pair(c, xs5, ma_h, mb_h, lambda a, b: c.and_erase(a, b, w0, free=False))
    if inv_v4: c.x(v4)
    c.ccx(v4, tmp, w1)
    if inv_v4: c.x(v4)
    m_t = c.hmr(tmp)
    _apply_pair(c, xs5, ma_h, mb_h, lambda a, b: c.cand_compute(a, b, w0, m_t))
    _z_lin(c, xsh, const, lin, m_t)
    _apply_pair(c, xsh, ma_p, mb_p, lambda a, b: c.cz(a, b, m_t))
    _apply_pair(c, xs5, ma_h, mb_h, lambda a, b: c.cand_erase(a, b, w0, m_t))

def _repay_octant_phase(c, xs5, h_gate, const, lin, prod, v4, inv_v4, m1, w0):
    """Repay (-1)^(m1 * (v4^inv_v4) * leaf(xs5)) using 1 clean wire w0: 1.00 T (CANDC + CCZ)."""
    ma_h, mb_h = h_gate; ma_p, mb_p = prod
    _apply_pair(c, xs5, ma_h, mb_h, lambda a, b: c.cand_compute(a, b, w0, m1))
    xsh = xs5 + [w0]
    if inv_v4: c.x(v4)
    if const: c.z(v4, m1)
    for j, w in enumerate(xsh):
        if (lin >> j) & 1: c.cz(v4, w, m1)
    _apply_pair(c, xsh, ma_p, mb_p, lambda a, b: c.ccz(v4, a, b, m1))
    if inv_v4: c.x(v4)
    _apply_pair(c, xs5, ma_h, mb_h, lambda a, b: c.cand_erase(a, b, w0, m1))

def emit_w21_2wire(c, xs7, x_last, target, complement_last=False, complement_out=False):
    """Exact 22.00-T 2-clean-wire emitter for BOTH w21(v[0..6], w20) AND q17(w[18..24], q16).
    Uses initially-|0> `target` as clean 3rd helper to build Q00 = (~v4)&O000 ^ v4&O001 on w1
    in 7.0 T, then target = (~v6 & ~v5) & w1 (2.0 T) + HMR(w1) (2.0 T) = 11.0 T vs 13.0 T (-2.0 T each!)."""
    assert len(xs7) == 7 and len(c.free) >= 2
    w0, w1 = c.alloc(2)
    if complement_last: c.x(x_last)
    xs6 = list(xs7[:5]) + [x_last]
    xs5 = list(xs7[:4]) + [x_last]
    v4, v5, v6 = xs7[4], xs7[5], xs7[6]
    # 1. Combined Q00 (O000 + O001) while `target` is still |0>: 11.00 T (vs 13.00 T!)
    _accum_octant_into_w1(c, xs5, (8, 16), 0, 0x33, (66, 96), v4, True, w1, w0, target)
    _accum_octant_into_w1(c, xs5, (6, 18), 0, 0x35, (118, 40), v4, False, w1, w0, target)
    c.x(v6); c.x(v5); c.and_compute(v6, v5, w0); c.x(v5); c.x(v6)
    c.ccx(w0, w1, target)
    c.x(v6); c.x(v5); c.and_erase(v6, v5, w0, free=False); c.x(v5); c.x(v6)
    m_q00 = c.hmr(w1)
    _repay_octant_phase(c, xs5, (8, 16), 0, 0x33, (66, 96), v4, True, m_q00, w0)
    _repay_octant_phase(c, xs5, (6, 18), 0, 0x35, (118, 40), v4, False, m_q00, w0)
    # 2. Leaf 1: (v6 ^ v5) & Q10 (2.00 T)
    _apply_pair(c, xs6, 68, 80, lambda a, b: c.and_compute(a, b, w0))
    _xor_lin(c, xs6, 0, 0x3c, w0)
    c.cx(v5, v6); c.ccx(v6, w0, target); c.cx(v5, v6)
    _xor_lin(c, xs6, 0, 0x3c, w0)
    _apply_pair(c, xs6, 68, 80, lambda a, b: c.and_erase(a, b, w0, free=False))
    # 3. Leaf 2: (~v6 & v5) & (Q01 ^ Q10) (4.50 T)
    _emit_quad_2wire(c, xs6, (16, 32), 1, 0x33, (162, 244), v6, True, v5, False, target, w0, w1)
    # 4. Leaf 3: (v6 & v5) & Q11 (4.50 T)
    _emit_quad_2wire(c, xs6, (12, 36), 0, 0x0c, (160, 64), v6, False, v5, False, target, w0, w1)
    if complement_last: c.x(x_last)
    if complement_out: c.x(target)
    c.free_([w0, w1])


# =====================================================================
# 7. Stage 10-12: 23-wire BM_HEAD + BM (w21 release!) + BM_TAIL (C=3 rev!)
# =====================================================================

def prefix_q35(c, v, F, reg, src):
    """23-wire BM_HEAD (NO reg[23] wire!), peak = 35, 2 free wires in both fwd and rev."""
    from head import init
    from idle import TAPS, tap
    debts = {}
    start = len(c.ops)
    # --- Forward (exact mirror of 23-wire reduced.py reverse!) ---
    init(c, v, reg[:23])
    tap(c, "init", reg, v, F)
    for t in (16, 15, 14, 13):
        correct = sum(22 in TAPS.get("post" + str(j), ()) for j in range(14, t + 1)) & 1
        q = reg[13]
        def side_f():
            for w in reg[14:22]: c.cx(q, w)
            if correct: c.cx(q, reg[0])
        side_f()
        if t == 16: c.x(q)
        n_s = reduced.SPEC[t][1]
        emit_spec_2wire(c, t, v[8 - n_s:] + [reg[22]], q, dirty=reg[1])
        side_f()
        if t != 13: tap(c, "orient" + str(t), reg, v, F)
        tgt = reg[t:23]
        debts[t] = NW.fwd(c, src, tgt, None)
        if t != 13:
            for i in TAPS.get("post" + str(t), ()):
                if i != 23: c.cx(reg[i], reg[0])
    transfer = 23 in TAPS.get("post14", ())
    pivot = reg[13]
    def fside_f():
        for w in reg[14:22]: c.cx(pivot, w)
        if transfer: c.cx(pivot, reg[0])
    fside_f()
    c.x(reg[22])
    emit_w22_2wire(c, v[::-1][:6] + [reg[22]], pivot)
    c.x(reg[22])
    fside_f()
    if transfer: c.x(reg[0])
    tap(c, "post13", reg, v, F)
    top = c.bit()

    def reverse():
        assert len(c.free) == 2
        tap(c, "post13", reg, v, F)
        if transfer: c.x(reg[0])
        def fside_r():
            for w in reg[14:22]: c.cx(pivot, w)
            c.z(pivot, top)
            if transfer: c.cx(pivot, reg[0])
        fside_r()
        c.x(reg[22])
        emit_w22_2wire(c, v[::-1][:6] + [reg[22]], pivot)
        c.x(reg[22])
        fside_r()
        for t in (13, 14, 15, 16):
            if t != 13:
                for i in TAPS.get("post" + str(t), ()):
                    if i != 23: c.cx(reg[i], reg[0])
            tgt = reg[t:23]
            src_pad = (list(src) + [None] * len(tgt))[:len(tgt)]
            debt = debts[t]
            c.flip(tgt)
            if len(tgt) >= 8:
                core.partial_bank(c, src_pad, tgt, None, debt, 2)
            else:
                NW.game_add(c, src_pad, tgt, None, debt, 2)
            c.flip(tgt)
            if t != 13: tap(c, "orient" + str(t), reg, v, F)
            charges = [m for j, m in c.owed.items() if t >= j]
            correct = sum(22 in TAPS.get("post" + str(j), ()) for j in range(14, t + 1)) & 1
            q = reg[13]
            def side_r():
                for w in reg[14:22]: c.cx(q, w)
                for m in charges: c.z(q, m)
                if correct: c.cx(q, reg[0])
            side_r()
            n_s = reduced.SPEC[t][1]
            emit_spec_2wire(c, t, v[8 - n_s:] + [reg[22]], q, dirty=reg[1])
            if t == 16: c.x(q)
            side_r()
        assert 23 not in TAPS.get("init", ())
        tap(c, "init", reg, v, F)
        i_s = len(c.ops)
        init(c, v, reg[:23])
        undo_i = c.rev(c.ops[i_s:])
        del c.ops[i_s:]
        c.ops.extend(undo_i)

    c.install(start, reverse)
    return top


def mainstage_q35(c, U, v, F, coeff):
    """23-wire BM_HEAD + BM (retiring w21=reg[22] in END -> C=3 rev on BM_TAIL & BM t=0..11!) + BM_TAIL."""
    from idle import tap
    c.tag("BM_HEAD")
    reg = U + c.alloc(3)  # 23 wires: 33 live, 2 free!
    c.owed = {15: c.bit(), 14: c.bit()}
    c.m_w21 = c.bit()
    src = [ONE] + v + [ONE]
    for name in ("const", "seed", "v", "k"):
        tap(c, name, reg, v, F)
    top_measure = prefix_q35(c, v, F, reg, src)
    c.top_measure = top_measure

    c.tag("BM")
    # t = 12: reverse runs at C = 2 (right after w21 is restored!)
    s12 = reg[22]; win12 = reg[12:22]
    for w in win12: c.xor(w, ONE, s12)
    pos12 = len(c.ops)
    d12 = NW.fwd(c, src, win12, None)
    def undo_bm12(win12=win12, d12=d12):
        src_pad = (list(src) + [None] * len(win12))[:len(win12)]
        c.flip(win12)
        core.partial_bank(c, src_pad, win12, None, d12, 2)
        c.flip(win12)
    c.install(pos12, undo_bm12)
    for w in win12: c.xor(w, ONE, s12)
    tap(c, "post12", reg, v, F)

    # Restore w21 = reg[22] in reverse RIGHT BEFORE t=12 reverse (transitioning C=3 -> C=2)!
    pos_w21 = len(c.ops)
    def restore_w21_rev():
        # Entering with len(c.free) == 3 (including reg[22]!)
        c.reclaim([reg[22]])
        assert len(c.free) == 2
        emit_w21_2wire(c, v, reg[21], reg[22], complement_last=True, complement_out=True)
        c.z(reg[22], c.m_w21)
    # Reverse enters with reg[22] in free -> pass spares = c.free + [reg[22]]!
    # Wait: c.install checks `assert self.live == self.cap - len(self.free)` (always holds after reclaim),
    # and restores self.free, self.live to forward state!
    c.install(pos_w21, restore_w21_rev, spares=c.free + [reg[22]])

    # t = 11..0: reverse runs with reg[22] in c.extra -> C = 3 (identical to Q36!)
    c.extra = [reg[22]]
    for t in range(11, -1, -1):
        core.row(c, reg[t + 10], src, reg[t : t + 10])
        if t > 0: tap(c, "post" + str(t), reg, v, F)

    c.tag("BM_TAIL")
    for j in range(1, 8):
        s = reg[10 - j]
        if j == 2: ref = s
        low = int(j == 7)
        win = reg[low : 10 - j]
        sub = src[j + low :]
        for w in win: c.xor(w, ONE, s)
        if j == 3:
            a, b = src[j - 2], src[j - 1]
            c.xor(s, a, ref)
            core.plus(c, [a] + sub, [b] + win, s)
            c.xor(s, a, ref); c.xor(b, s, ref)
        else:
            if j == 2: c.x(s)
            core.plus(c, sub, win, s if j <= 2 else src[j + low - 1])
            if j == 2: c.x(s)
        for w in win: c.xor(w, ONE, s)

    start_ph = len(c.ops)
    s_offset = c.alloc()[0]
    c.x(s_offset); c.zp(s_offset, 1 << 62); c.x(s_offset)
    c.free_([s_offset])
    assert not coeff["mask"][0]
    a_w = reg[2]; taps = [F[i] for i in (0, 1)]
    c.xor(a_w, ONE, *taps); c.zp(a_w, coeff["angles"][0]); c.xor(a_w, ONE, *taps)
    c.install(start_ph, lambda: None)
    c.extra = []
    return reg


# =====================================================================
# 8. Stage 13: Q35 END (29-bit unscale + route + restore + HMR(w21)!)
# =====================================================================

def _xor_mask_ccx(c, xs, mask_a, mask_b, tgt):
    """XOR (L_a & L_b) onto tgt using 1 CCX (or 0 if degenerate)."""
    ca, cb = mask_a & 1, mask_b & 1
    va = {k for k in range(len(xs)) if (mask_a >> (k + 1)) & 1}
    vb = {k for k in range(len(xs)) if (mask_b >> (k + 1)) & 1}
    if not va:
        if ca: scale._xor_mask(c, xs, mask_b, tgt)
        return
    if not vb:
        if cb: scale._xor_mask(c, xs, mask_a, tgt)
        return
    if va == vb:
        if ca == cb: scale._xor_mask(c, xs, mask_a, tgt)
        return
    if not (va - vb):
        va, vb, ca, cb = vb, va, cb, ca
    ia = min(va - vb); ib = min(vb)
    A, B = xs[ia], xs[ib]
    seq = [(xs[k], A) for k in sorted(va - {ia})] + [(xs[k], B) for k in sorted(vb - {ib})]
    for x, y in seq: c.cx(x, y)
    if ca: c.x(A)
    if cb: c.x(B)
    c.ccx(A, B, tgt)
    if cb: c.x(B)
    if ca: c.x(A)
    for x, y in reversed(seq): c.cx(x, y)


def unscale_29(c, F, word, v, rest):
    """29-bit END/unscale (NO q17!) using Rank-1 Q1_29 + Rank-3 Q2_29 (4.0 T) + Rank-1 p9_29 (2.0 T)."""
    assert len(c.free) == 3
    signals = word + v[:2] + rest  # 25 + 2 + 2 = 29 wires!
    u29 = _unscale29_data()
    q2_info = u29["rank3_29"]
    Q1_masks = tuple(q2_info["Q1"])
    q1_anf = scale._fi_from_masks(len(signals), Q1_masks)
    p9_anf = [[], [tuple(t) for t in u29["p9_29"]]]
    g = None

    def recover():
        nonlocal g
        e = scale.and3(c, F)
        t0 = scale.project(c, signals, q1_anf)
        e1 = c.and_compute(e, t0)
        scale.drop(c, signals, q1_anf, t0)
        c.sat_phase = c.hmr(e); c.free_([e])
        # Rank-3 Q2_29 on 1 clean wire t0 (4.0 T, 0 CCZs!)
        t0 = c.alloc()[0]
        L0 = q2_info["L0"]; pairs = q2_info["pairs"]
        scale._and_affine_pair(c, signals, pairs[0][0], pairs[0][1], t0)
        for ma, mb in pairs[1:]:
            _xor_mask_ccx(c, signals, ma, mb, t0)
        scale._xor_mask(c, signals, L0, t0)
        g = c.and_compute(e1, t0)
        m_t0 = c.hmr(t0); c.free_([t0])
        scale._z_mask(c, signals, L0, m_t0)
        for ma, mb in pairs:
            scale._cz_affine_pair(c, signals, ma, mb, m_t0)
        m = c.hmr(e1); c.free_([e1])
        c.cx(g, F[2])
        c.z(g, m)
        c.seven_debt = (signals, q1_anf, m)
        c.cx(g, F[1])
        h = scale.project(c, signals, p9_anf)
        c.ccx(g, h, F[0])
        scale.drop(c, signals, p9_anf, h)

    def repeat(k9=None):
        c.cx(g, F[1])
        t = F[0]
        h = c.and_compute(g, t) if k9 is None else k9
        c.xor(h, t, g)
        c.ops.append(("HMR", t, c.low_debt))
        c.cx(h, t); c.cx(t, h); c.free_([h])
        c.cx(g, F[2])
        c.ops.append(("HMR", g, c.scale_debt))
        c.free_([g])

    recover()
    return F + [g], repeat


def endpoint_q35(c, F, v, reg, coeff):
    c.tag("END")
    ledger = {}
    i_pos = len(c.ops)
    def record(label):
        nonlocal i_pos
        ledger[label] = c.toffolis_exp(c.ops[i_pos:])
        i_pos = len(c.ops)

    # --- 1. recode_q35 ---
    assert len(c.free) == 2
    c.flip(reg[2:23])
    M = v[::-1]  # [q21, q20, q19, q18, q17, q16, q15]
    w22_w = c.alloc()[0]  # 1 free
    emit_w22_1clean_1dirty(c, M[:6] + [reg[22]], w22_w, reg[0])
    w23_w = c.alloc()[0]  # 0 free
    emit_w23_0clean_2dirty(c, M[:5] + [w22_w], w23_w, reg[0], reg[1])
    m17 = c.hmr(v[2]); c.free_([v[2]])  # 1 free
    m18 = c.hmr(v[3]); c.free_([v[3]])  # 2 free
    w24_w = c.alloc()[0]  # 1 free
    via(c, M[:3] + [w22_w, w23_w], w24_w, formulae.w24b, reg[:2])
    c.ccx(M[1], w24_w, M[0]); c.x(M[0])  # w25 on v[6]
    word = reg[2:23] + [w22_w, w23_w, w24_w, M[0]]
    m19 = c.hmr(v[4]); c.free_([v[4]])
    m20 = c.hmr(v[5]); c.free_([v[5]])
    assert len(c.free) == 3
    record("digits")

    # --- 2. unscale_29 ---
    flags, close = unscale_29(c, F, word, v, reg[:2])
    assert len(c.free) == 2
    record("class")

    # --- 3. router.route (100% identical to council58/skip!) ---
    from router import route
    assert coeff["mode"] == 4
    k9 = route(c, flags, word, coeff)
    record("rotations")

    # --- 4. close(k9) ---
    close(k9)
    assert len(c.free) == 3
    record("unclass")

    # --- 5. restore_q35 + retire w21 = reg[22] -> 3 free wires! ---
    bits = {f"w{j + 1}": x for j, x in enumerate(word)}
    bits.update({f"q{15 + j}": x for j, x in enumerate(v)})
    # 5a. Restore q17 onto v[2] (24.0 T, 2 clean wires!)
    c.reclaim([v[2]])  # 2 free
    emit_w21_2wire(c, word[18:25], v[1], v[2], complement_last=False, complement_out=False)
    c.z(v[2], m17)
    # 5b. Restore q18 onto a clean wire q18_w (10.5 T, 1 clean + 1 dirty!)
    q18_w = c.alloc()[0]  # 1 free
    xs18 = [bits[nm] for nm in program("q18")["inputs"]]
    restore18_1clean_1dirty(c, xs18, q18_w, reg[0])
    c.z(q18_w, m18)
    bits["q18"] = q18_w
    # 5c. Restore q19 onto clean wire q19_w (10.0 T, 0 clean + 2 dirty!), then HMR(w22_w, top_measure) -> 1 free!
    q19_w = c.alloc()[0]  # 0 free
    xs19 = [bits[nm] for nm in program("q19")["inputs"]]
    emit_q19_0clean_2dirty(c, xs19, q19_w, reg[0], reg[1])
    c.z(q19_w, m19)
    bits["q19"] = q19_w
    c.ops.append(("HMR", w22_w, c.top_measure)); c.free_([w22_w])  # 1 free!
    # 5c'. Retire w21 = reg[22] EARLY (before q20 restore, since q20 does NOT read w21!) -> 2 free wires!
    # Flip reg[22] to ~w21 first so m_w21 matches restore_w21_rev's complemented reg[22]!
    c.x(reg[22])
    c.ops.append(("HMR", reg[22], c.m_w21)); c.free_([reg[22]])  # 2 free!
    # 5d. Restore q20 onto clean wire q20_w (via with 1 free wire = 3.0 T instead of 4.0 T!), then q21, then HMR(w24, w23)!
    q20_w = c.alloc()[0]  # 1 free!
    xs20 = [bits[nm] for nm in program("q20")["inputs"]]
    via(c, xs20, q20_w, program("q20"), reg[:2])
    c.z(q20_w, m20)
    c.x(M[0]); c.ccx(q20_w, w24_w, M[0])
    c.ops.append(("HMR", w24_w, c.owed[15])); c.free_([w24_w])
    c.ops.append(("HMR", w23_w, c.owed[14])); c.free_([w23_w])
    # Route (q18_w, q19_w, q20_w) back onto physical wires (v[3], v[4], v[5]) using 0-T SWAPs!
    cur_pos = [q18_w, q19_w, q20_w]
    want_pos = [v[3], v[4], v[5]]
    for idx_w in range(3):
        a_w, b_w = cur_pos[idx_w], want_pos[idx_w]
        if a_w == b_w:
            continue
        c.swap(a_w, b_w)
        if b_w in c.free:
            c.free[c.free.index(b_w)] = a_w
            cur_pos[idx_w] = b_w
        else:
            j_w = cur_pos.index(b_w)
            cur_pos[idx_w], cur_pos[j_w] = b_w, a_w
    assert cur_pos == want_pos and len(c.free) == 3 and not (set(c.free) & set(want_pos))
    assert reg[22] in c.free
    c.flip(reg[2:22])  # reg[22] already retired in complemented basis!
    record("undigits")
    return ledger
