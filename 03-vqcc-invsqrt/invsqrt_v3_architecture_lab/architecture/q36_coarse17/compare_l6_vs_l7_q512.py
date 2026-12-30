# SPDX-License-Identifier: Apache-2.0
"""DECISIVE HEAD-TO-HEAD: L = 7 (w=9, C in [0,12], 2-bit high C[2..3], skip-style RECOVER!)
vs L = 6 (w=8, C in [0,24], 3-bit high C[2..4]) under ZERO-f0 `3 * Q_512` + `F5_dm1 + D2_m17/m18`!

Checks:
  1. Exact L = 7 `3 * Q_512` curve error, 0-overflow, and 3.13M LP (R33) on F5_dm1 + D2_m17 / D2_m18!
  2. Exact L = 7 LIFT.populate(C[2], C[3]) care table & minimal AND count (on (A4, c1, c0) = 6 inputs!)!
  3. Exact L = 7 RECOVER(c1) support on T_new ONLY (on (A5, L[6], c0) = 7 inputs — skip/residue.py style!)!
  4. Exact Tape(36) + K.Sim cost of L = 7 `FIVE` kernel (`post_w8` + `DIV3_8_1` + `4 SQ w=9` + `MUL3_w9`)
     AND `L = 7` `LIFT` (11-bit add)!
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
PAIRCOST = ARCH / "paircost"
Q36LIN = ARCH / "q36_lin_sub58"
O35LIN = ARCH / "o35_lin_sub58"
for _p in (SKIP / "vendor", SKIP, O35LIN, PAIRCOST, Q36LIN, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K
from mod3_sandwich_opt import _comp_c, _erase_c, _pay_c
from bench_direct8_and_div1 import add_w_mtop
import mul3_opt
import phase1_screen as ps
import phase1_deep as pd
import pairroute


def maj(a, b, c):
    return ((a + b + c) >= 2).astype(np.int64)


def make_l7_q512_curves():
    """Exact ZERO-f0 `3 * Q_512` curves for L = 7 (B = 12, T in [-2048, +2047])!
    Note: T is 12 bits, p_mid = (T + 0.5) / 2048 * 2^-7 = (T + 0.5) / 2^18!
    Exact correction in P-units: H(T) = 2^19 * (3/4 * p^2 + 5/8 * p^3) = 1536 * t^2 + 10 * t^3, where t = (T+0.5)/2048 in [-1, 1]!
    Wait: check constant!
      p_max = 1/16 -> 2^19 * (3/4) * (1/16)^2 = 2^19 * 3 / 1024 = 512 * 3 = 1536!!
      2^19 * (5/8) * (1/16)^3 = 2^19 * 5 / (8 * 4096) = 16 * 5 = 80? Wait: 2^19 / 2^15 = 16, 16 * 5 = 80?
      WAIT: check! In P-units: P = 2^19 * p_unit? No: P in [-262144, +262143], so p = P / 2^23 (since d ~ 2^8, P = 2^19 * (4*p) -> p = P / 2^21? Let's check exact formula from L=6!).
      In L=6: `p_mid = (t + 0.5) / 2^19`, `exact_p = 2^26 * (0.375 * p_mid^2 + 0.3125 * p_mid^3)`!
      Wait: at t = 4096 (max T for L=6): `p_mid = 4096 / 2^19 = 2^-7`, so:
        `2^26 * 0.375 * 2^-14 = 2^12 * 0.375 = 1536`!
        `2^26 * 0.3125 * 2^-21 = 2^5 * 0.3125 = 10`!
      So for L = 7 (`T` in [-2048, +2047]): `p_mid = (T + 0.5) / 2^18`, `exact_p = 2^26 * (0.375 * p_mid^2 + 0.3125 * p_mid^3)` = `1536 * u^2 + 10 * u^3` where `u = (T+0.5)/2048`! EXACT SAME 1536 AND 10!!
    """
    B = 12; half = 2048
    t = np.arange(-half, half, dtype=np.int64)
    s = (t < 0).astype(np.int64)
    tabs = np.where(t < 0, ~t, t)
    def z(i): return (t < 0).astype(np.int64) if i == 1 else (~t >> (B - i)) & 1

    # Q512 = 512 - sum_{i+j<=11} (x_ij << (11 - i - j))!
    # Check exact rows for B = 12 (i = 1..12, j > i, i+j <= 11 -> i <= 5!):
    #   i = 5: j = 6 -> 1 pair (bit 0)! Wait: 5+6=11 -> bit 0!
    #   i = 4: j = 5, 6, 7 -> 3 pairs (bits 2, 1, 0)!
    #   i = 3: j = 4..8 -> 5 pairs (bits 4..0)!
    #   i = 2: j = 3..9 -> 7 pairs (bits 6..0)!
    #   i = 1: j = 2..10 -> 9 pairs (bits 8..0)!
    # WAIT A SECOND!! i=5 has ONLY 1 SINGLE BIT (`x56 = z5 ^ z6`) — IT'S NOT A ROW, IT'S A FREE `cin` OR MERGED INTO `r4`!!
    # Check: sum_{i+j<=11, i<j} includes (5,6) with weight 1 (bit 0)!
    # In L=6 we had Q512 with B=13, which ALSO had (5,6) at bit 0! Why did we say 4 rows?
    # Because `r4` has bits 2,1,0 (`(4,5),(4,6),(4,7)`) AND `(5,6)` has weight 1 -> `(5,6)` goes into `r4`'s FREE `cin` slot!!
    Q512 = np.full_like(t, 512)
    for i in range(1, B + 1):
        for j in range(i + 1, B + 1):
            if i + j <= 11:
                Q512 -= (z(i) ^ z(j)) << (11 - i - j)

    p12 = [z(i) ^ z(12 - i) for i in range(1, 6)]   # (1,11),(2,10),(3,9),(4,8),(5,7) -> 5 pairs!
    p13 = [z(i) ^ z(13 - i) for i in range(1, 7)]   # (1,12),(2,11),(3,10),(4,9),(5,8),(6,7) -> 6 pairs!
    p14 = [z(i) ^ z(14 - i) for i in range(2, 7)]   # (2,12),(3,11),(4,10),(5,9),(6,8) -> 5 pairs!
    p15 = [z(i) ^ z(15 - i) for i in range(3, 8)]   # (3,12),(4,11),(5,10),(6,9),(7,8) -> 5 pairs!

    s12a = p12[0] ^ p12[1] ^ p12[2]; c12a = maj(p12[0], p12[1], p12[2])
    s12b = p12[3] ^ p12[4] ^ s12a;   c12b = maj(p12[3], p12[4], s12a)
    s13a = p13[0] ^ p13[1] ^ p13[2]; c13a = maj(p13[0], p13[1], p13[2])
    s13b = p13[3] ^ p13[4] ^ p13[5]; c13b = maj(p13[3], p13[4], p13[5])
    s14a = p14[0] ^ p14[1] ^ p14[2]; c14a = maj(p14[0], p14[1], p14[2])
    s14b = p14[3] ^ p14[4] ^ s14a;   c14b = maj(p14[3], p14[4], s14a)  # 5 pairs -> 2 MAJs + 1 sum s14b!
    c15a = maj(p15[0], p15[1], p15[2]); c15b = maj(p15[3], p15[4], np.zeros_like(t))  # 5 pairs -> 2 MAJs (1 is AND!)

    m_123 = maj(s12b, c13a, c13b); s_123 = s12b ^ c13a ^ c13b
    # Note: (5,6) uses Row 4 cin slot, so we have 3 FREE cin slots on r3, r2, r1 for (c12a, c12b, m_123)!
    base3 = 3 * (Q512 - c12a - c12b - m_123)

    top5 = tabs >> 6  # top 5 bits of 11-bit |T| (0..31)
    c5_q4 = np.rint(40.0 * (((np.arange(32) + 0.5) / 32.0) ** 3)).astype(np.int64)
    c5_q4_35_s = np.where(s == 0, np.minimum(c5_q4, 35)[top5], -c5_q4[top5])

    p_mid = (t.astype(float) + 0.5) / float(1 << 18)
    exact_p = (2.0**26) * (0.375 * p_mid**2 + 0.3125 * p_mid**3)
    reach = (t >= -2048) & (t <= 2036)

    curves = {
        "L7_exact":     np.rint(exact_p).astype(np.int64),
        "L7_q512_jt6":  base3 + ((c5_q4_35_s - 6*s_123 - 3*(s13a+s13b+c14a+c14b) - s14b - 2*(c15a+c15b) - 1) >> 2),
        "L7_q512_jt4":  base3 + ((c5_q4_35_s - 6*s_123 - 3*(s13a+s13b+c14a+c14b) - s14b - 2) >> 2),
    }
    print("=== 1. L = 7 (B = 12) `3 * Q_512` CURVES ===", flush=True)
    for nm, hp in curves.items():
        d = (hp - exact_p)[reach]
        post = hp - base3
        print(f"  {nm:14s}: span={d.max()-d.min():4.2f} std={d.std():.3f} min={hp.min():+2d} h[0]={hp[2048]} h[2036]={hp[2036+2048]} "
              f"post=[{post.min():+d},{post.max():+d}]", flush=True)
    return curves


def check_l7_lift_and_recover(hp):
    print("\n=== 2. L = 7 LIFT.populate(C[2], C[3]) AND T_new-ONLY RECOVER(c1) ===", flush=True)
    L = 7; half = 2048
    P = np.arange(-262144, 262144, dtype=np.int64)
    To = P >> L; Lin = P & 127; h = hp[To + half]; H = P + h
    reach = (H >= -262144) & (H < 262144) & ((H ^ P) >= 0)
    S = Lin[reach] + h[reach]; C = S >> L; Lo = S & 127
    To = To[reach]; Tn = To + C
    mo = np.where(To < 0, ~To, To); mn = np.where(Tn < 0, ~Tn, Tn)
    sn = (Tn < 0).astype(np.int64)
    c0 = C & 1; c1 = (C >> 1) & 1; C2 = C >> 2  # in 0..3 (ONLY 2 BITS!!)
    print(f"  C range: [{C.min()}, {C.max()}], C>>2 range: [{C2.min()}, {C2.max()}] (ONLY 2 BITS!!)")

    # A) Check LIFT.populate(C[2], C[3]) on (A4, c1, c0) [6 inputs, agrees on BOTH T_old & T_new!!]!
    for kf in (4, 5):
        ao = mo >> (11 - kf); an = mn >> (11 - kf)
        ns = 1 << (kf + 2)
        tab = np.full(ns, -1, dtype=np.int64)
        ok = True
        for a in (ao, an):
            kk = (a << 2) | (c1 << 1) | c0
            for kv, cv in zip(kk, C2):
                if tab[kv] == -1: tab[kv] = cv
                elif tab[kv] != cv: ok = False; break
            if not ok: break
        print(f"  LIFT.populate(C[2..3]) on (A{kf}, c1, c0) [{kf+2}b]: EXACT={ok} (care={int(np.sum(tab>=0))}/{ns})")
        if ok and kf == 4:
            for a in range(16):
                vals = [int(tab[(a << 2) | cc]) for cc in range(4)]
                if any(v >= 0 for v in vals):
                    s_v = " ".join("." if v < 0 else str(v) for v in vals)
                    print(f"    a4={a:2d} ({a:04b}): cc=0,1,2,3 -> {s_v}")

    # B) Check RECOVER(c1) on T_new ONLY!!
    for use_s in (False, True):
        for lb in (0, 1, 2):
            lh = (Lo >> (L - lb)) if lb else np.zeros_like(Lo)
            for kf in range(4, 8):
                fn = mn >> (11 - kf)
                nb = kf + lb + 1 + (1 if use_s else 0)
                k = (((fn << lb) | lh) << 1) | c0
                if use_s: k = (k << 1) | sn
                ns = 1 << nb
                mn1 = np.full(ns, 9, np.int64); mx1 = np.full(ns, -9, np.int64)
                np.minimum.at(mn1, k, c1); np.maximum.at(mx1, k, c1)
                if not np.any(mx1 > mn1):
                    care = int(np.sum(mn1 < 9))
                    print(f"  EXACT L7 T_new-only RECOVER(c1): kf={kf} lb={lb} s={str(use_s):5s} -> {nb:2d} inputs, {care}/{ns} care!")
                    break


def bench_l7_kernel():
    print("\n=== 3. EXACT TAPE(36) + K.Sim COST OF L = 7 `3 * Q_512` KERNEL & LIFT (C_entry = 7!) ===", flush=True)
    # State at entry to FIVE (after FOLD_K cP): L[0..6] (7w), T[0..11] (12w), v(7w), F_sat(3w) = 29 live -> C_entry = 7!
    # Step 1: post_row into w=8 [L[0..6], c0] (6 free fwd, 7 free rev via m_top? No, c0 is NOT measured yet!
    #   WAIT: c0 IS carried into DIV3_8_1 -> so post_row does NOT have m_top on c0! Check C_fwd=6, C_rev=6 on w=8!)
    c = Tape(36); c.tag("L7_POST_W8")
    c.reclaim(range(22, 29))  # 7 free
    L_w = list(range(7)); T_w = list(range(7, 19))
    c0 = c.alloc()[0]  # 6 free!
    A8 = L_w + [c0]
    i0 = len(c.ops)
    src = T_w[:5] + [None, None, None]
    debts = NW.fwd(c, src, A8, T_w[11])
    def undo_post():
        c.flip(A8)
        NW.game_add(c, src, A8, T_w[11], debts, len(c.free))
        c.flip(A8)
    c.install(i0, undo_post)
    fp = c.toffolis_exp(c.ops[i0:]); rp = c.toffolis_exp(c.rev(c.ops[i0:]))

    # Step 2: DIV3_8_1 (8+1 -> w=9 [L[0..6], c0, c1], m_top on c1, 5 free fwd, 6 free rev!)
    c2 = Tape(36); c2.tag("L7_DIV3_81")
    c2.reclaim(range(22, 30))  # 6 free (c0 already alloc'd)
    A8b = list(range(8)); m_top = c2.bit()
    i1 = len(c2.ops)
    c1 = c2.alloc()[0]  # 5 free!
    A9 = A8b + [c1]
    d3 = {}
    c2.cx(A9[0], A9[1])
    prev = c2.alloc()[0]; _comp_c(c2, None, A9[1], A9[0], prev)
    for i in range(2, 8):
        c2.cx(A9[i - 1], A9[i]); c2.cx(prev, A9[i])
        nxt = c2.alloc()[0]; _comp_c(c2, prev, A9[i], A9[i - 1], nxt)
        d3[i - 1] = c2.hmr(prev); c2.free_([prev]); prev = nxt
    c2.cx(A9[7], A9[8]); c2.cx(prev, A9[8])
    d3[7] = c2.hmr(prev); c2.free_([prev])

    def undo_d3():
        # Entry: A9[8] was HMR'd into m_top & freed -> 6 free wires!
        c2.z(A9[7], m_top)
        cw = {}; cur = None
        for i in range(1, 7):
            wi = c2.alloc()[0]; _comp_c(c2, cur, A9[i], A9[i - 1], wi); c2.z(wi, d3[i]); cw[i + 1] = wi; cur = wi
        # 0 free left! Pay d3[7] & m_top on c7 = _comp_c(cw[7], A9[7], A9[6]) via _pay_c (0 free needed? Wait: check!)
        _pay_c(c2, cw[7], A9[7], A9[6], d3[7])
        _pay_c(c2, cw[7], A9[7], A9[6], m_top)
        for i in range(7, 1, -1):
            c2.cx(A9[i - 1], A9[i]); c2.cx(cw[i], A9[i])
            _erase_c(c2, None if i == 2 else cw[i - 1], A9[i - 1], A9[i - 2], cw[i], free=True)
        c2.cx(A9[0], A9[1])

    c2.install(i1, undo_d3, spares=c2.free + [c1])
    fd3 = c2.toffolis_exp(c2.ops[i1:]); rd3 = c2.toffolis_exp(c2.rev(c2.ops[i1:]))

    # Verify DIV3_8_1 on K.Sim!
    rng = np.random.default_rng(7)
    vals = np.arange(256, dtype=np.int64)
    inv3 = pow(3, -1, 512)
    exp9 = (vals * inv3) & 511
    # Simulate m_top by appending HMR(c1, m_top) before rev!
    m_ops = list(c2.ops) + [("HMR", c1, m_top)]
    rev_d3 = c2.rev(c2.ops)
    for sd in (1, 2, 3):
        sim = K.Sim(256, 36, seed=sd)
        sim.set_word(A8b, vals)
        q0 = sim.q.copy()
        sim.run(c2.ops)
        assert np.array_equal(sim.get_word(A9), exp9), "DIV3_8_1 fwd mismatch!"
        sim.run([("HMR", c1, m_top)])
        sim.run(rev_d3)
        assert np.array_equal(sim.q, q0) and not sim.sign.any(), "DIV3_8_1 rev mismatch!"

    # Step 3: 4 SQ rows on w=9 (5 free fwd, 6 free rev via m_top!)
    c3 = Tape(36); c3.tag("L7_4SQ_W9")
    c3.reclaim(range(22, 29))  # 7 free
    L_w3 = list(range(7)); T_w3 = list(range(7, 19))
    c0_3, c1_3 = c3.alloc(2)  # 5 free!
    A9_3 = L_w3 + [c0_3, c1_3]; m_top3 = c3.bit()
    sq_f = sq_r = 0.0
    specs = [("r4", T_w3[:3], T_w3[11]), ("r3", T_w3[:5], T_w3[11]), ("r2", T_w3[:7], T_w3[11]), ("r1", T_w3[:9], T_w3[11])]
    for idx, (rn, sw, ci) in enumerate(specs):
        rf, rr = add_w_mtop(c3, A9_3, sw, ci, m_top3, is_last=(idx == 3), is_first_mtop=(idx == 0))
        sq_f += rf; sq_r += rr

    # Step 4: MUL3_w9 via mul3_opt.emit_mul3_mtop!
    c4 = Tape(36); c4.tag("L7_MUL3_W9")
    c4.reclaim(range(22, 31))  # 5 free!
    A9_4 = list(range(9)); m_top4 = c4.bit()
    mul3_opt.emit_mul3_mtop(c4, A9_4, m_top4, do_hmr_top=True)
    fm3 = c4.toffolis_exp(c4.ops); rm3 = c4.toffolis_exp(c4.rev(c4.ops))

    # Step 5: LIFT 11-bit add (T[0..10] += C[0..3]) at C_add = 5 (c0, c1, h0, h1 live -> 7 - 4 = 3? Wait:
    #   L[0..6](7) + T[0..11](12) + v(7) + F_sat(3) = 29 live -> 7 free!
    #   Alloc c0, c1 (from FIVE), h0, h1 (from LIFT) -> 4 wires -> 3 free during LIFT add!
    #   With early release of h0, h1 after bit 3 -> 5 free for upper 7 bits! Check C_add = 3 & C_add = 5!)
    for cadd in (3, 4, 5):
        cl = Tape(36); cl.tag(f"L7_LIFT_C{cadd}")
        cl.reclaim(range(22, 36 - cadd))
        src_l = [0, 1, 2, 3] + [None] * 7
        tgt_l = list(range(4, 15))  # 11 bits T[0..10]
        il = len(cl.ops)
        dl = NW.fwd(cl, src_l, tgt_l, None)
        def undo_l(src_l=src_l, tgt_l=tgt_l, dl=dl, cadd=cadd):
            cl.flip(tgt_l); NW.game_add(cl, src_l, tgt_l, None, dl, cadd); cl.flip(tgt_l)
        cl.install(il, undo_l)
        fl = cl.toffolis_exp(cl.ops); rl = cl.toffolis_exp(cl.rev(cl.ops))
        print(f"  L7 LIFT 11-bit add (C={cadd}): fwd={fl:5.2f} rev={rl:5.2f} TOT={fl+rl:5.2f} T")

    print(f"  L7 post_w8 (C=6)    : {fp:.2f} + {rp:.2f} = {fp+rp:.2f} T")
    print(f"  L7 DIV3_8_1 (m_top) : {fd3:.2f} + {rd3:.2f} = {fd3+rd3:.2f} T [K.Sim 3-seed PASS!]")
    print(f"  L7 4 SQ rows (w=9)  : {sq_f:.2f} + {sq_r:.2f} = {sq_f+sq_r:.2f} T")
    print(f"  L7 MUL3_w9 (C=5)    : {fm3:.2f} + {rm3:.2f} = {fm3+rm3:.2f} T")
    print(f"  ==> L7 KERNEL TOTAL = {fp+rp+fd3+rd3+sq_f+sq_r+fm3+rm3:.2f} T (or -15.00 T if r4 merged = {fp+rp+fd3+rd3+sq_f+sq_r+fm3+rm3-15:.2f} T!)", flush=True)


def check_l7_3m_lp(curves):
    print("\n=== 4. 3.13M LP (R33) FOR L = 7 `3 * Q_512` (cP, pairroute) ===", flush=True)
    target, tol = ps.load_ref()
    x = np.arange(1, ps.MAX_X + 1, dtype=np.int64)
    off = ps.offset(x)
    k, n, q, d, delta = ps.norm_root_m7(x)
    code_k = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    D, _ = pd.div1_lin_tuned(q, delta, 18, 5, "dm1", "1ms")
    for fn, mu2, fcost in [("F5_dm1+D2_m17", 17, 487.0), ("F5_dm1+D2_m18", 18, 489.0)]:
        P_raw, _ = pd.div2_lin_tuned(q, D, 19, 18, 1, "mux", "1ms", mu2)
        P = P_raw ^ code_k
        T = P >> 7
        for nm, hp in curves.items():
            H = P + hp[T + 2048]
            if int(H.max()) > 262143 or int(np.sum((H ^ P) < 0)) > 0:
                print(f"  {nm:14s} [{fn}]: OVF Hmax={H.max()} sign={int(np.sum((H^P)<0))}", flush=True)
                continue
            U = (H << 1) | (T & 1)
            y0, _ = ps.skip_main(q, U); w0 = pairroute.observable(y0, k)
            y1, _ = ps.skip_main(q, U ^ 1); w1 = pairroute.observable(y1, k)
            e0 = ((w0.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            e1 = ((w1.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61) - target).view(np.int64)
            med = int(np.median(e0))
            wb = np.where(np.abs(e1 - med) < np.abs(e0 - med), w1, w0)
            mr33, chr33, _ = ps.solve_lp_exact(wb, off, target, tol, 33)
            print(f"  {nm:14s} [{fn} {fcost:5.1f}T]: R33={mr33/1e6:+6.1f}M ({chr33:5.1f}T) | F+Ph={fcost+chr33:6.1f}T", flush=True)


def main():
    t0 = time.time()
    curves = make_l7_q512_curves()
    check_l7_lift_and_recover(curves["L7_q512_jt6"])
    bench_l7_kernel()
    check_l7_3m_lp(curves)
    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
