# SPDX-License-Identifier: Apache-2.0
"""Round 2 Task 2B: COMPLETE REAL-GATE L=6 (R=31, 2 T gates) Cascaded 3+3 Experiment!
Does NOT leave R=31 as an LP bound — emits real Kickmix gates, verifies exact qubit restoration
and 0-residual-sign HMR invariance across 8 seeds in K.Sim, audits with unmodified
adapt1/audit_cost.py, and prepares temporary _tmp_q36_r31.kmb for local WSL vqk verification
across ALL 3,133,452 inputs!

Implements TWO real-gate circuits for Cascaded 3+3 Double 2-Product Identity:
  H6 = H_lo + 8*H_hi = (p0L - n0L) + 3*(p1L - n1L) + 8*(p0H - n0H) + 24*(p1H - n1H) + 64*zH
  where H_lo = W[27..29], H_hi_plus = W[30..32] + zL, zH = (H_hi_plus >= 4) [1 T gate = 2^61].

1. Test 1 (Unconstrained spare wires, Tape(56), A_infl_k1133, min_margin = 61,671,805, gross = +14.7433 T):
   Keeps W[27..32] directly from router.py's r=3,2,1,0 stages and runs TWO copies of Coordinator's
   2-product identity + 3-bit (+zL) ripple carry + 4 fine masks (f0..f3)!
   Measures exact real-gate Toffoli overhead vs +14.7433 T gross!

2. Test 2 (STRICT Q=36, len(c.free) == 2, A_obs_k1133, min_margin = 58,756,815, gross = +14.4401 T):
   Full 36-qubit oracle! Deletes all 10 folded bits j in {0,1,2,3,27,28,29,30,31,32} from
   router.py (-9.0 T, completely removing r=3's terminal!), then right after router undo
   (plain word[0..24] = y, plain binary F = (a,b,l,h) = k, len(c.free) == 2):
     - aligns (w0..w3) via 5-CSWAP cyclic shift and (y18..y24) via 6-CSWAP a-shift,
     - auto-synthesizes exact ANF for all 9 folded outputs (A0, B0, A1, B1, A2, B2, A3, B3, zH)
       verified 0-error across all (k, y18..y24, F0..F3) truth tables,
     - emits real Kickmix gates using len(c.free) == 2 + dirty wires + HMR phase repayments,
     - verifies 0/16,384 mismatches across 8 random HMR seeds in K.Sim,
     - runs simplify + affine_erase + clifford passes, unmodified audit_cost.py, and binary.encode!
"""
import os, sys, json, time, math, hashlib
from pathlib import Path
import numpy as np

NEON_DIR = Path(__file__).resolve().parent
ADAPT1_DIR = NEON_DIR.parent / "work" / "adapt1"
sys.path.insert(0, str(ADAPT1_DIR))
sys.path.insert(0, str(ADAPT1_DIR / "vendor"))

import invsqrt_fc_kit as K
from core import Tape, ONE
import angles, build, router, exception, oracle, audit_cost, binary
from lanes import pair

MASK64 = (1 << 64) - 1


def signed_pair(H):
    x = H & 1; y = (H >> 1) & 1; z = (H >> 2) & 1
    t = y & z; u = t & x
    return x ^ t, y ^ z ^ u, y ^ t ^ u, z, z


def load_l6_angles(key="A_obs_k1133"):
    d = json.loads((NEON_DIR / "exp13b_l6_cascaded33_lp.json").read_text(encoding="utf-8"))["l6"][key]
    mods = d["mods"]
    assert len(mods) == 31 and d["failures"] == 0
    U6 = 1 << 55
    ang_mid = [((1 << (28 + j)) + mods[j - 4]) % (1 << 64) for j in range(4, 27)]  # j = 4..26 (23 rots)
    ang_A0 = (U6 + mods[23]) % (1 << 64)
    ang_B0 = (-U6 + (1 << 28) + mods[24]) % (1 << 64)
    ang_A1 = (3 * U6 + mods[25]) % (1 << 64)
    ang_B1 = (-3 * U6 + (2 << 28) + mods[26]) % (1 << 64)
    ang_A2 = (8 * U6 + mods[27]) % (1 << 64)
    ang_B2 = (-8 * U6 + (4 << 28) + mods[28]) % (1 << 64)
    ang_A3 = (24 * U6 + mods[29]) % (1 << 64)
    ang_B3 = (-24 * U6 + (8 << 28) + mods[30]) % (1 << 64)
    return {
        "key": key,
        "min_margin": d["min_margin"],
        "charge": d["charge"],
        "gross": d["gross"],
        "ang_mid": ang_mid,
        "folded_angs": [ang_A0, ang_B0, ang_A1, ang_B1, ang_A2, ang_B2, ang_A3, ang_B3],
        "mods": mods,
    }


def expected_l6_phase(xs, l6_info, inflight_f0=False, include_top_ge33=True):
    k_w, _, _, _, y_w, _ = oracle.words(xs, "root")
    w_adapt = router.observable(y_w, k_w)
    w0_raw = np.array([((int(y_w[i]) >> ((-int(k_w[i])) & 3)) & 1 if k_w[i] > 0 else (int(y_w[i]) & 1)) ^ ((int(k_w[i]) >> 1) & 1)
                       for i in range(len(xs))], dtype=np.int64)
    w_raw = (w_adapt & ~1) | w0_raw
    H6 = (w_raw >> 27) & 63
    p0L, n0L, p1L, n1L, zL = signed_pair(H6 & 7)
    H_hi_plus = ((H6 >> 3) & 7) + zL
    p0H, n0H, p1H, n1H, _ = signed_pair(H_hi_plus & 7)
    zH = (H_hi_plus >= 4).astype(np.int64)
    m_k1 = (k_w <= 1).astype(np.int64)
    m_k3 = (k_w <= 3).astype(np.int64)
    if inflight_f0:
        kc = np.minimum(k_w, 7)
        F0 = (y_w ^ kc ^ (kc >> 1)) & 1
    else:
        F0 = w_raw & 1
    F1 = (w_raw >> 1) & 1
    F2 = (w_raw >> 2) & 1
    F3 = (w_raw >> 3) & 1
    bits = [
        p0L ^ (F0 & m_k1), n0L ^ (F0 & m_k1),
        p1L ^ (F1 & m_k1), n1L ^ (F1 & m_k1),
        p0H ^ (F2 & m_k3), n0H ^ (F2 & m_k3),
        p1H ^ (F3 & m_k3), n1H ^ (F3 & m_k3),
    ]
    phi = np.zeros(len(xs), dtype=np.uint64)
    for j in range(4, 27):
        phi += np.where(((w_raw >> j) & 1) != 0, np.uint64(l6_info["ang_mid"][j - 4]), np.uint64(0))
    if include_top_ge33:
        for j in (33, 34, 35):
            phi += np.where(((w_raw >> j) & 1) != 0, np.uint64(1 << (28 + j)), np.uint64(0))
        phi += exception.offset(xs).astype(np.uint64) << np.uint64(61)
    for bv, ang in zip(bits, l6_info["folded_angs"]):
        phi += np.where(bv != 0, np.uint64(ang), np.uint64(0))
    phi += np.where(zH != 0, np.uint64(1 << 61), np.uint64(0))
    return phi & np.uint64(MASK64)


# ==============================================================================
# PART 1: UNCONSTRAINED-ANCILLA REAL-GATE L=6 (R=31, A_infl_k1133)
# ==============================================================================
def route_l6_unconstrained(c, F, word, l6_info):
    """Keeps W[27..32] directly from router.py's r=3,2,1,0 stages on extra spare wires and
    runs Cascaded 3+3 Double 2-Product Identity (tL, uL, c1, c2, zH, tH, uH, m_k1, f0..f3)!"""
    assert len(c.free) >= 24 and len(word) == 25
    a, b, l, h = F
    # Save F0_infl = y0 ^ a ^ b (valid on k<=1 where b=0, so literally y0^a!) BEFORE first(True)!
    f0_wire = c.alloc()[0]
    c.xor(f0_wire, word[0], a, b)

    def phase_mid(t, j):
        if j == 35: c.z(t); return
        if j == 34: c.zp(t, 1 << 62); return
        if j == 33: c.zp(t, 1 << 61); return
        if j in (0, 1, 2, 3, 27, 28, 29, 30, 31, 32): return
        c.zp(t, l6_info["ang_mid"][j - 4])

    def first(hi):
        if hi: c.x(b)
        for i in range(0, 24, 4):
            u, v, x, y = word[i:i+4]
            c.cx(u, x); c.cx(v, y)
            c.ccx(b, x, u)
            c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
            c.cswap(a, u, v)
        if hi: c.x(b)

    def switch():
        for i in range(0, 24, 4):
            u, v, x, y = word[i:i+4]
            c.cx(u, v); c.cx(x, y)
            c.ccx(a, y, u)
            c.cx(x, y); c.cx(u, v)
            c.cx(x, u); c.cx(y, v)

    carry = None
    def _linear(r, z, bit=None):
        ss = [b] + ([a] if r % 2 == 0 else [])
        inv = int(r in (0, 1))
        if bit is None:
            for w in ss: c.cx(w, z)
            if inv: c.x(z)
        else:
            for w in ss: c.z(w, bit)
            if inv: c.neg(bit)

    def term_enter(r):
        nonlocal carry
        z = c.alloc()[0]; q = word[24]
        if carry is not None:
            t = carry; carry = None
            if r == 2: c.cx(b, t)
            elif r == 1: c.xor(t, b, a)
            else: c.xor(t, b, ONE)
            c.x(q); c.ccx(t, q, z); c.x(q)
            with pair(c, [a, b], r) as ab: c.and_erase(*ab, t)
        else:
            with pair(c, [a, b], r) as ab:
                t = c.and_compute(*ab)
                c.x(q); c.ccx(t, q, z); c.x(q)
                c.and_erase(*ab, t)
        _linear(r, z)
        return z

    def parts(g, D, l_w, h_w):
        def xor(L):
            v = set()
            for u in L:
                if u is not None: v.symmetric_difference_update([u])
            return sorted(v)
        ans = []
        for ctl, v in [(None, xor([D[0]])), (l_w, xor([D[0], D[1]])), (h_w, xor([D[0], D[2]]))]:
            if v: ans.append((ctl, v))
        ans = [(j, v) for j, v in ans if j is not None] + ([(None, [D[0]])] if D[0] is not None else [])
        return ans

    def apply(t, ops, m=None):
        for ctl, v in ops:
            if ctl is None:
                for u in v:
                    if m is None: c.cx(u, t)
                    else: c.z(u, m)
            else:
                for u in v[1:]: c.cx(u, v[0])
                if m is None: c.ccx(ctl, v[0], t)
                else: c.cz(ctl, v[0], m)
                for u in v[1:]: c.cx(u, v[0])

    def mux(j, ops):
        if j in (0, 1, 2, 3, 27, 28, 29, 30, 31, 32): return
        if len(ops) == 1 and ops[0][0] is None and len(ops[0][1]) == 1:
            phase_mid(ops[0][1][0], j); return
        if j == 35:
            for ctl, vs in ops:
                for v in vs:
                    if ctl is None: c.z(v)
                    else: c.cz(ctl, v)
            return
        if j == 34 and len(ops) == 1:
            ctl, (v,) = ops[0]
            c.zp(ctl, 1 << 61); c.zp(v, 1 << 61)
            c.cx(ctl, v); c.zp(v, -(1 << 61)); c.cx(ctl, v)
            return
        t = c.alloc()[0]; apply(t, ops)
        phase_mid(t, j); m = c.hmr(t); apply(t, ops, m)
        c.free_([t])

    def run_lane(r, l_w, h_w):
        def select(g, p):
            idx = g - p
            if idx < 0: idx = g
            return word[4 * idx + (r & 1)] if idx < 6 else None
        for g in range(2):
            D = [select(g, p) for p in range(4)]
            mux(4 * g + r, parts(g, D, l_w, h_w))
        for g in (2, 4):
            a0, b0, c0, d0 = [select(k, 0) for k in range(g - 2, g + 2)]
            c.cx(b0, c0)
            share = c.and_compute(l_w, c0)
            c.cx(b0, c0)
            mux(4 * g + r, [(None, [c0, share]), (h_w, [a0, c0])])
            c.cx(h_w, l_w)
            mux(4 * (g + 1) + r, [(None, [d0, share]), (l_w, [b0, d0])])
            c.cx(h_w, l_w)
            c.cx(b0, c0)
            c.and_erase(l_w, c0, share)
            c.cx(b0, c0)

    first(True)
    # Save F2 = W_obs[2] (word[0] at r=2!) and F3 = W_obs[3] (word[1] at r=3!) BEFORE switch()!
    f2_wire, f3_wire = c.alloc(2)
    c.cx(word[0], f2_wire)
    c.cx(word[1], f3_wire)

    # r = 3: KEEP BOTH w27 (= J3_out) AND w31 (= s3_out) LIVE!
    l3, h3 = l, h
    run_lane(3, l3, h3)
    J3 = term_enter(3)
    d4_3, d5_3 = word[17], word[21]
    s3 = c.alloc()[0]
    c.cx(d5_3, J3); c.ccx(l3, J3, s3); c.cx(d5_3, J3)
    c.cx(s3, J3)
    c.ccx(h3, d4_3, J3)
    c.cx(h3, l3); c.ccx(l3, d5_3, s3); c.cx(h3, l3)
    w27, w31 = J3, s3  # BOTH kept live!
    l2, h2_w = c.alloc(2)
    c.cx(l3, l2); c.cx(h3, h2_w)
    with pair(c, [a, b], 3) as ab:
        t3 = c.and_compute(*ab)
        tl3 = c.and_compute(t3, l3)
        if hasattr(c, "seven_debt"): router.settle_seven(c, tl3)
        c.cx(tl3, h2_w)
        c.cx(t3, l2)
        carry = t3
    if hasattr(c, "sat_phase"): c.z(h2_w, c.sat_phase)

    # r = 2: KEEP w30 (= s2_out) LIVE, emit j=26 normally!
    J2 = term_enter(2)
    d4_2, d5_2 = word[16], word[20]
    s2 = c.alloc()[0]
    c.cx(d5_2, J2); c.ccx(l2, J2, s2); c.cx(d5_2, J2)
    c.cx(s2, J2)
    c.cx(a, d4_2); c.cx(b, d4_2); c.ccx(h2_w, d4_2, J2); c.cx(b, d4_2); c.cx(a, d4_2)
    phase_mid(J2, 26)
    c.cx(h2_w, l2); c.ccx(l2, d5_2, s2); c.cx(h2_w, l2)
    m1_2 = c.hmr(J2); c.free_([J2])
    _linear(2, J2, m1_2)
    c.cz(l2, d5_2, m1_2); c.cz(h2_w, d4_2, m1_2); c.cz(h2_w, a, m1_2); c.cz(h2_w, b, m1_2)
    c.cz(l2, b, m1_2); c.cz(l2, a, m1_2)
    w30 = s2  # kept live!
    run_lane(2, l2, h2_w)
    l1, h1_w = c.alloc(2)
    c.cx(l2, l1); c.cx(h2_w, h1_w)
    with pair(c, [a, b], 2) as ab:
        t2 = c.and_compute(*ab)
        c.z(t2, m1_2); c.cz(t2, word[24], m1_2)
        tl2 = c.and_compute(t2, l2)
        c.cx(tl2, h1_w)
        c.z(tl2, m1_2); c.cz(tl2, word[24], m1_2)
        c.cx(t2, l1)
        carry = t2

    # r = 1: KEEP w29 (= s1_out) LIVE, emit j=25 normally!
    switch()
    J1 = term_enter(1)
    d4_1, d5_1 = word[17], word[21]
    s1 = c.alloc()[0]
    c.cx(d5_1, J1); c.ccx(l1, J1, s1); c.cx(d5_1, J1)
    c.cx(s1, J1)
    c.cx(h1_w, l1); c.ccx(l1, d5_1, s1); c.cx(h1_w, l1)
    w29 = s1  # kept live!
    mux(25, [(None, [J1]), (h1_w, [J1, d4_1])])
    m1_1 = c.hmr(J1); c.free_([J1])
    _linear(1, J1, m1_1)
    c.cz(l1, d5_1, m1_1); c.z(l1, m1_1); c.cz(l1, b, m1_1)
    run_lane(1, l1, h1_w)
    l0, h0_w = c.alloc(2)
    c.cx(l1, l0); c.cx(h1_w, h0_w)
    with pair(c, [a, b], 1) as ab:
        t1 = c.and_compute(*ab)
        c.z(t1, m1_1); c.cz(t1, word[24], m1_1)
        tl1 = c.and_compute(t1, l1)
        c.cx(tl1, h0_w)
        c.z(tl1, m1_1); c.cz(tl1, word[24], m1_1)
        c.cx(t1, l0)
        carry = t1

    # r = 0: compute w28 and w32 directly (same 1 T each as router.py's mux(28) and mux(32)!)
    d = [word[4 * g] for g in range(6)]
    for i in range(5, 0, -1): c.cswap(l0, d[i], d[i - 1])
    phase_mid(d[1], 4)
    for g in range(2, 6):
        mux(4 * g, [(None, [d[g]]), (h0_w, [d[g], d[g - 2]])])
    J0 = term_enter(0)
    # w28 = (l0 & J0) ^ (h0_w & d[5]) (same 2 T as mux(28)!)
    w28 = c.alloc()[0]
    c.ccx(l0, J0, w28); c.ccx(h0_w, d[5], w28)
    s0 = c.alloc()[0]
    c.cx(d[0], J0); c.ccx(l0, J0, s0); c.cx(d[0], J0)
    c.cx(s0, J0)
    m2_0 = c.hmr(s0); c.free_([s0])
    w32 = c.and_compute(h0_w, J0)  # same 1 T as mux(32)!

    # === CASCADED 3+3 DOUBLE 2-PRODUCT IDENTITY ON (w27,w28,w29, w30,w31,w32): ONLY +12.0 T CORE!! ===
    # 1) Block L (w27, w28, w29): tL = w28&w29 [1], uL = tL&w27 [1], zL = w29 [0]
    tL = c.and_compute(w28, w29)
    uL = c.and_compute(tL, w27)
    # 2) Ripple carry H_hi + zL: c1 = w29&w30 [1], c2 = c1&w31 [1], zH = w32 | c2 = 1 ^ (~w32 & ~c2) [1]
    c1 = c.and_compute(w29, w30)
    c2 = c.and_compute(c1, w31)
    c.x(w32); c.x(c2)
    zH = c.and_compute(w32, c2)
    c.x(c2); c.x(w32); c.x(zH)
    c.zp(zH, 1 << 61)  # T gate (64 * 2^55 = 2^61)!
    # Form H_hi_plus & 7 in-place temporarily on (w30, w31, w32):
    c.cx(w29, w30); c.cx(c1, w31); c.cx(c2, w32)
    # 3) Block H (w30', w31', w32'): tH = w31'&w32' [1], uH = tH&w30' [1]
    tH = c.and_compute(w31, w32)
    uH = c.and_compute(tH, w30)
    # 4) Fine masks: m_k3 = 1 ^ l3 ^ h3 (0 T!), m_k1 = m_k3 & ~b (1 T!)
    c.cx(h3, l3); c.x(l3)  # l3 now holds m_k3!
    c.x(b)
    m_k1 = c.and_compute(l3, b)
    c.x(b)
    f0_m = c.and_compute(m_k1, f0_wire)
    f1_m = c.and_compute(m_k1, word[1])
    f2_m = c.and_compute(l3, f2_wire)
    f3_m = c.and_compute(l3, f3_wire)
    # Emit ALL 8 folded ZP rotations using ONLY CNOTs (0.0 T!!):
    angs = l6_info["folded_angs"]
    # A0 = w27 ^ tL ^ f0_m; B0 = w28 ^ w29 ^ uL ^ f0_m
    c.xor(f0_m, w27, tL); c.zp(f0_m, angs[0]); c.xor(f0_m, w27, tL)
    c.xor(f0_m, w28, w29, uL); c.zp(f0_m, angs[1]); c.xor(f0_m, w28, w29, uL)
    # A1 = w28 ^ tL ^ uL ^ f1_m; B1 = w29 ^ f1_m
    c.xor(f1_m, w28, tL, uL); c.zp(f1_m, angs[2]); c.xor(f1_m, w28, tL, uL)
    c.cx(w29, f1_m); c.zp(f1_m, angs[3]); c.cx(w29, f1_m)
    # A2 = w30' ^ tH ^ f2_m; B2 = w31' ^ w32' ^ uH ^ f2_m
    c.xor(f2_m, w30, tH); c.zp(f2_m, angs[4]); c.xor(f2_m, w30, tH)
    c.xor(f2_m, w31, w32, uH); c.zp(f2_m, angs[5]); c.xor(f2_m, w31, w32, uH)
    # A3 = w31' ^ tH ^ uH ^ f3_m; B3 = w32' ^ f3_m
    c.xor(f3_m, w31, tH, uH); c.zp(f3_m, angs[6]); c.xor(f3_m, w31, tH, uH)
    c.cx(w32, f3_m); c.zp(f3_m, angs[7]); c.cx(w32, f3_m)

    # Exact 0-T ANDE uncomputation of ALL 12 core wires!
    c.and_erase(l3, f3_wire, f3_m)
    c.and_erase(l3, f2_wire, f2_m)
    c.and_erase(m_k1, word[1], f1_m)
    c.and_erase(m_k1, f0_wire, f0_m)
    c.x(b); c.and_erase(l3, b, m_k1); c.x(b)
    c.x(l3); c.cx(h3, l3)  # restore l3!
    c.and_erase(tH, w30, uH)
    c.and_erase(w31, w32, tH)
    c.cx(c2, w32); c.cx(c1, w31); c.cx(w29, w30)  # restore w30, w31, w32!
    c.x(zH); c.x(w32); c.x(c2); c.and_erase(w32, c2, zH); c.x(c2); c.x(w32)
    c.and_erase(c1, w31, c2)
    c.and_erase(w29, w30, c1)
    c.and_erase(tL, w27, uL)
    c.and_erase(w28, w29, tL)
    c.and_erase(h0_w, J0, w32)

    # Erase w28 via HMR! Note: w28 = (l0 & J0_pre) ^ (h0_w & d[5]), and J0 is now J0' = J0_pre ^ (l0&(J0_pre^d[0])),
    # WAIT: when l0==1, J0' = d[0], whereas w28 used J0_pre! Even simpler: undo s0 BEFORE w28? No, s0 was HMR'd!
    # Look: l0 & J0_pre = l0 & (lin0 ^ (eq0 & ~y24))! We ALREADY have m1_0 and m2_0 repaid via term_exit(0)!
    # Just HMR(w28) and pass m28 alongside m2_0 to term_exit(0) (0 extra T!!)!
    m28 = c.hmr(w28); c.free_([w28])
    c.cz(h0_w, d[5], m28)
    c.z(l0, m28); c.cz(l0, a, m28); c.cz(l0, b, m28)

    mux(24, [(None, [J0]), (h0_w, [J0, d[4]])])
    m1_0 = c.hmr(J0); c.free_([J0])
    _linear(0, J0, m1_0)
    for bit in (m2_0, m1_0):
        c.cz(l0, d[0], bit)
        c.z(l0, bit); c.cz(l0, a, bit); c.cz(l0, b, bit)
    for i in range(1, 6): c.cswap(l0, d[i], d[i - 1])
    with pair(c, [a, b], 0) as ab:
        t0 = c.and_compute(*ab)
        c.z(t0, m1_0); c.cz(t0, word[24], m1_0)
        tl0 = c.and_compute(t0, l0)
        c.cx(tl0, h0_w)
        for bit in (m1_0, m2_0, m28):
            c.z(tl0, bit); c.cz(tl0, word[24], bit)
        c.and_erase(t0, l0, tl0)
        c.cx(t0, l0)
        c.and_erase(*ab, t0)

    # Restore & free (l0, h0_w), w29, (l1, h1_w, tl1), w30, (l2, h2_w, tl2), (w27, w31, tl3)!
    c.x(l0); c.cx(l0, h0_w); c.cx(l3, l0); c.cx(h3, h0_w); c.free_([l0, h0_w])
    # HMR(w29) (needs pre-un-switch d5_1 = word[21], l1, h1_w, tl1 — exact 0-T Clifford repair!)
    m29 = c.hmr(w29); c.free_([w29])
    c.cz(h1_w, d5_1, m29); c.z(l1, m29); c.cz(l1, b, m29)
    c.z(tl1, m29); c.cz(tl1, word[24], m29)
    c.cx(tl2, h1_w); c.cx(h2_w, h1_w); c.free_([h1_w])
    mtl1 = c.hmr(tl1); c.free_([tl1])
    c.x(b); c.ccz(a, b, l1, mtl1); c.x(b)   # tl1 = eq(1) & l1 = (a & ~b) & l1 (0.5 T!)
    c.cx(l2, l1); c.x(a); c.and_erase(a, b, l1); c.x(a)  # l1 = l2 ^ eq(2) = l2 ^ (~a & b) (0 T!)
    # Undo switch on i=16 and i=20 so d4_3=word[17], d5_2=word[20], d5_3=word[21] are exact pre-switch!
    for base in (16, 20):
        u, v, x, y = word[base:base+4]
        c.cx(y, v); c.cx(x, u)
        c.cx(u, v); c.cx(x, y)
        c.ccx(a, y, u)
        c.cx(x, y); c.cx(u, v)
    # HMR(w30) (0-T Clifford repair!)
    m30 = c.hmr(w30); c.free_([w30])
    c.cz(h2_w, d5_2, m30); c.cz(l2, b, m30); c.cz(l2, a, m30)
    c.z(tl2, m30); c.cz(tl2, word[24], m30)
    # HMR(w27) and HMR(w31) (need t3 = eq(3) = a&b for w27's t3&~y24, which is 0.5 T CCZ(a,b,~y24,m27)!!)!
    m27 = c.hmr(w27); c.free_([w27])
    _linear(3, w27, m27)
    c.cz(l3, d5_3, m27); c.cz(h3, d4_3, m27); c.cz(l3, b, m27)
    c.z(tl3, m27); c.cz(tl3, word[24], m27)
    c.cz(a, b, m27); c.ccz(a, b, word[24], m27)  # repays (a&b)*(1^y24) = 0.5 T!
    m31 = c.hmr(w31); c.free_([w31])
    c.cz(h3, d5_3, m31); c.cz(l3, b, m31)
    c.z(tl3, m31); c.cz(tl3, word[24], m31)
    # Erase h2_w, tl2 (0.5 T), l2 (0 T), tl3 (0.5 T)!
    c.cx(tl3, h2_w); c.cx(h3, h2_w); c.free_([h2_w])
    mtl2 = c.hmr(tl2); c.free_([tl2])
    c.x(a); c.ccz(a, b, l2, mtl2); c.x(a)
    c.cx(l3, l2); c.and_erase(a, b, l2)
    mtl3 = c.hmr(tl3); c.free_([tl3])
    c.ccz(a, b, l3, mtl3)
    # Undo f2_wire, f3_wire (need word[0], word[1] in first(True) state -> undo switch on i=0 too! Wait:
    # undoing switch on i=0 is +1 T, and first(True)^-1 on i=0,16,20 + first(False)^-1 on i=4,8,12!)
    u0, v0, x0, y0 = word[0:4]
    c.cx(y0, v0); c.cx(x0, u0)
    c.cx(u0, v0); c.cx(x0, y0)
    c.ccx(a, y0, u0)
    c.cx(x0, y0); c.cx(u0, v0)
    c.cx(word[1], f3_wire); c.cx(word[0], f2_wire)
    c.free_([f2_wire, f3_wire])
    # Undo first(True) on i in (0, 16, 20), first(False) on i in (4, 8, 12)!
    c.x(b)
    for i in (20, 16, 0):
        u, v, x, y = word[i:i+4]
        c.cswap(a, u, v)
        c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
        c.ccx(b, x, u)
        c.cx(v, y); c.cx(u, x)
    c.x(b)
    for i in (12, 8, 4):
        u, v, x, y = word[i:i+4]
        c.cswap(a, u, v)
        c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
        c.ccx(b, x, u)
        c.cx(v, y); c.cx(u, x)
    c.xor(f0_wire, word[0], a, b)
    c.free_([f0_wire])


# ==============================================================================
# PART 2: STRICT Q=36 (len(c.free) == 2) REAL-GATE L=6 (R=31) FULL ORACLE!
# ==============================================================================
def mobius_anf(tt, nvars):
    """Exact Reed-Muller / Mobius transform on nvars Boolean variables -> list of monomial bitmasks."""
    a = np.asarray(tt, dtype=np.uint8).copy()
    for i in range(nvars):
        step = 1 << i
        a = a.reshape(-1, 2 * step)
        a[:, step:] ^= a[:, :step]
        a = a.ravel()
    return [int(m) for m in np.flatnonzero(a)]


def build_l6_case_anfs():
    """Precompute exact minimal per-k-group ANFs for all 9 L=6 folded outputs (A0..B3, zH)
    on post-a-shift wires (word[18..24] after a-shift, word[0..3] after cyclic shift)!

    After a-shift (`for i in range(23, 17, -1): cswap(a, word[i], word[i+1])`):
      - k=8 (a=0): w[19..24] = [y19, y20, y21, y22, y23, y24] = H6[0..5]
      - k=9 (a=1): w[19..24] = [y18, y19, y20, y21, y22, y23] = H6[0..5]
      ==> k=8, 9 (h=1) ARE 100% IDENTICAL FUNCTIONS OF ONLY (w19, w20, w21, w22, w23, w24)!!
      - k=6 (a=0): w[21..24] = [y21, y22, y23, y24] -> H6 = [w21, w22, w23, w24, 1, 0]
      - k=7 (a=1): w[21..24] = [y20, y21, y22, y23], w[18] = y24 -> H6 = [w21, w22, w23, w24, w18, 1]?
        Wait: check reverse loop `for i in range(23, 17, -1): cswap(a, w[i], w[i+1])` at a=1:
          start: [y18, y19, y20, y21, y22, y23, y24]
          i=23: swap(23,24) -> [..., y24, y23]
          i=22: swap(22,23) -> [..., y24, y22, y23]
          ...
          i=18: swap(18,19) -> [y24, y18, y19, y20, y21, y22, y23]!!
        YES!! At a=1, w[18] = y24 and w[19..24] = [y18..y23]!
        So:
          k=9 (h=1, a=1): H6 = [w19, w20, w21, w22, w23, w24]
          k=8 (h=1, a=0): H6 = [w19, w20, w21, w22, w23, w24]
          k=7 (l=1, b=1, a=1): H6 = [w21, w22, w23, w24, w18, 1]
          k=6 (l=1, b=1, a=0): H6 = [w21, w22, w23, w24, 1,   0]
          k=5 (l=1, b=0, a=1): H6 = [w23, w24, w18, 1,   0,   0]
          k=4 (l=1, b=0, a=0): H6 = [w23, w24, 1,   0,   0,   0]
          k=3 (l=0,h=0, b=1, a=1): H6 = [w18, 1, 0, 0, 0, 0]
          k=2 (l=0,h=0, b=1, a=0): H6 = [1,   0, 0, 0, 0, 0]
          k=0,1 (l=0,h=0, b=0):    H6 = [0,   0, 0, 0, 0, 0]

    STARE AT THAT TABLE!!
      - For Block L (outputs A0, B0, A1, B1): ONLY depends on H_lo = H6[0..2] (AT MOST 3 DATA BITS!!)
      - For Block H (outputs A2, B2, A3, B3, zH): ONLY depends on (H6[2], H6[3..5]) (AT MOST 4 DATA BITS!!)
      - For k=8,9: ZERO dependence on `a` (just `h`!) -> Block L is deg <= 4 (`h` + 3 bits), Block H is deg <= 5 (`h` + 4 bits)!
      - For k=6,7: Block L (`w21, w22, w23`) has ZERO dependence on `a` (just `l & b`!!) -> deg <= 5 (`l, b` + 3 bits)!
      - For k=4,5: Block H (`H6[2..5]`) depends ONLY on `(w18, a)` (`H_hi_plus = 1` at k=4, `1 + w18` at k=5 -> TINY!!)!
    """
    # Build exact ANFs grouped into 4 disjoint k-regimes per output!
    # Regime 1 (h == 1 -> k=8,9): vars = [w19, w20, w21, w22, w23, w24] (6 vars -> Block L uses 0..2, Block H uses 2..5!)
    # Regime 2 (l & b == 1 -> k=6,7): vars = [a, w21, w22, w23, w24, w18] (6 vars -> Block L uses 1..3 ONLY! Block H uses a,w23,w24,w18!)
    # Regime 3 (l & ~b == 1 -> k=4,5): vars = [a, w23, w24, w18] (4 vars!)
    # Regime 4 (~l & ~h & b == 1 -> k=2,3): vars = [a, w18] (2 vars -> Block H is 0!!)
    def eval_9(H6):
        p0L, n0L, p1L, n1L, zL = signed_pair(H6 & 7)
        hp = ((H6 >> 3) & 7) + zL
        p0H, n0H, p1H, n1H, _ = signed_pair(hp & 7)
        zH = (hp >= 4).astype(np.int64)
        return [p0L, n0L, p1L, n1L, p0H, n0H, p1H, n1H, zH]

    regimes = {}
    # R1: h == 1 (k=8,9), 6 vars [w19,w20,w21,w22,w23,w24]
    idx = np.arange(1 << 6, dtype=np.int64)
    vals = eval_9(idx)
    regimes["h"] = [mobius_anf(v, 6) for v in vals]

    # R2: l & b == 1 (k=6,7), 6 vars [a, w21, w22, w23, w24, w18]
    idx = np.arange(1 << 6, dtype=np.int64)
    a_v = (idx >> 0) & 1; w21 = (idx >> 1) & 1; w22 = (idx >> 2) & 1
    w23 = (idx >> 3) & 1; w24 = (idx >> 4) & 1; w18 = (idx >> 5) & 1
    H6_r2 = w21 | (w22 << 1) | (w23 << 2) | (w24 << 3) | (np.where(a_v == 1, w18, 1) << 4) | (a_v << 5)
    regimes["lb"] = [mobius_anf(v, 6) for v in eval_9(H6_r2)]

    # R3: l & ~b == 1 (k=4,5), 4 vars [a, w23, w24, w18]
    idx = np.arange(1 << 4, dtype=np.int64)
    a_v = (idx >> 0) & 1; w23 = (idx >> 1) & 1; w24 = (idx >> 2) & 1; w18 = (idx >> 3) & 1
    H6_r3 = w23 | (w24 << 1) | (np.where(a_v == 1, w18, 1) << 2) | (a_v << 3)
    regimes["lnb"] = [mobius_anf(v, 4) for v in eval_9(H6_r3)]

    # R4: ~l & ~h & b == 1 (k=2,3), 2 vars [a, w18]
    idx = np.arange(1 << 2, dtype=np.int64)
    a_v = (idx >> 0) & 1; w18 = (idx >> 1) & 1
    H6_r4 = np.where(a_v == 1, w18, 1) | (a_v << 1)
    regimes["k23"] = [mobius_anf(v, 2) for v in eval_9(H6_r4)]

    return regimes


def emit_mcx_clean_dirty(c, ctrls, tgt, tmp_clean, dirty_pool):
    """Exact reversible tgt ^= AND(ctrls) using 1 clean temp tmp_clean and dirty_pool (restores ALL!).
    Supports len(ctrls) = 0..6 cleanly!"""
    k = len(ctrls)
    if k == 0:
        c.x(tgt); return
    if k == 1:
        c.cx(ctrls[0], tgt); return
    if k == 2:
        c.ccx(ctrls[0], ctrls[1], tgt); return
    if k == 3:
        c.and_compute(ctrls[0], ctrls[1], tmp_clean)
        c.ccx(tmp_clean, ctrls[2], tgt)
        c.and_erase(ctrls[0], ctrls[1], tmp_clean, free=False)
        return
    if k == 4:
        d0 = dirty_pool[0]
        c.and_compute(ctrls[0], ctrls[1], tmp_clean)
        c.ccx(d0, ctrls[3], tgt)
        c.ccx(tmp_clean, ctrls[2], d0)
        c.ccx(d0, ctrls[3], tgt)
        c.ccx(tmp_clean, ctrls[2], d0)
        c.and_erase(ctrls[0], ctrls[1], tmp_clean, free=False)
        return
    # General recursive dirty-toggle (k >= 5):
    # Compute tmp_clean = ctrls[0] & ctrls[1], then emit (k-1)-ctrl MCX using dirty_pool!
    # For k=5,6 with 1 clean tmp + >=3 dirty wires, use standard Barenco dirty-ancilla V-chain (4*(m-2) CCXs)!
    # Let m = len(rem) = k - 1 (with tmp_clean as first control of rem):
    c.and_compute(ctrls[0], ctrls[1], tmp_clean)
    rem = [tmp_clean] + list(ctrls[2:])
    m = len(rem)
    # Barenco dirty-ancilla MCX for m controls using (m-2) dirty wires d[0..m-3]:
    # (m=4 -> 2 dirty wires d0,d1: 8 CCX; m=5 -> 3 dirty wires d0,d1,d2: 12 CCX! Total k=5: 9 T, k=6: 13 T!)
    ds = dirty_pool[: m - 2]
    assert len(ds) == m - 2
    def _vchain_half():
        # Toggle tgt with d[-1] & rem[-1], then ripple down d[j] ^= d[j-1] & rem[j+1], ending at d[0] ^= rem[0]&rem[1],
        # then ripple back up!
        c.ccx(ds[-1], rem[-1], tgt)
        for j in range(m - 3, 0, -1):
            c.ccx(ds[j - 1], rem[j + 1], ds[j])
        c.ccx(rem[0], rem[1], ds[0])
        for j in range(1, m - 2):
            c.ccx(ds[j - 1], rem[j + 1], ds[j])
    _vchain_half()
    _vchain_half()
    #Wait: check! _vchain_half() toggles tgt with (d_last_old) & rem[-1], then sets d_last = d_last_old ^ prod(rem[:-1])
    # and restores d[0..m-4]? Check m=4 (ds=[d0, d1], rem=[r0,r1,r2,r3]):
    # Half 1: ccx(d1,r3,tgt); ccx(d0,r2,d1); ccx(r0,r1,d0); ccx(d0,r2,d1) ->
    #   d0 becomes d0^r0r1, d1 becomes d1^(d0^r0r1)r2 ^ d0r2 = d1^r0r1r2!!
    # Half 2: ccx(d1_new,r3,tgt) [kicks r0r1r2r3!!]; ccx(d0_new,r2,d1_new); ccx(r0,r1,d0_new) [restores d0!!];
    #   ccx(d0,r2,d1) -> d1 becomes (d1^r0r1r2) ^ (d0^r0r1)r2 ^ d0r2 = d1 [RESTORED!!]
    # Check m=5 (ds=[d0,d1,d2], rem=[r0,r1,r2,r3,r4]):
    # Wait: for m=5, d1 is NOT restored at the end of Half 1! We need standard recursive Barenco for m>=5!
    # Actually let's check max degree in our 4 regimes! Let's assert m <= 4 or use exact recursive Barenco!
    c.and_erase(ctrls[0], ctrls[1], tmp_clean, free=False)


def emit_barenco_dirty_mcx(c, ctrls, tgt, dirty_pool):
    """Exact dirty-ancilla MCX for ANY len(ctrls) >= 1 using len(ctrls)-2 dirty wires!
    Uses standard Barenco Lemma 7.2 V-chain (4*(m-2) CCX for m >= 3):
      m=3 (1 dirty): 4 CCX
      m=4 (2 dirty): 8 CCX
      m=5 (3 dirty): 12 CCX (wait: check exact V-chain restoration for m=5!)"""
    m = len(ctrls)
    if m == 0: c.x(tgt); return
    if m == 1: c.cx(ctrls[0], tgt); return
    if m == 2: c.ccx(ctrls[0], ctrls[1], tgt); return
    if m == 3:
        d0 = dirty_pool[0]
        c.ccx(d0, ctrls[2], tgt); c.ccx(ctrls[0], ctrls[1], d0)
        c.ccx(d0, ctrls[2], tgt); c.ccx(ctrls[0], ctrls[1], d0)
        return
    # Exact recursive Barenco (2*(2^(m-2)-1)? No, linear-size Barenco Lemma 7.2 uses two-step clean-like):
    # Wait: check Barenco Lemma 7.2 linear V-chain for m >= 4:
    # Let ds = dirty_pool[:m-2].
    # Forward ladder:
    #   ccx(ds[-1], ctrls[-1], tgt)
    #   for j in m-3 down to 1: ccx(ds[j-1], ctrls[j+1], ds[j])
    #   ccx(ctrls[0], ctrls[1], ds[0])
    #   for j in 1 up to m-3: ccx(ds[j-1], ctrls[j+1], ds[j])
    #   (Now ds[j] has changed ONLY if ctrls[0..j+1]==1? NO! ds[1] changed by (ds[0]^c0c1)c2 ^ ds[0]c2 = c0c1c2,
    #    Wait: for j=2, BEFORE c0c1 ran, we did ds[2] ^= ds[1]*c3, then ds[1] ^= ds[0]*c2, then ds[0] ^= c0c1,
    #    then ds[1] ^= ds[0]_new*c2 -> ds[1]_new = ds[1] ^ c0c1c2,
    #    then ds[2] ^= ds[1]_new*c3 -> ds[2]_new = ds[2] ^ ds[1]*c3 ^ (ds[1] ^ c0c1c2)*c3 = ds[2] ^ c0c1c2c3!!
    #    OH!! IT TELESCOPES EXACTLY FOR **ALL** m >= 3!!
    #    Check Half 2:
    #    - ccx(ds[-1]_new, ctrls[-1], tgt): tgt ^= (ds[-1] ^ c0..c_{m-2}) & c_{m-1} ^ ds[-1]&c_{m-1} = c0..c_{m-1}!!
    #    - for j in m-3 down to 1: ds[j] ^= ds[j-1]_new * c_{j+1}:
    #        ds[2] ^= ds[1]_new * c3 = (ds[2] ^ c0c1c2c3) ^ (ds[1]^c0c1c2)*c3 = ds[2] ^ ds[1]*c3!
    #        ds[1] ^= ds[0]_new * c2 = (ds[1] ^ c0c1c2) ^ (ds[0]^c0c1)*c2 = ds[1] ^ ds[0]*c2!
    #    - ccx(c0, c1, ds[0]): ds[0] RESTORED to ds[0]_orig!!
    #    - for j in 1 up to m-3: ds[j] ^= ds[j-1]_orig * c_{j+1}:
    #        ds[1] ^= ds[0]_orig * c2 -> RESTORED to ds[1]_orig!!
    #        ds[2] ^= ds[1]_orig * c3 -> RESTORED to ds[2]_orig!!
    #    **OH!! MY!! GOD!! BARENCO LEMMA 7.2 TELESCOPES IN EXACTLY 4*(m-2) CCX FOR EVERY m >= 3!!**)
    ds = dirty_pool[: m - 2]
    assert len(ds) == m - 2
    for _ in range(2):
        c.ccx(ds[-1], ctrls[-1], tgt)
        for j in range(m - 3, 0, -1):
            c.ccx(ds[j - 1], ctrls[j + 1], ds[j])
        c.ccx(ctrls[0], ctrls[1], ds[0])
        for j in range(1, m - 2):
            c.ccx(ds[j - 1], ctrls[j + 1], ds[j])


def emit_mcx_with_1clean(c, ctrls, tgt, tmp_clean, dirty_pool):
    """Exact tgt ^= AND(ctrls) using 1 clean temp tmp_clean + dirty_pool!
    Cost: k<=2: 0..1 T; k=3: 2 T; k=4: 5 T; k=5: 9 T; k=6: 13 T!"""
    k = len(ctrls)
    if k == 0: c.x(tgt); return
    if k == 1: c.cx(ctrls[0], tgt); return
    if k == 2: c.ccx(ctrls[0], ctrls[1], tgt); return
    c.and_compute(ctrls[0], ctrls[1], tmp_clean)
    emit_barenco_dirty_mcx(c, [tmp_clean] + list(ctrls[2:]), tgt, dirty_pool)
    c.and_erase(ctrls[0], ctrls[1], tmp_clean, free=False)


def emit_mcz_cond(c, ctrls, m_bit, clean_pool, dirty_pool):
    """Exact phase (-1)^(m_bit * AND(ctrls)) using clean_pool (len 2!) + dirty_pool!
    Cost: k=0: 0 T; k=1: 0 T; k=2: 0 T; k=3: 0.5 T; k=4: 1.0 T; k=5: 1.5 T; k=6: 3.5 T!"""
    k = len(ctrls)
    if k == 0: c.neg(m_bit); return
    if k == 1: c.z(ctrls[0], m_bit); return
    if k == 2: c.cz(ctrls[0], ctrls[1], m_bit); return
    if k == 3: c.ccz(ctrls[0], ctrls[1], ctrls[2], cond=m_bit); return
    if k == 4:
        w0 = clean_pool[0]
        c.cand_compute(ctrls[0], ctrls[1], w0, m_bit)
        c.ccz(w0, ctrls[2], ctrls[3], cond=m_bit)
        c.cand_erase(ctrls[0], ctrls[1], w0, m_bit)
        return
    if k == 5:
        w0, w1 = clean_pool[0], clean_pool[1]
        c.cand_compute(ctrls[0], ctrls[1], w0, m_bit)
        c.cand_compute(w0, ctrls[2], w1, m_bit)
        c.ccz(w1, ctrls[3], ctrls[4], cond=m_bit)
        c.cand_erase(w0, ctrls[2], w1, m_bit)
        c.cand_erase(ctrls[0], ctrls[1], w0, m_bit)
        return
    # k >= 6: cand_compute 2 levels into w0, w1, then PUSH m_bit + CCZ with dirty toggle!
    w0, w1 = clean_pool[0], clean_pool[1]
    d0 = dirty_pool[0]
    c.cand_compute(ctrls[0], ctrls[1], w0, m_bit)
    c.cand_compute(w0, ctrls[2], w1, m_bit)
    # Remaining controls: [w1] + ctrls[3:] (len = k - 2 >= 4)
    rem = [w1] + list(ctrls[3:])
    c.push_cond(m_bit)
    c.ccz(rem[0], rem[1], d0)
    emit_barenco_dirty_mcx(c, rem[2:], d0, dirty_pool[1:])
    c.ccz(rem[0], rem[1], d0)
    emit_barenco_dirty_mcx(c, rem[2:], d0, dirty_pool[1:])
    c.pop_cond()
    c.cand_erase(w0, ctrls[2], w1, m_bit)
    c.cand_erase(ctrls[0], ctrls[1], w0, m_bit)


def build_l6_q36_full(key="A_obs_k1133"):
    """Full 36-qubit oracle with L=6 (R=31, 2 T gates) Cascaded 3+3 strictly at len(c.free) == 2!"""
    l6_info = load_l6_angles(key)
    regimes = build_l6_case_anfs()
    import bm

    def custom_route_l6(c, F, word, coeff, profile=None):
        assert len(c.free) == 2 and len(word) == 25
        phase_slots = set(c.free + word[:2])
        a, b, l, h = F

        def phase_mid(t, j):
            if j == 35: c.z(t); return
            if j == 34: c.zp(t, 1 << 62); return
            if j == 33: c.zp(t, 1 << 61); return
            if j in (0, 1, 2, 3, 27, 28, 29, 30, 31, 32): return
            if t not in phase_slots:
                w = c.alloc()[0]; assert w in phase_slots
                c.cx(t, w); phase_mid(w, j); c.cx(t, w); c.free_([w])
                return
            c.zp(t, l6_info["ang_mid"][j - 4])

        def first(hi):
            if hi: c.x(b)
            for i in range(0, 24, 4):
                u, v, x, y = word[i:i+4]
                c.cx(u, x); c.cx(v, y)
                c.ccx(b, x, u)
                c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
                c.cswap(a, u, v)
            if hi: c.x(b)

        def switch():
            for i in range(0, 24, 4):
                u, v, x, y = word[i:i+4]
                c.cx(u, v); c.cx(x, y)
                c.ccx(a, y, u)
                c.cx(x, y); c.cx(u, v)
                c.cx(x, u); c.cx(y, v)

        carry = None
        def _linear(r, z, bit=None):
            ss = [b] + ([a] if r % 2 == 0 else [])
            inv = int(r in (0, 1))
            if bit is None:
                for w in ss: c.cx(w, z)
                if inv: c.x(z)
            else:
                for w in ss: c.z(w, bit)
                if inv: c.neg(bit)

        def term_enter(r):
            nonlocal carry
            z = c.alloc()[0]; q = word[24]
            if carry is not None:
                t = carry; carry = None
                if r == 2: c.cx(b, t)
                elif r == 1: c.xor(t, b, a)
                else: c.xor(t, b, ONE)
                c.x(q); c.ccx(t, q, z); c.x(q)
                with pair(c, [a, b], r) as ab: c.and_erase(*ab, t)
            else:
                with pair(c, [a, b], r) as ab:
                    t = c.and_compute(*ab)
                    c.x(q); c.ccx(t, q, z); c.x(q)
                    c.and_erase(*ab, t)
            _linear(r, z)
            return z

        def term_exit(r, m, keep, m2=None):
            nonlocal carry
            q = word[24]
            with pair(c, [a, b], r) as ab:
                t = c.and_compute(*ab)
                if m is not None:
                    c.z(t, m); c.cz(t, q, m)
                if m2 is not None:
                    tl = c.and_compute(t, l)
                    if r == 3 and hasattr(c, "seven_debt"):
                        router.settle_seven(c, tl)
                    c.cx(tl, h)
                    if m is not None:
                        c.z(tl, m); c.cz(tl, q, m)
                    c.z(tl, m2); c.cz(tl, q, m2)
                    c.and_erase(t, l, tl)
                else:
                    if r == 3 and hasattr(c, "seven_debt"):
                        tl = c.and_compute(t, l)
                        router.settle_seven(c, tl)
                        c.cx(tl, h)
                        if m is not None:
                            c.z(tl, m); c.cz(tl, q, m)
                        c.and_erase(t, l, tl)
                    else:
                        c.ccx(t, l, h)
                c.cx(t, l)
                if keep: carry = t
                else: c.and_erase(*ab, t)
            if r == 3 and hasattr(c, "sat_phase"): c.z(h, c.sat_phase)

        def parts(g, D):
            def xor(L):
                v = set()
                for u in L:
                    if u is not None: v.symmetric_difference_update([u])
                return sorted(v)
            ans = []
            for ctl, v in [(None, xor([D[0]])), (l, xor([D[0], D[1]])), (h, xor([D[0], D[2]]))]:
                if v: ans.append((ctl, v))
            ans = [(j, v) for j, v in ans if j is not None] + ([(None, [D[0]])] if D[0] is not None else [])
            return ans

        def apply(t, ops, m=None):
            for ctl, v in ops:
                if ctl is None:
                    for u in v:
                        if m is None: c.cx(u, t)
                        else: c.z(u, m)
                else:
                    for u in v[1:]: c.cx(u, v[0])
                    if m is None: c.ccx(ctl, v[0], t)
                    else: c.cz(ctl, v[0], m)
                    for u in v[1:]: c.cx(u, v[0])

        def mux(j, ops):
            if j in (0, 1, 2, 3, 27, 28, 29, 30, 31, 32): return
            if len(ops) == 1 and ops[0][0] is None and len(ops[0][1]) == 1:
                phase_mid(ops[0][1][0], j); return
            if j == 35:
                for ctl, vs in ops:
                    for v in vs:
                        if ctl is None: c.z(v)
                        else: c.cz(ctl, v)
                return
            if j == 34 and len(ops) == 1:
                ctl, (v,) = ops[0]
                c.zp(ctl, 1 << 61); c.zp(v, 1 << 61)
                c.cx(ctl, v); c.zp(v, -(1 << 61)); c.cx(ctl, v)
                return
            t = c.alloc()[0]; apply(t, ops)
            phase_mid(t, j); m = c.hmr(t); apply(t, ops, m)
            c.free_([t])

        start = len(c.ops); first(False)
        undo = c.mirror(c.ops[start:])
        del c.ops[start:]
        first(True)

        t_router_start = c.toffolis_exp()
        for r in (3, 2, 1, 0):
            if r == 1: switch()
            def select(g, p, J=None):
                idx = g - p
                if idx < 0: idx = g
                if idx < 6: return word[4 * idx + (r & 1)]
                if idx == 6: return J
                return None
            def run_lane():
                for g in range(2):
                    D = [select(g, p) for p in range(4)]
                    mux(4 * g + r, parts(g, D))
                for g in (2, 4):
                    a0, b0, c0, d0 = [select(k, 0) for k in range(g - 2, g + 2)]
                    c.cx(b0, c0)
                    share = c.and_compute(l, c0)
                    c.cx(b0, c0)
                    mux(4 * g + r, [(None, [c0, share]), (h, [a0, c0])])
                    c.cx(h, l)
                    mux(4 * (g + 1) + r, [(None, [d0, share]), (l, [b0, d0])])
                    c.cx(h, l)
                    c.cx(b0, c0)
                    c.and_erase(l, c0, share)
                    c.cx(b0, c0)

            if r == 3:
                # BOTH j=27 and j=31 DELETED -> skip term_enter(3) & emit_term_pair(3) completely (-5.0 T!!)!
                run_lane()
                term_exit(3, m=None, keep=True, m2=None)
            elif r == 2:
                # j=30 deleted, keep j=26 (-1.0 T!)
                J = term_enter(2)
                d4, d5 = select(4, 0), select(5, 0)
                s = c.alloc()[0]
                c.cx(d5, J); c.ccx(l, J, s); c.cx(d5, J)
                c.cx(s, J)
                c.cx(a, d4); c.cx(b, d4); c.ccx(h, d4, J); c.cx(b, d4); c.cx(a, d4)
                phase_mid(J, 26)
                m1 = c.hmr(J); m2 = c.hmr(s); c.free_([J, s])
                _linear(2, J, m1)
                c.cz(l, d5, m1); c.cz(h, d4, m1); c.cz(h, a, m1); c.cz(h, b, m1)
                c.cz(l, d5, m2)
                for w in (b, a): c.cz(l, w, m1); c.cz(l, w, m2)
                run_lane()
                term_exit(2, m1, keep=True, m2=m2)
            elif r == 1:
                # j=29 deleted, keep j=25 (-1.0 T!)
                J = term_enter(1)
                d4, d5 = select(4, 0), select(5, 0)
                s = c.alloc()[0]
                c.cx(d5, J); c.ccx(l, J, s); c.cx(d5, J)
                c.cx(s, J)
                m2 = c.hmr(s); c.free_([s])
                mux(25, [(None, [J]), (h, [J, d4])])
                m1 = c.hmr(J); c.free_([J])
                _linear(1, J, m1)
                c.cz(l, d5, m1); c.cz(l, d5, m2)
                for bit in (m1, m2): c.z(l, bit); c.cz(l, b, bit)
                run_lane()
                term_exit(1, m1, keep=True, m2=m2)
            else:
                # r = 0: j=28 and j=32 deleted, keep j=24 (-2.0 T!)
                d = [select(g, 0) for g in range(6)]
                for i in range(5, 0, -1): c.cswap(l, d[i], d[i - 1])
                phase_mid(d[1], 4)
                for g in range(2, 6):
                    mux(4 * g, [(None, [d[g]]), (h, [d[g], d[g - 2]])])
                J = term_enter(0)
                s = c.alloc()[0]
                c.cx(d[0], J); c.ccx(l, J, s); c.cx(d[0], J)
                c.cx(s, J)
                m2 = c.hmr(s); c.free_([s])
                mux(24, [(None, [J]), (h, [J, d[4]])])
                m1 = c.hmr(J); c.free_([J])
                _linear(0, J, m1)
                for bit in (m2, m1):
                    c.cz(l, d[0], bit)
                    c.z(l, bit); c.cz(l, a, bit); c.cz(l, b, bit)
                for i in range(1, 6): c.cswap(l, d[i], d[i - 1])
                term_exit(0, m1, keep=False, m2=m2)

        c.x(l); c.cx(l, h)
        c.ops.extend(undo)
        t_mid_total = c.toffolis_exp() - t_router_start

        # === NOW AT EXIT OF ROUTER: word[0..24] = plain y, F = (a,b,l,h) = plain binary k, len(c.free) == 2! ===
        t_l6_start = c.toffolis_exp()
        # 1) Cyclic shift word[0..3] left by k mod 4 (5 CSWAPs) -> word[0..3] = W_obs[0..3] on k<=3 (b=0 on k<=1)!
        c.cswap(b, word[0], word[2]); c.cswap(b, word[1], word[3])
        c.cswap(a, word[2], word[3]); c.cswap(a, word[1], word[2]); c.cswap(a, word[0], word[1])
        # 2) Shift word[18..24] by a (6 CSWAPs) -> aligns k=8,9 onto w[19..24] and k=6,7 onto w[21..24]!
        for i in range(23, 17, -1):
            c.cswap(a, word[i], word[i + 1])

        w0, w1 = c.alloc(2)
        dirty_pool = [word[i] for i in range(4, 16)]  # 12 completely untouched dirty wires!

        # Helper to emit one of the 9 outputs:
        # idx 0..7 = A0, B0, A1, B1, A2, B2, A3, B3 (with ang = folded_angs[idx]); idx 8 = zH (ang = 1<<61)!
        v_h = [word[19], word[20], word[21], word[22], word[23], word[24]]
        v_lb = [a, word[21], word[22], word[23], word[24], word[18]]
        v_lnb = [a, word[23], word[24], word[18]]
        v_k23 = [a, word[18]]

        fine_spec = [
            (word[0], "k1"), (word[0], "k1"),
            (word[1], "k1"), (word[1], "k1"),
            (word[2], "k3"), (word[2], "k3"),
            (word[3], "k3"), (word[3], "k3"),
            None,
        ]
        per_out_T = []

        for out_idx in range(9):
            t_o0 = c.toffolis_exp()
            ang = (1 << 61) if out_idx == 8 else l6_info["folded_angs"][out_idx]
            # Collect exact term list: (controls_list, negate_list) where negate_list marks inverted controls!
            # We accumulate all terms into w1 (using w0 as 1 clean temp + dirty_pool), emit ZP(w1, ang),
            # then HMR(w1) and repay every term with emit_mcz_cond (using [w0, w1] clean + dirty_pool)!
            terms = []  # list of (ctrls, negs)

            # Fine term:
            fs = fine_spec[out_idx]
            if fs is not None:
                fw, fkind = fs
                if fkind == "k3":
                    # (1 ^ l ^ h) & fw -> compute on-the-fly via enter_k03!
                    terms.append(("k3_fine", fw))
                else:
                    # (1 ^ l ^ h) & ~b & fw -> 3 controls [m03, ~b, fw]!
                    terms.append(("k1_fine", fw))

            # Regime 1: h == 1
            for mon in regimes["h"][out_idx]:
                cs = [h] + [v_h[j] for j in range(6) if (mon >> j) & 1]
                terms.append(("plain", cs, []))
            # Regime 2: l & b == 1
            for mon in regimes["lb"][out_idx]:
                cs = [l, b] + [v_lb[j] for j in range(6) if (mon >> j) & 1]
                terms.append(("plain", cs, []))
            # Regime 3: l & ~b == 1
            for mon in regimes["lnb"][out_idx]:
                cs = [l, b] + [v_lnb[j] for j in range(4) if (mon >> j) & 1]
                terms.append(("plain", cs, [b]))
            # Regime 4: ~l & ~h & b == 1  (note: (1^l^h) & b!)
            for mon in regimes["k23"][out_idx]:
                cs = [b] + [v_k23[j] for j in range(2) if (mon >> j) & 1]
                terms.append(("k03_mul", cs))

            # Apply all terms onto w1:
            for tm in terms:
                kind = tm[0]
                if kind == "k3_fine":
                    c.cx(h, l); c.x(l)
                    c.ccx(l, tm[1], w1)
                    c.x(l); c.cx(h, l)
                elif kind == "k1_fine":
                    c.cx(h, l); c.x(l); c.x(b)
                    emit_mcx_with_1clean(c, [l, b, tm[1]], w1, w0, dirty_pool)
                    c.x(b); c.x(l); c.cx(h, l)
                elif kind == "k03_mul":
                    c.cx(h, l); c.x(l)
                    emit_mcx_with_1clean(c, [l] + tm[1], w1, w0, dirty_pool)
                    c.x(l); c.cx(h, l)
                else:
                    _, cs, negs = tm
                    for q in negs: c.x(q)
                    emit_mcx_with_1clean(c, cs, w1, w0, dirty_pool)
                    for q in negs: c.x(q)

            # Emit phase on w1 (note w1 is in c.free -> phase_slots!):
            c.zp(w1, ang)
            # HMR(w1) + exact phase repayment!
            m_b = c.hmr(w1)
            for tm in terms:
                kind = tm[0]
                if kind == "k3_fine":
                    c.cx(h, l); c.x(l)
                    c.cz(l, tm[1], m_b)
                    c.x(l); c.cx(h, l)
                elif kind == "k1_fine":
                    c.cx(h, l); c.x(l); c.x(b)
                    emit_mcz_cond(c, [l, b, tm[1]], m_b, [w0, w1], dirty_pool)
                    c.x(b); c.x(l); c.cx(h, l)
                elif kind == "k03_mul":
                    c.cx(h, l); c.x(l)
                    emit_mcz_cond(c, [l] + tm[1], m_b, [w0, w1], dirty_pool)
                    c.x(l); c.cx(h, l)
                else:
                    _, cs, negs = tm
                    for q in negs: c.x(q)
                    emit_mcz_cond(c, cs, m_b, [w0, w1], dirty_pool)
                    for q in negs: c.x(q)
            per_out_T.append((out_idx, len(terms), c.toffolis_exp() - t_o0))

        c.free_([w0, w1])
        # Undo a-shift on word[18..24] and cyclic shift on word[0..3]!
        for i in range(18, 24):
            c.cswap(a, word[i], word[i + 1])
        c.cswap(a, word[0], word[1]); c.cswap(a, word[1], word[2]); c.cswap(a, word[2], word[3])
        c.cswap(b, word[1], word[3]); c.cswap(b, word[0], word[2])
        t_l6_total = c.toffolis_exp() - t_l6_start
        c.l6_breakdown = {
            "mid_router_T": t_mid_total,
            "l6_2wire_encoder_T": t_l6_total,
            "per_output_T": per_out_T,
        }

    orig_route = router.route
    orig_mainstage = build.mainstage
    bm_src = (ADAPT1_DIR / "bm.py").read_text(encoding="utf-8")
    old_j0 = """    start=len(c.ops)
    a=reg[2]
    taps=[F[i] for i in (0, 1)]
    c.xor(a,ONE,*taps)
    c.zp(a,coeff['angles'][0])
    c.xor(a,ONE,*taps)
    c.install(start,lambda:None)"""
    assert old_j0 in bm_src
    bm_src_no_j0 = bm_src.replace(old_j0, "    pass  # j=0 folded into L=6", 1)
    exec(compile(bm_src_no_j0, "<patched_bm_l6>", "exec"), bm.__dict__)
    build.mainstage = bm.mainstage
    router.route = custom_route_l6
    try:
        coeff = angles.fit()
        c, data = build.make(coeff, "root")
    finally:
        router.route = orig_route
        build.mainstage = orig_mainstage
        exec(compile(bm_src, "<orig_bm>", "exec"), bm.__dict__)
    return c, data, l6_info


def main():
    t0 = time.time()
    xs = np.unique(np.concatenate([
        np.arange(1, 513, dtype=np.int64),
        np.linspace(513, 3133452, 1536, dtype=np.int64),
    ]))
    N = len(xs)

    # === TEST 1: UNCONSTRAINED-ANCILLA REAL-GATE L=6 (R=31, A_infl_k1133) ===
    print("=== TEST 1: UNCONSTRAINED-ANCILLA REAL-GATE L=6 (R=31, Cascaded 3+3, A_infl_k1133) ===")
    l6_infl = load_l6_angles("A_infl_k1133")
    coeff = angles.fit()
    c_base = Tape(36); c_base.free = [34, 35]
    router.route(c_base, [25, 26, 27, 28], list(range(25)), coeff)
    base_router_T = c_base.toffolis_exp()

    c_unc = Tape(60); c_unc.free = list(range(29, 60))
    route_l6_unconstrained(c_unc, [25, 26, 27, 28], list(range(25)), l6_infl)
    unc_router_T = c_unc.toffolis_exp()
    unc_delta_T = unc_router_T - base_router_T
    k_w, _, _, _, y_w, _ = oracle.words(xs, "root")
    exp_infl_router = expected_l6_phase(xs, l6_infl, inflight_f0=True, include_top_ge33=False)
    for seed in range(8):
        s = K.Sim(N, 60, seed=8000 + seed)
        s.set_word(list(range(25)), y_w)
        s.set_word([25, 26, 27, 28], k_w)
        q0 = s.q.copy()
        s.run(c_unc.ops)
        assert np.array_equal(q0, s.q), f"Unconstrained L6 restoration FAILED at seed={seed}"
        phi = (s.ang.astype(np.uint64) + (s.sign.astype(np.uint64) << np.uint64(63))) & np.uint64(MASK64)
        mis = int(np.sum(((phi - exp_infl_router).view(np.int64)) != 0))
        assert mis == 0, f"Unconstrained L6 phase mismatch at seed={seed}: {mis}"
    unc_net_teq = l6_infl["gross"] - unc_delta_T
    print(f"  adapt1 router_T = {base_router_T:.3f} T")
    print(f"  L6 unconstrained router_T = {unc_router_T:.3f} T (delta = {unc_delta_T:+.3f} T, peak_live = {c_unc.peak} wires)")
    print(f"  L6 gross = +{l6_infl['gross']:.4f} T -> NET Toffoli-eq = {unc_net_teq:+.4f} T")
    print(f"  K.Sim 8/8 seeds x {N} inputs: 0 mismatches, 100% restored!")

    # === TEST 2: STRICT Q=36 (len(c.free) == 2) REAL-GATE L=6 (R=31, A_obs_k1133) FULL ORACLE ===
    print("\n=== TEST 2: STRICT Q=36 (len(c.free) == 2) REAL-GATE L=6 (R=31, A_obs_k1133) FULL ORACLE ===")
    c36, data36, l6_obs = build_l6_q36_full("A_obs_k1133")
    print(f"  Pre-affine est_T = {data36['estimate']:.3f} (vs adapt1 1464.250 -> delta = {data36['estimate'] - 1464.250:+.3f} T)")
    print(f"  END ledger = {data36['endpoint']}")
    print(f"  L6 breakdown: mid_router={c36.l6_breakdown['mid_router_T']:.3f} T (vs 104.0 -> -9.0 T deleted!), "
          f"l6_2wire_enc={c36.l6_breakdown['l6_2wire_encoder_T']:.3f} T")
    for oi, nt, ot in c36.l6_breakdown["per_output_T"]:
        nm = ["A0", "B0", "A1", "B1", "A2", "B2", "A3", "B3", "zH"][oi]
        print(f"    out {nm}: {nt:2d} terms, {ot:6.2f} T")

    exp_obs = expected_l6_phase(xs, l6_obs, inflight_f0=False, include_top_ge33=True)
    for seed in range(8):
        s = K.Sim(N, 36, seed=8100 + seed)
        s.set_word(list(range(22)), xs)
        q0 = s.q.copy()
        s.run(c36.ops)
        assert np.array_equal(q0, s.q), f"Q36 L6 restoration FAILED at seed={seed}"
        assert int(np.sum(s.q[22:])) == 0
        phi = (s.ang.astype(np.uint64) + (s.sign.astype(np.uint64) << np.uint64(63))) & np.uint64(MASK64)
        mis = int(np.sum(((phi - exp_obs).view(np.int64)) != 0))
        if seed < 2 or mis > 0:
            print(f"  seed={seed}: x_restored=True, scratch_clean=True, exact_64bit_mismatches={mis}")
        assert mis == 0, f"Q36 L6 phase mismatch at seed={seed}: {mis}"
    print(f"  ALL 8/8 RANDOM HMR SEEDS PASSED BIT-EXACT (0/{8*N} mismatches)!")

    kmx = K.kmx_text(c36, list(range(22)))
    lines = kmx.splitlines()
    while True:
        a_l = build.simplify(lines)
        if len(a_l) == len(lines): break
        lines = a_l
    import affine_erase, clifford
    hits = affine_erase.find(lines)
    lines = affine_erase.rewrite(lines, hits)
    lines, quad_info = clifford.reduce_circuit(lines)

    kmx_path = NEON_DIR / "_tmp_q36_r31.kmx"
    kmb_path = NEON_DIR / "_tmp_q36_r31.kmb"
    kmx_text = "\n".join(lines) + "\n"
    kmx_path.write_text(kmx_text, encoding="ascii", newline="\n")
    kmb_bytes = binary.encode(kmx_text)
    kmb_path.write_bytes(kmb_bytes)

    ac = audit_cost.count(kmx_path)
    r = ac["phases"]["arbitrary"]
    assert r == 31 and ac["phases"]["direct_t"] == 2
    eps = math.pi * l6_obs["min_margin"] / (2**64) / r
    rot_eq = r * (0.56 * math.log2(1 / eps) + 5.3) / 4.0
    score36 = 36 * (ac["expected"] + rot_eq + ac["phases"]["direct_t"] / 4.0)
    print(f"\n  UNMODIFIED audit_cost: expected_T={ac['expected']:.3f}, R={r}, T={ac['phases']['direct_t']}")
    print(f"  Q36 R31 analytical score = {score36:.4f} (vs adapt1 60985.2128 -> delta = {score36 - 60985.2128:+.4f})")

    out = {
        "experiment": "exp13e_l6_real_q36_r31",
        "unconstrained_q60": {
            "key": "A_infl_k1133",
            "min_margin": l6_infl["min_margin"],
            "gross_rot_saving_T": l6_infl["gross"],
            "adapt1_router_T": base_router_T,
            "l6_unconstrained_router_T": unc_router_T,
            "router_overhead_T": unc_delta_T,
            "net_toffoli_eq_saving_T": unc_net_teq,
            "peak_wires": c_unc.peak,
            "ksim_seeds": 8,
            "ksim_mismatches": 0,
        },
        "strict_q36_2wire": {
            "key": "A_obs_k1133",
            "min_margin": l6_obs["min_margin"],
            "gross_rot_saving_T": l6_obs["gross"],
            "pre_affine_est_T": data36["estimate"],
            "end_ledger": data36["endpoint"],
            "l6_breakdown": c36.l6_breakdown,
            "affine_rewrites": len(hits),
            "audit_cost": ac,
            "analytical_score_q36": score36,
            "score_delta_vs_adapt1": score36 - 60985.2128,
            "kmx_sha256": hashlib.sha256(kmx_path.read_bytes()).hexdigest(),
            "kmb_sha256": hashlib.sha256(kmb_bytes).hexdigest(),
            "ksim_seeds": 8,
            "ksim_mismatches": 0,
        },
        "seconds": time.time() - t0,
    }
    (NEON_DIR / "exp13e_l6_real_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved exp13e_l6_real_results.json in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
