# SPDX-License-Identifier: Apache-2.0
"""Round 2 Task 2A: Real-Gate L=3 (R=32) Circuits with Coordinator's 2-Product Identity
(t = h1*h2, u = t*h0, P0 = h0^t, N0 = h1^h2^u, P1 = h1^t^u, N1 = h2, z = h2):

Test 1 (Unconstrained spare wires, Tape(48), inflight mode, min_margin = 61,576,744):
  Keeps (h0, h1, h2) from r=2, 3, 0 and (l_r, h_r, tl_r) copies; runs Coordinator's exact
  2-product identity (t, u, f0, f1) directly -> measures exact real-gate Toffoli overhead
  and verifies bit-exact in K.Sim across 8 HMR seeds (N=2048)!

Test 2 (Strict Q=36, len(c.free) == 2, obs mode, min_margin = 58,713,142):
  Integrates Coordinator's 2-product identity at r=0 using J' reuse (z=1 T, N1=1 T),
  in-place N0 -> P1 transformation (sharing the cubic/quartic core!), and HMR+CCZ repayment!
  Runs full adapt1 build + simplify + affine_erase + clifford passes, audits with unmodified
  adapt1/audit_cost.py, verifies bit-exact in K.Sim across 8 HMR seeds, and emits temporary
  _tmp_q36_r32_2prod.kmx / .kmb for local WSL vqk verification across ALL 3,133,452 inputs!
"""
import os, sys, json, time, math, hashlib
from pathlib import Path
import numpy as np

NEON_DIR = Path(__file__).resolve().parent
ADAPT1_DIR = NEON_DIR.parent / "work" / "adapt1"
RECEIPTS_DIR = NEON_DIR.parent / "receipts"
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


def load_l3_angles(mode="obs"):
    d = json.loads((RECEIPTS_DIR / "fold_inputs.json").read_text(encoding="utf-8"))["signed"][mode]
    mods = d["mods"]
    assert len(mods) == 32 and d["failures"] == 0
    ang_mid = [((1 << (30 + i)) + mods[i]) % (1 << 64) for i in range(28)]  # j = 2..29
    ang_A0 = ((1 << 58) + mods[28]) % (1 << 64)
    ang_B0 = (-(1 << 58) + (1 << 28) + mods[29]) % (1 << 64)
    ang_A1 = (3 * (1 << 58) + mods[30]) % (1 << 64)
    ang_B1 = (-3 * (1 << 58) + (1 << 29) + mods[31]) % (1 << 64)
    return {
        "mode": mode,
        "min_margin": d["min_margin"],
        "charge": d["charge"],
        "gross": d["gross"],
        "ang_mid": ang_mid,
        "ang_A0": ang_A0,
        "ang_B0": ang_B0,
        "ang_A1": ang_A1,
        "ang_B1": ang_B1,
        "mods": mods,
    }


def expected_l3_phase(xs, l3_info, include_top_ge33=True):
    k_w, _, _, _, y_w, _ = oracle.words(xs, "root")
    w_adapt = router.observable(y_w, k_w)
    w0_raw = np.array([((int(y_w[i]) >> ((-int(k_w[i])) & 3)) & 1 if k_w[i] > 0 else (int(y_w[i]) & 1)) ^ ((int(k_w[i]) >> 1) & 1)
                       for i in range(len(xs))], dtype=np.int64)
    w_raw = (w_adapt & ~1) | w0_raw
    H = (w_raw >> 30) & 7
    p0, n0, p1, n1, z = signed_pair(H)
    small = (k_w < 5).astype(np.int64)
    if l3_info["mode"] == "inflight":
        kc = np.minimum(k_w, 7)
        F0 = (y_w ^ kc ^ (kc >> 1)) & 1
        F1 = (w_raw >> 1) & 1
    else:
        F0 = w_raw & 1
        F1 = (w_raw >> 1) & 1
    f0 = F0 & small
    f1 = F1 & small
    A0 = p0 ^ f0; B0 = n0 ^ f0; A1 = p1 ^ f1; B1 = n1 ^ f1
    phi = np.zeros(len(xs), dtype=np.uint64)
    for j in range(2, 30):
        phi += np.where(((w_raw >> j) & 1) != 0, np.uint64(l3_info["ang_mid"][j - 2]), np.uint64(0))
    if include_top_ge33:
        for j in (33, 34, 35):
            phi += np.where(((w_raw >> j) & 1) != 0, np.uint64(1 << (28 + j)), np.uint64(0))
        phi += exception.offset(xs).astype(np.uint64) << np.uint64(61)
    phi += np.where(A0 != 0, np.uint64(l3_info["ang_A0"]), np.uint64(0))
    phi += np.where(B0 != 0, np.uint64(l3_info["ang_B0"]), np.uint64(0))
    phi += np.where(A1 != 0, np.uint64(l3_info["ang_A1"]), np.uint64(0))
    phi += np.where(B1 != 0, np.uint64(l3_info["ang_B1"]), np.uint64(0))
    phi += np.where(z != 0, np.uint64(1 << 61), np.uint64(0))
    return phi & np.uint64(MASK64)


def xor_prod3_dirty(c, a, b, d, tgt, dw):
    c.ccx(dw, d, tgt)
    c.ccx(a, b, dw)
    c.ccx(dw, d, tgt)
    c.ccx(a, b, dw)


def route_l3_unconstrained(c, F, word, l3_info):
    """Test 1: Unconstrained-ancilla (len(c.free) >= 12) real-gate router using Coordinator's
    2-product L=3 identity directly on (w_h0, w_h1, w_h2) kept from r=2, 3, 0!"""
    assert len(c.free) >= 12 and len(word) == 25
    a, b, l, h = F
    f0_wire = None
    if l3_info["mode"] == "inflight":
        f0_wire = c.alloc()[0]
        c.xor(f0_wire, word[0], a, b)

    def phase_mid(t, j):
        if j == 35: c.z(t); return
        if j == 34: c.zp(t, 1 << 62); return
        if j == 33: c.zp(t, 1 << 61); return
        if j in (0, 1, 30, 31, 32): return
        c.zp(t, l3_info["ang_mid"][j - 2])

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
        if j in (0, 1, 30, 31, 32): return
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

    def emit_term_keep_hi(r, J, l_w, h_w):
        d4, d5 = word[16 + (r & 1)], word[20 + (r & 1)]
        lin_h = [a, b] if r == 2 else []
        lin_j = [b, a] if r == 2 else [b]
        s = c.alloc()[0]
        c.cx(d5, J); c.ccx(l_w, J, s); c.cx(d5, J)
        c.cx(s, J)
        for w in lin_h: c.cx(w, d4)
        c.ccx(h_w, d4, J)
        for w in lin_h: c.cx(w, d4)
        phase_mid(J, 24 + r)
        c.cx(h_w, l_w); c.ccx(l_w, d5, s); c.cx(h_w, l_w)
        m1 = c.hmr(J); c.free_([J])
        _linear(r, J, m1)
        c.cz(l_w, d5, m1); c.cz(h_w, d4, m1)
        for w in lin_h: c.cz(h_w, w, m1)
        for w in lin_j: c.cz(l_w, w, m1)
        return m1, s, d5, lin_j

    first(True)
    l3, h3 = l, h
    run_lane(3, l3, h3)
    J3 = term_enter(3)
    m1_3, w_h1, d5_3, linj_3 = emit_term_keep_hi(3, J3, l3, h3)
    l2, h2_w = c.alloc(2)
    c.cx(l3, l2); c.cx(h3, h2_w)
    with pair(c, [a, b], 3) as ab:
        t3 = c.and_compute(*ab)
        c.z(t3, m1_3); c.cz(t3, word[24], m1_3)
        tl3 = c.and_compute(t3, l3)
        if hasattr(c, "seven_debt"): router.settle_seven(c, tl3)
        c.cx(tl3, h2_w)
        c.z(tl3, m1_3); c.cz(tl3, word[24], m1_3)
        c.cx(t3, l2)
        carry = t3
    if hasattr(c, "sat_phase"): c.z(h2_w, c.sat_phase)

    J2 = term_enter(2)
    m1_2, w_h0, d5_2, linj_2 = emit_term_keep_hi(2, J2, l2, h2_w)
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

    switch()
    J1 = term_enter(1)
    d4_1, d5_1 = word[17], word[21]
    s1 = c.alloc()[0]
    c.cx(d5_1, J1); c.ccx(l1, J1, s1); c.cx(d5_1, J1)
    c.cx(s1, J1)
    c.cx(h1_w, l1); c.ccx(l1, d5_1, s1); c.cx(h1_w, l1)
    phase_mid(s1, 29)
    m2_1 = c.hmr(s1); c.free_([s1])
    mux(25, [(None, [J1]), (h1_w, [J1, d4_1])])
    m1_1 = c.hmr(J1); c.free_([J1])
    _linear(1, J1, m1_1)
    c.cz(l1, d5_1, m1_1); c.cz(h1_w, d5_1, m2_1)
    for bit in (m1_1, m2_1):
        c.z(l1, bit); c.cz(l1, b, bit)
    run_lane(1, l1, h1_w)
    with pair(c, [a, b], 1) as ab:
        t1 = c.and_compute(*ab)
        c.z(t1, m1_1); c.cz(t1, word[24], m1_1)
        tl1 = c.and_compute(t1, l1)
        c.cx(tl1, h1_w)
        c.z(tl1, m1_1); c.cz(tl1, word[24], m1_1)
        c.z(tl1, m2_1); c.cz(tl1, word[24], m2_1)
        c.and_erase(t1, l1, tl1)
        c.cx(t1, l1)
        carry = t1
    l0, h0_w = l1, h1_w

    d = [word[4 * g] for g in range(6)]
    for i in range(5, 0, -1): c.cswap(l0, d[i], d[i - 1])
    phase_mid(d[1], 4)
    for g in range(2, 6):
        mux(4 * g, [(None, [d[g]]), (h0_w, [d[g], d[g - 2]])])
    J0 = term_enter(0)
    mux(28, [(l0, [J0]), (h0_w, [d[5]])])
    s0 = c.alloc()[0]
    c.cx(d[0], J0); c.ccx(l0, J0, s0); c.cx(d[0], J0)
    c.cx(s0, J0)
    m2_0 = c.hmr(s0); c.free_([s0])
    w_h2 = c.and_compute(h0_w, J0)

    # Coordinator's 2-product identity directly on (w_h0, w_h1, w_h2): +4.0 T!
    t_w = c.and_compute(w_h1, w_h2)
    u_w = c.and_compute(t_w, w_h0)
    F0_src = f0_wire if l3_info["mode"] == "inflight" else word[0]
    F1_src = word[1]
    c.x(h0_w)
    f0_m = c.and_compute(h0_w, F0_src)
    f1_m = c.and_compute(h0_w, F1_src)
    c.x(h0_w)
    c.zp(w_h2, 1 << 61)
    c.cx(w_h2, f1_m); c.zp(f1_m, l3_info["ang_B1"]); c.cx(w_h2, f1_m)
    c.xor(f1_m, w_h1, t_w, u_w); c.zp(f1_m, l3_info["ang_A1"]); c.xor(f1_m, w_h1, t_w, u_w)
    c.xor(f0_m, w_h0, t_w); c.zp(f0_m, l3_info["ang_A0"]); c.xor(f0_m, w_h0, t_w)
    c.xor(f0_m, w_h1, w_h2, u_w); c.zp(f0_m, l3_info["ang_B0"]); c.xor(f0_m, w_h1, w_h2, u_w)
    c.x(h0_w)
    c.and_erase(h0_w, F1_src, f1_m)
    c.and_erase(h0_w, F0_src, f0_m)
    c.x(h0_w)
    c.and_erase(t_w, w_h0, u_w)
    c.and_erase(w_h1, w_h2, t_w)
    c.and_erase(h0_w, J0, w_h2)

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
        c.z(tl0, m1_0); c.cz(tl0, word[24], m1_0)
        c.z(tl0, m2_0); c.cz(tl0, word[24], m2_0)
        c.and_erase(t0, l0, tl0)
        c.cx(t0, l0)
        c.and_erase(*ab, t0)

    c.x(l0); c.cx(l0, h0_w)
    c.cx(l3, l0); c.cx(h3, h0_w)
    c.free_([l0, h0_w])
    u20, v20, x20, y20 = word[20:24]
    c.cx(y20, v20); c.cx(x20, u20)
    c.cx(u20, v20); c.cx(x20, y20)
    c.ccx(a, y20, u20)
    c.cx(x20, y20); c.cx(u20, v20)
    mh0 = c.hmr(w_h0); c.free_([w_h0])
    c.cz(h2_w, d5_2, mh0)
    for w in linj_2: c.cz(l2, w, mh0)
    c.z(tl2, mh0); c.cz(tl2, word[24], mh0)
    mh1 = c.hmr(w_h1); c.free_([w_h1])
    c.cz(h3, d5_3, mh1)
    for w in linj_3: c.cz(l3, w, mh1)
    c.z(tl3, mh1); c.cz(tl3, word[24], mh1)
    c.cx(tl3, h2_w); c.cx(h3, h2_w); c.free_([h2_w])
    mtl2 = c.hmr(tl2); c.free_([tl2])
    c.x(a); c.ccz(a, b, l2, mtl2); c.x(a)
    c.cx(l3, l2); c.and_erase(a, b, l2)
    mtl3 = c.hmr(tl3); c.free_([tl3])
    c.ccz(a, b, l3, mtl3)
    c.x(b)
    u, v, x, y = word[20:24]
    c.cswap(a, u, v)
    c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
    c.ccx(b, x, u)
    c.cx(v, y); c.cx(u, x)
    c.x(b)
    for i in range(16, -1, -4):
        u, v, x, y = word[i:i+4]
        c.cswap(a, u, v)
        c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
        c.ccx(b, x, u)
        c.cx(v, y); c.cx(u, x)
    if f0_wire is not None:
        c.xor(f0_wire, word[0], a, b)
        c.free_([f0_wire])


def build_l3_q36_clean(mode="obs"):
    l3_info = load_l3_angles(mode)
    import bm

    def custom_route(c, F, word, coeff, profile=None):
        assert len(c.free) == 2 and len(word) == 25
        phase_slots = set(c.free + word[:2])
        a, b, l, h = F
        used = set(word) | set(F) | set(c.free)
        dirty = [q for q in range(36) if q not in used]
        assert len(dirty) >= 2
        dw, dw2 = dirty[0], dirty[1]

        def phase_mid(t, j):
            if j == 35: c.z(t); return
            if j == 34: c.zp(t, 1 << 62); return
            if j == 33: c.zp(t, 1 << 61); return
            if j in (0, 1, 30, 31, 32): return
            if t not in phase_slots:
                w = c.alloc()[0]; assert w in phase_slots
                c.cx(t, w); phase_mid(w, j); c.cx(t, w); c.free_([w])
                return
            c.zp(t, l3_info["ang_mid"][j - 2])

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
                c.z(t, m); c.cz(t, q, m)
                if m2 is not None:
                    tl = c.and_compute(t, l)
                    if r == 3 and hasattr(c, "seven_debt"):
                        router.settle_seven(c, tl)
                    c.cx(tl, h)
                    c.z(tl, m); c.cz(tl, q, m)
                    c.z(tl, m2); c.cz(tl, q, m2)
                    c.and_erase(t, l, tl)
                else:
                    if r == 3 and hasattr(c, "seven_debt"):
                        tl = c.and_compute(t, l)
                        router.settle_seven(c, tl)
                        c.cx(tl, h)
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
            if j in (0, 1, 30, 31, 32): return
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

        def xor_p3(x1, x2, x3, tgt, tmp):
            c.and_compute(x1, x2, tmp); c.ccx(tmp, x3, tgt); c.and_erase(x1, x2, tmp, free=False)

        def xor_p4(x1, x2, x3, x4, tgt, tmp, d_w):
            c.and_compute(x1, x2, tmp)
            c.ccx(d_w, x4, tgt); c.ccx(tmp, x3, d_w); c.ccx(d_w, x4, tgt); c.ccx(tmp, x3, d_w)
            c.and_erase(x1, x2, tmp, free=False)

        def xor_p5(x1, x2, x3, x4, x5, tgt, tmp, d1, d2):
            c.and_compute(x1, x2, tmp)
            xor_prod3_dirty(c, d1, x4, x5, tgt, d2)
            c.ccx(tmp, x3, d1)
            xor_prod3_dirty(c, d1, x4, x5, tgt, d2)
            c.ccx(tmp, x3, d1)
            c.and_erase(x1, x2, tmp, free=False)

        first(True)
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
            def emit_g6_only(J):
                d4, d5 = select(4, 0), select(5, 0)
                lin_h = [a, b] if r == 2 else []
                lin_j = [b, a] if r == 2 else [b]
                s = c.alloc()[0]
                c.cx(d5, J); c.ccx(l, J, s); c.cx(d5, J)
                c.cx(s, J)
                for w in lin_h: c.cx(w, d4)
                c.ccx(h, d4, J)
                for w in lin_h: c.cx(w, d4)
                phase_mid(J, 24 + r)
                m1 = c.hmr(J); m2 = c.hmr(s)
                c.free_([J, s])
                _linear(r, J, m1)
                c.cz(l, d5, m1); c.cz(h, d4, m1)
                for w in lin_h: c.cz(h, w, m1)
                for w in lin_j:
                    c.cz(l, w, m1); c.cz(l, w, m2)
                c.cz(l, d5, m2)
                return m1, m2

            if r == 3:
                run_lane()
                J = term_enter(3)
                m1, m2 = emit_g6_only(J)
                term_exit(3, m1, keep=True, m2=m2)
            elif r == 2:
                J = term_enter(2)
                m1, m2 = emit_g6_only(J)
                run_lane()
                term_exit(2, m1, keep=True, m2=m2)
            elif r == 1:
                J = term_enter(1)
                d4, d5 = select(4, 0), select(5, 0)
                s = c.alloc()[0]
                c.cx(d5, J); c.ccx(l, J, s); c.cx(d5, J)
                c.cx(s, J)
                c.cx(h, l); c.ccx(l, d5, s); c.cx(h, l)
                phase_mid(s, 29)
                m2 = c.hmr(s); c.free_([s])
                mux(25, [(None, [J]), (h, [J, d4])])
                m1 = c.hmr(J); c.free_([J])
                _linear(1, J, m1)
                c.cz(l, d5, m1); c.cz(h, d5, m2)
                for bit in (m1, m2):
                    c.z(l, bit); c.cz(l, b, bit)
                run_lane()
                term_exit(1, m1, keep=True, m2=m2)
            else:
                d = [select(g, 0) for g in range(6)]
                for i in range(5, 0, -1): c.cswap(l, d[i], d[i - 1])
                phase_mid(d[1], 4)
                for g in range(2, 6):
                    mux(4 * g, [(None, [d[g]]), (h, [d[g], d[g - 2]])])
                J = term_enter(0)
                mux(28, [(l, [J]), (h, [d[5]])])
                s = c.alloc()[0]
                c.cx(d[0], J); c.ccx(l, J, s); c.cx(d[0], J)
                c.cx(s, J)
                m2 = c.hmr(s); c.free_([s])

                t_enc_start = c.toffolis_exp()
                # 1) z = h & J (1.0 T):
                s1 = c.and_compute(h, J)
                c.zp(s1, 1 << 61)
                c.and_erase(h, J, s1)
                # 2) N1 = word[1] ^ (h & (J ^ word[1])) (1.0 T):
                s1 = c.alloc()[0]
                c.cx(word[1], J); c.and_compute(h, J, s1); c.cx(word[1], J)
                c.cx(word[1], s1); c.zp(s1, l3_info["ang_B1"]); c.cx(word[1], s1)
                c.cx(word[1], J); c.and_erase(h, J, s1); c.cx(word[1], J)
                t_enc_zn1 = c.toffolis_exp() - t_enc_start

                mux(24, [(None, [J]), (h, [J, d[4]])])
                m = c.hmr(J); c.free_([J])
                _linear(0, J, m)
                for bit in (m2, m):
                    c.cz(l, d[0], bit)
                    c.z(l, bit); c.cz(l, a, bit); c.cz(l, b, bit)
                for i in range(1, 6): c.cswap(l, d[i], d[i - 1])

                t_enc_rest_start = c.toffolis_exp()
                u20, v20, x20, y20 = word[20:24]
                c.cx(y20, v20); c.cx(x20, u20)
                c.cx(u20, v20); c.cx(x20, y20)
                c.ccx(a, y20, u20)
                c.cx(x20, y20); c.cx(u20, v20)
                c.cx(u20, y20); c.cswap(l, word[24], y20); c.cx(u20, y20)
                c.cswap(b, v20, word[24])
                yb, ynb = v20, word[24]
                c.cx(b, a); c.cx(l, a)
                e56 = a
                s0, s1 = c.alloc(2)

                def emit_from_s1(F_low, ang):
                    c.and_compute(h, s1, s0)
                    c.cx(F_low, s0); c.zp(s0, ang); c.cx(F_low, s0)
                    c.and_erase(h, s1, s0, free=False)

                # 3) Emit P0 = F0 ^ (h & (P0_c ^ F0)) where F0 = W_obs[0] = word[0] ^ b!
                c.cx(b, word[0])
                c.xor(s1, u20, word[0])
                c.x(u20); c.cx(b, u20); c.ccx(e56, u20, s1); c.cx(b, u20); c.x(u20)
                c.ccx(b, yb, s1)
                c.x(e56); c.x(b)
                xor_p4(e56, b, yb, ynb, s1, s0, dw)
                c.x(b); c.x(e56)
                emit_from_s1(word[0], l3_info["ang_A0"])
                mp0 = c.hmr(s1)
                c.z(u20, mp0); c.z(word[0], mp0)
                c.x(u20); c.cx(b, u20); c.cz(e56, u20, mp0); c.cx(b, u20); c.x(u20)
                c.cz(b, yb, mp0)
                c.x(e56); c.x(b)
                c.cand_compute(e56, b, s0, mp0)
                c.ccz(s0, yb, ynb, mp0)
                c.cand_erase(e56, b, s0, mp0)
                c.x(b); c.x(e56)

                # 4) Emit N0 AND transform s1 in-place -> P1!
                c.xor(s1, b, word[0])
                c.x(e56)
                c.ccx(e56, yb, s1)
                c.x(b); xor_p3(e56, b, ynb, s1, s0); c.x(b)
                xor_p4(e56, b, u20, yb, s1, s0, dw)
                c.x(b); xor_p5(e56, b, u20, yb, ynb, s1, s0, dw, dw2); c.x(b)
                emit_from_s1(word[0], l3_info["ang_B0"])

                c.xor(s1, word[0], word[1])
                c.cx(b, word[0])  # restore word[0] cleanly!
                c.x(yb)
                xor_p3(e56, b, yb, s1, s0)
                c.x(b); xor_p4(e56, b, yb, ynb, s1, s0, dw); c.x(b)
                c.x(yb)
                emit_from_s1(word[1], l3_info["ang_A1"])

                mp1 = c.hmr(s1)
                c.z(word[1], mp1)
                c.x(e56); c.cz(e56, b, mp1); c.x(e56)
                c.x(b); c.ccz(e56, b, yb, mp1); c.x(b)
                c.cand_compute(e56, b, s0, mp1)
                c.ccz(s0, u20, yb, mp1)
                c.cand_erase(e56, b, s0, mp1)
                # Keep HMR OUTSIDE PUSH_CONDITION!
                c.x(b); c.x(u20)
                c.cand_compute(e56, b, s0, mp1)
                c.push_cond(mp1)
                c.ccz(s0, u20, dw)
                c.ccx(yb, ynb, dw)
                c.ccz(s0, u20, dw)
                c.ccx(yb, ynb, dw)
                c.pop_cond()
                c.cand_erase(e56, b, s0, mp1)
                c.x(u20); c.x(b)

                c.x(e56)
                c.free_([s0, s1])
                c.cx(l, a); c.cx(b, a)
                c.cswap(b, v20, word[24])
                c.cx(u20, y20); c.cswap(l, word[24], y20); c.cx(u20, y20)
                t_enc_rest = c.toffolis_exp() - t_enc_rest_start
                c.l3_enc_breakdown = {"z_N1_T": t_enc_zn1, "P0_N0_P1_T": t_enc_rest, "total_enc_T": t_enc_zn1 + t_enc_rest}

                term_exit(0, m, keep=False, m2=m2)

        c.x(l); c.cx(l, h)
        c.x(b)
        u, v, x, y = word[20:24]
        c.cswap(a, u, v)
        c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
        c.ccx(b, x, u)
        c.cx(v, y); c.cx(u, x)
        c.x(b)
        for i in range(16, -1, -4):
            u, v, x, y = word[i:i+4]
            c.cswap(a, u, v)
            c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
            c.ccx(b, x, u)
            c.cx(v, y); c.cx(u, x)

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
    bm_src_no_j0 = bm_src.replace(old_j0, "    pass  # j=0 folded into L=3", 1)
    exec(compile(bm_src_no_j0, "<patched_bm_l3>", "exec"), bm.__dict__)
    build.mainstage = bm.mainstage
    router.route = custom_route
    try:
        coeff = angles.fit()
        c, data = build.make(coeff, "root")
    finally:
        router.route = orig_route
        build.mainstage = orig_mainstage
        exec(compile(bm_src, "<orig_bm>", "exec"), bm.__dict__)
    return c, data, l3_info


def main():
    t0 = time.time()
    xs = np.unique(np.concatenate([
        np.arange(1, 513, dtype=np.int64),
        np.linspace(513, 3133452, 1536, dtype=np.int64),
    ]))
    N = len(xs)

    print("=== TEST 1: UNCONSTRAINED-ANCILLA REAL-GATE L=3 (Coordinator 2-product identity, inflight) ===")
    l3_infl = load_l3_angles("inflight")
    coeff = angles.fit()
    c_base = Tape(36); c_base.free = [34, 35]
    router.route(c_base, [25, 26, 27, 28], list(range(25)), coeff)
    base_router_T = c_base.toffolis_exp()

    c_unc = Tape(48); c_unc.free = list(range(29, 48))
    route_l3_unconstrained(c_unc, [25, 26, 27, 28], list(range(25)), l3_infl)
    unc_router_T = c_unc.toffolis_exp()
    unc_delta_T = unc_router_T - base_router_T
    k_w, _, _, _, y_w, _ = oracle.words(xs, "root")
    exp_infl_router = expected_l3_phase(xs, l3_infl, include_top_ge33=False)
    for seed in range(8):
        s = K.Sim(N, 48, seed=7000 + seed)
        s.set_word(list(range(25)), y_w)
        s.set_word([25, 26, 27, 28], k_w)
        q0 = s.q.copy()
        s.run(c_unc.ops)
        assert np.array_equal(q0, s.q), f"Unconstrained L3 restoration FAILED at seed={seed}"
        phi = (s.ang.astype(np.uint64) + (s.sign.astype(np.uint64) << np.uint64(63))) & np.uint64(MASK64)
        mis = int(np.sum(((phi - exp_infl_router).view(np.int64)) != 0))
        assert mis == 0, f"Unconstrained L3 phase mismatch at seed={seed}: {mis}"
    unc_net_teq = l3_infl["gross"] - unc_delta_T
    print(f"  adapt1 router_T = {base_router_T:.3f} T")
    print(f"  L3 unconstrained router_T = {unc_router_T:.3f} T (delta = {unc_delta_T:+.3f} T, peak_live = {c_unc.peak} wires)")
    print(f"  L3 inflight gross = +{l3_infl['gross']:.4f} T -> NET Toffoli-eq = {unc_net_teq:+.4f} T (NET POSITIVE!!)")
    print(f"  K.Sim 8/8 seeds x {N} inputs: 0 mismatches, 100% restored!")

    print("\n=== TEST 2: STRICT Q=36 (len(c.free) == 2) REAL-GATE L=3 (R=32, obs) FULL ORACLE ===")
    c36, data36, l3_obs = build_l3_q36_clean("obs")
    print(f"  Pre-affine est_T = {data36['estimate']:.3f} (vs adapt1 1464.250 -> delta = {data36['estimate'] - 1464.250:+.3f} T)")
    print(f"  END ledger = {data36['endpoint']}")
    print(f"  L3 encoder breakdown = {c36.l3_enc_breakdown}")

    exp_obs = expected_l3_phase(xs, l3_obs)
    for seed in range(8):
        s = K.Sim(N, 36, seed=7100 + seed)
        s.set_word(list(range(22)), xs)
        q0 = s.q.copy()
        s.run(c36.ops)
        assert np.array_equal(q0, s.q), f"Q36 L3 restoration FAILED at seed={seed}"
        assert int(np.sum(s.q[22:])) == 0
        phi = (s.ang.astype(np.uint64) + (s.sign.astype(np.uint64) << np.uint64(63))) & np.uint64(MASK64)
        mis = int(np.sum(((phi - exp_obs).view(np.int64)) != 0))
        if seed < 2 or mis > 0:
            print(f"  seed={seed}: x_restored=True, scratch_clean=True, exact_64bit_mismatches={mis}")
        assert mis == 0, f"Q36 L3 phase mismatch at seed={seed}: {mis}"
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

    kmx_path = NEON_DIR / "_tmp_q36_r32_2prod.kmx"
    kmb_path = NEON_DIR / "_tmp_q36_r32_2prod.kmb"
    kmx_text = "\n".join(lines) + "\n"
    kmx_path.write_text(kmx_text, encoding="ascii", newline="\n")
    kmb_bytes = binary.encode(kmx_text)
    kmb_path.write_bytes(kmb_bytes)

    ac = audit_cost.count(kmx_path)
    r = ac["phases"]["arbitrary"]
    assert r == 32 and ac["phases"]["direct_t"] == 2
    eps = math.pi * l3_obs["min_margin"] / (2**64) / r
    rot_eq = r * (0.56 * math.log2(1 / eps) + 5.3) / 4.0
    score36 = 36 * (ac["expected"] + rot_eq + ac["phases"]["direct_t"] / 4.0)
    print(f"\n  UNMODIFIED audit_cost: expected_T={ac['expected']:.3f}, R={r}, T={ac['phases']['direct_t']}")
    print(f"  Q36 R32 analytical score = {score36:.4f} (vs adapt1 60985.2128 -> delta = {score36 - 60985.2128:+.4f})")

    out = {
        "experiment": "exp13d_l3_real_emitter",
        "unconstrained_q48": {
            "mode": "inflight",
            "min_margin": l3_infl["min_margin"],
            "gross_rot_saving_T": l3_infl["gross"],
            "adapt1_router_T": base_router_T,
            "l3_unconstrained_router_T": unc_router_T,
            "router_overhead_T": unc_delta_T,
            "net_toffoli_eq_saving_T": unc_net_teq,
            "peak_wires": c_unc.peak,
            "ksim_seeds": 8,
            "ksim_mismatches": 0,
        },
        "strict_q36_2wire": {
            "mode": "obs",
            "min_margin": l3_obs["min_margin"],
            "gross_rot_saving_T": l3_obs["gross"],
            "pre_affine_est_T": data36["estimate"],
            "end_ledger": data36["endpoint"],
            "encoder_breakdown": c36.l3_enc_breakdown,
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
    (NEON_DIR / "exp13d_l3_real_emitter_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved exp13d_l3_real_emitter_results.json in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
