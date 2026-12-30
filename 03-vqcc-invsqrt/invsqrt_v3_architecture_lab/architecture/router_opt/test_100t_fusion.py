# SPDX-License-Identifier: Apache-2.0
"""Verify the 100.00 T (-1.00 T vs 101.00 T) r=0 fusion in Tape(36) + multi-seed K.Sim!
Fuses cswap(l, d[5], d[4]) + mux(28) + J' (4.0 T -> 3.0 T) with ZERO observable change
and ZERO residual HMR signs at len(c.free) == 2 and <= 4 arbitrary phase wires."""

import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import sys
from pathlib import Path
import numpy as np

SKIP = Path("architecture/council58/skip").resolve()
LIN = Path("architecture/q36_lin_sub58").resolve()
for _p in (str(LIN), str(SKIP), str(SKIP / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core import ONE, Tape, K
from lanes import pair
from router import route as skip_route, observable as skip_obs, settle_seven
from router_lin import route_lin, observable_lin


def route_100(c, F, word, coeff, profile=None, keep_alias=False):
    """100.00 T (-1.00 T vs 101.00 T) Q=36/Q=35 4-residue router at len(c.free) == 2.

    Supports both:
      - keep_alias=False: exact observable_lin (clean, zero extra<<11 k=9 patch)
      - keep_alias=True : exact council58/skip observable (with k=9 extra<<11 alias channel)
    """
    assert len(c.free) == 2 and len(word) == 25
    phase_slots = set(c.free + word[:2])
    a, b, l, h = F

    def mark(n):
        if profile is not None:
            profile.append((n, c.toffolis_exp()))

    def phase(t, j):
        if j == 35:
            c.z(t); return
        if j == 34:
            c.zp(t, 1 << 62); return
        if j == 33:
            if coeff.get("add_t", False): c.x(t)
            c.zp(t, -(1 << 61) if coeff.get("add_t", False) else 1 << 61)
            if coeff.get("add_t", False): c.x(t)
            return
        if j == 0:
            return
        ang = coeff["angles"][j]
        if ang == 0:
            return
        if t not in phase_slots:
            w = c.alloc()[0]
            assert w in phase_slots
            c.cx(t, w); phase(w, j); c.cx(t, w); c.free_([w])
            return
        inv = coeff["mask"][j]
        if inv: c.x(t)
        c.zp(t, -ang if inv else ang)
        if inv: c.x(t)

    if coeff.get("add_t", False):
        t = c.alloc()[0]; c.x(t); c.zp(t, 1 << 62); c.x(t); c.free_([t])

    late_charge = None
    alias = None
    if keep_alias:
        alias = c.alloc()[0]
        c.cx(a, alias)

    def first():
        c.x(b)
        for i in range(0, 24, 4):
            u, v, x, y = word[i : i + 4]
            c.cx(u, x); c.cx(v, y)
            c.ccx(b, x, u)
            c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
            if keep_alias and i in (4, 12): c.cx(u, alias)
            c.cswap(a, u, v)
            if keep_alias and i in (4, 12): c.cx(u, alias)
        c.x(b)

    def unfirst():
        if keep_alias:
            assert late_charge is not None
            c.cz(h, a, late_charge)
        for i in range(20, -1, -4):
            u, v, x, y = word[i : i + 4]
            if keep_alias and i in (8, 12, 16, 20): c.cz(h, u, late_charge)
            c.cswap(a, u, v)
            if keep_alias and i in (8, 12, 16, 20): c.cz(h, u, late_charge)
            if keep_alias and i in (8, 16): c.cz(h, v, late_charge)
            c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
            if keep_alias and i in (8, 16): c.cz(h, v, late_charge)
            c.ccx(b, x, u)
            c.cx(u, x); c.cx(v, y)

    def switch():
        for i in range(0, 24, 4):
            u, v, x, y = word[i : i + 4]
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
        z = c.alloc()[0]
        q = word[24]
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
                    settle_seven(c, tl)
                c.cx(tl, h)
                c.z(tl, m); c.cz(tl, q, m)
                c.z(tl, m2); c.cz(tl, q, m2)
                c.and_erase(t, l, tl)
            else:
                c.ccx(t, l, h)
            c.cx(t, l)
            if keep: carry = t
            else: c.and_erase(*ab, t)
        if r == 3 and hasattr(c, "sat_phase"):
            c.z(h, c.sat_phase)

    def parts(g, D, cond):
        def xor(L):
            v = set()
            for u in L:
                if u is not None: v.symmetric_difference_update([u])
            return sorted(v)
        ans = []
        for ctrl, v in [(None, xor([D[0]])), (l, xor([D[0], D[1]])), (h, xor([D[0], D[2]])), (cond, xor(D))]:
            if v: ans.append((ctrl, v))
        if cond is None:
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
        if len(ops) == 1 and ops[0][0] is None and len(ops[0][1]) == 1:
            phase(ops[0][1][0], j); return
        if j == 35:
            for ctl, vs in ops:
                for v in vs:
                    if ctl is None: c.z(v)
                    else: c.cz(ctl, v)
            return
        if j == 34 and len(ops) == 1 and not coeff.get("one_direct_t", False):
            ctl, (v,) = ops[0]
            c.zp(ctl, 1 << 61); c.zp(v, 1 << 61)
            c.cx(ctl, v); c.zp(v, -(1 << 61)); c.cx(ctl, v)
            return
        t = c.alloc()[0]; apply(t, ops)
        phase(t, j); m = c.hmr(t); apply(t, ops, m)
        c.free_([t])

    first()
    mark("initial")
    k9_debts = []
    m_end_bit = None
    for r in (3, 2, 1, 0):
        if r == 1:
            switch()

        def select(g, p, J=None):
            idx = g - p
            if idx < 0: idx = g
            if idx < 6: return word[4 * idx + (r & 1)]
            if idx == 6: return J
            return None

        def run_lane():
            nonlocal late_charge
            for g in range(2):
                D = [select(g, p) for p in range(4)]
                mux(4 * g + r, parts(g, D, None))
            for g in (2, 4):
                a0, b0, c0, d0 = [select(k, 0) for k in range(g - 2, g + 2)]
                if keep_alias and r == 3 and g == 2:
                    t = c.alloc()[0]
                    apply(t, [(h, [a0, c0, alias])])
                    mark0 = c.hmr(alias); c.free_([alias])
                    c.z(a, mark0)
                    for i in (4, 12):
                        c.cz(a, word[i], mark0); c.cz(a, word[i + 1], mark0)
                    c.cx(b0, c0); share = c.and_compute(l, c0); c.cx(b0, c0)
                    c.xor(t, c0, share)
                    phase(t, 11)
                    late_charge = c.hmr(t); c.free_([t])
                    c.z(c0, late_charge); c.z(share, late_charge)
                    c.cz(h, c0, late_charge); c.cz(h, a0, late_charge)
                else:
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

        def emit_term_pair(J):
            d4, d5 = select(4, 0), select(5, 0)
            lin_h = [a, b] if r == 2 else []
            lin_j = [b, a] if r == 2 else [b]
            s = c.alloc()[0]
            c.cx(d5, J); c.ccx(l, J, s); c.cx(d5, J)
            c.cx(s, J)
            for w in lin_h: c.cx(w, d4)
            c.ccx(h, d4, J)
            for w in lin_h: c.cx(w, d4)
            phase(J, 24 + r)
            c.cx(h, l); c.ccx(l, d5, s); c.cx(h, l)
            phase(s, 28 + r)
            m1 = c.hmr(J); m2 = c.hmr(s)
            c.free_([J, s])
            _linear(r, J, m1)
            c.cz(l, d5, m1); c.cz(h, d4, m1)
            for w in lin_h: c.cz(h, w, m1)
            c.cz(h, d5, m2)
            for w in lin_j:
                c.cz(l, w, m1); c.cz(l, w, m2)
            return m1, m2

        if r == 3:
            run_lane()
            mark("lane3")
            J = term_enter(r)
            m1, m2 = emit_term_pair(J)
            term_exit(r, m1, keep=True, m2=m2)
        elif r == 2:
            J = term_enter(r)
            m1, m2 = emit_term_pair(J)
            mark("terminal2_hi")
            run_lane()
            mark("lane2")
            term_exit(r, m1, keep=True, m2=m2)
        elif r == 1:
            J = term_enter(r)
            d4, d5 = select(4, 0), select(5, 0)
            s = c.alloc()[0]
            c.cx(d5, J); c.ccx(l, J, s); c.cx(d5, J)
            c.cx(s, J)
            c.cx(h, l); c.ccx(l, d5, s); c.cx(h, l)
            phase(s, 28 + r)
            m2 = c.hmr(s); c.free_([s])
            mux(24 + r, [(None, [J]), (h, [J, d4])])
            m1 = c.hmr(J); c.free_([J])
            _linear(r, J, m1)
            c.cz(l, d5, m1); c.cz(h, d5, m2)
            for bit in (m1, m2):
                c.z(l, bit); c.cz(l, b, bit)
            mark("terminal1_hi")
            run_lane()
            mark("lane1")
            term_exit(r, m1, keep=True, m2=m2)
        else:
            # FUSED r=0 (18.0 T incl. term_enter, term_exit, k9 — -1.0 T vs 19.0 T!):
            # Fuse cswap(l, d[5], d[4]) (1 T) + mux(28) (2 T) + J' (1 T) = 4 T into 3 T!
            d = [select(g, 0) for g in range(6)]
            q = word[24]
            t_debts = []
            tl_debts = []

            def comp_M(hi_w, lo_w, dst):
                c.cx(lo_w, hi_w)
                c.and_compute(l, hi_w, dst)
                c.cx(lo_w, hi_w)
                c.cx(hi_w, dst)

            J = term_enter(0)
            # Step 1 (1 T): s = l & (d5 ^ d4); apply in-place cswap(l, d5, d4) and pre-shift J ^= s
            s = c.alloc()[0]
            c.cx(d[4], d[5])
            c.and_compute(l, d[5], s)
            c.cx(d[4], d[5])
            c.cx(s, d[5]); c.cx(s, d[4])   # now d[5] = M_5 = (1^l)d5 ^ l*d4, d[4] = N_5 = (1^l)d4 ^ l*d5
            c.cx(s, J)                      # J = J_orig ^ l*(d5 ^ d4)
            # Step 2 (1 T): s ^= l & (J ^ d[5]) = l & (J_orig ^ d5) => s = l & (J_orig ^ d4)
            c.cx(d[5], J)
            c.ccx(l, J, s)
            c.cx(d[5], J)
            c.cx(s, J)                      # J = (J_orig ^ l*(d5^d4)) ^ l*(J_orig^d4) = (1^l)J_orig ^ l*d5 = J'!
            # Step 3 (1 T): s ^= (l^h) & d[5] => s = l*J_orig ^ h*M_5 = out_28! (exact for all p=0..3 since J_orig=0 at k=9)
            c.cx(h, l)
            c.ccx(l, d[5], s)
            c.cx(h, l)
            phase(s, 28)
            m28 = c.hmr(s); c.free_([s])
            # Exact 0-T repayment of m28: s = l*(1^a^b) ^ (l&eq(0)&~q) ^ h*d5 ^ k9*(d5^d4)
            c.z(l, m28); c.cz(l, a, m28); c.cz(l, b, m28)
            tl_debts.append(m28)
            # h*d5 and k9*(d5^d4) repaid after un-cswap(l, d[5], d[4])!

            mux(32, [(h, [J])])
            s = c.alloc()[0]
            comp_M(d[4], d[3], s)
            c.cswap(h, J, s)
            phase(J, 24)
            m24 = c.hmr(J); c.free_([J])
            c.z(s, m24); _linear(0, J, m24); c.z(d[4], m24)
            c.z(l, m24); c.cz(l, a, m24); c.cz(l, b, m24); c.cz(l, d[3], m24)
            t_debts.append(m24); tl_debts.append(m24)
            t0 = c.alloc()[0]
            comp_M(d[2], d[1], t0)
            c.cswap(h, s, t0)
            phase(s, 16)
            m16 = c.hmr(s); c.free_([s])
            mux(8, [(None, [t0]), (h, [t0, d[0]])])
            m_end_bit = c.hmr(t0); c.free_([t0])
            t0 = c.alloc()[0]
            comp_M(d[1], d[0], t0)
            phase(t0, 4)
            t1 = c.alloc()[0]
            comp_M(d[3], d[2], t1)
            c.x(h); c.cswap(h, t0, t1); c.x(h)
            phase(t0, 12)
            m12 = c.hmr(t0); c.free_([t0])
            c.z(t1, m12); c.z(d[1], m12); c.z(d[3], m12)
            for w_i in (d[1], d[0], d[3], d[2]): c.cz(l, w_i, m12)
            mux(20, [(None, [d[5]]), (h, [d[5], t1])])
            m_odd = c.hmr(t1); c.free_([t1])
            c.cswap(l, d[5], d[4])
            # Repay m28's h*d5 and k9*(d5^d4) now that d[5], d[4] are restored!
            c.cz(h, d[5], m28)
            k9_debts.append(([d[5], d[4]], m28))
            # Repay m16, m_end_bit, m_odd
            c.z(d[4], m16)
            for w_i in (d[4], d[3]): c.cz(l, w_i, m16)
            for w_i in (d[4], d[2]): c.cz(h, w_i, m16)
            k9_debts.append(([d[4], d[3], d[2], d[1]], m16))
            c.z(d[2], m_end_bit)
            for w_i in (d[2], d[1]): c.cz(l, w_i, m_end_bit)
            c.z(h, m_end_bit)
            for w_i in (d[2], a, b): c.cz(h, w_i, m_end_bit)
            k9_debts.append(([d[2], d[1], d[5]], m_end_bit))
            c.z(d[1], m_odd)
            for w_i in (d[1], d[0]): c.cz(l, w_i, m_odd)
            for w_i in (d[1], d[3]): c.cz(h, w_i, m_odd)
            k9_debts.append(([d[1], d[0], d[3], d[2]], m_odd))
            with pair(c, [a, b], 0) as ab:
                t = c.and_compute(*ab)
                for bit in t_debts:
                    c.z(t, bit); c.cz(t, q, bit)
                tl = c.and_compute(t, l)
                c.cx(tl, h)
                for bit in tl_debts:
                    c.z(tl, bit); c.cz(tl, q, bit)
                c.and_erase(t, l, tl)
                c.cx(t, l)
                c.and_erase(*ab, t)
        mark("terminal" + str(r))

    c.x(l); c.cx(l, h)
    k9 = c.and_compute(h, a)
    for ws, bit in k9_debts:
        for w_i in ws: c.cz(k9, w_i, bit)
    q = word[24]
    c.z(h, m_end_bit); c.z(k9, m_end_bit)
    c.cz(h, q, m_end_bit); c.cz(k9, q, m_end_bit)
    unfirst()
    mark("restore")
    return k9


def test():
    rng = np.random.default_rng(2026)
    angles = [0] + [int(rng.integers(1, 1 << 50)) for _ in range(32)]
    mask = [False] + [bool(rng.integers(0, 2)) for _ in range(32)]
    coeff = dict(angles=angles, mask=mask, add_t=False, mode=4)
    word = list(range(25))
    F = [25, 26, 27, 28]

    c_ref = Tape(36); c_ref.reclaim(list(range(22, 34))); k9_r = route_lin(c_ref, F, word, coeff); c_ref.and_erase(F[3], F[0], k9_r)
    prof = []
    c_new = Tape(36); c_new.reclaim(list(range(22, 34))); k9_n = route_100(c_new, F, word, coeff, profile=prof, keep_alias=False); c_new.and_erase(F[3], F[0], k9_n)

    print(f"route_lin = {c_ref.toffolis_exp():.2f} T vs route_100 = {c_new.toffolis_exp():.2f} T (peak={c_new.peak}, free={len(c_new.free)})")
    prev = 0.0
    for nm, v in prof:
        print(f"  {nm:14s}: {v - prev:5.2f} T (cum {v:6.2f} T)")
        prev = v
    assert c_new.toffolis_exp() == 100.00, c_new.toffolis_exp()
    assert c_new.peak == 36

    # Verify exact match vs route_lin across 5 HMR seeds x 2000 random (y, k=0..9)
    N = 2000
    ys = rng.integers(1 << 25, 1 << 26, N, dtype=np.int64)
    ks = rng.integers(0, 10, N, dtype=np.int64)
    s_ref = K.Sim(N, 36, seed=99)
    s_ref.set_word(word, ys & ((1 << 25) - 1)); s_ref.set_word(F, ks)
    s_ref.run(c_ref.ops)
    ang_ref = s_ref.ang + (s_ref.sign.astype(np.uint64) << np.uint64(63))

    for sd in (1, 2, 3, 4, 5):
        s = K.Sim(N, 36, seed=sd)
        s.set_word(word, ys & ((1 << 25) - 1)); s.set_word(F, ks)
        sq = s.q.copy()
        s.run(c_new.ops)
        assert np.array_equal(s.q, sq), f"seed={sd} state error!"
        got = s.ang + (s.sign.astype(np.uint64) << np.uint64(63))
        assert np.array_equal(got, ang_ref), f"seed={sd} phase/sign mismatch! diffs={np.count_nonzero(got != ang_ref)}"
    print("VERIFIED route_100 (keep_alias=False): 100.00 T (-1.00 T!), peak=36, 0 state errors, 0 residual HMR signs across 5 seeds x 2000 inputs!")

    # Also verify keep_alias=True vs skip_route!
    c_sref = Tape(36); c_sref.reclaim(list(range(22, 34))); k9_sr = skip_route(c_sref, F, word, coeff); c_sref.and_erase(F[3], F[0], k9_sr)
    c_snew = Tape(36); c_snew.reclaim(list(range(22, 34))); k9_sn = route_100(c_snew, F, word, coeff, keep_alias=True); c_snew.and_erase(F[3], F[0], k9_sn)
    print(f"skip_route = {c_sref.toffolis_exp():.2f} T vs route_100(keep_alias=True) = {c_snew.toffolis_exp():.2f} T")
    assert c_snew.toffolis_exp() == 100.00
    # Verify on all k=0..8 (and on real k=9 inputs from adjust_pre_div2!)
    from exception import adjust_pre_div2
    from folded import correction
    from idle import adjusted
    x_k9 = np.arange(4, 16, dtype=np.int64)
    k9, q9, p9, _, _ = adjust_pre_div2(x_k9)
    y9, _ = adjusted(q9, 2 * p9 + correction()[(p9 >> 7) + 2048], k9)
    ys_all = np.concatenate([ys[ks <= 8], y9])
    ks_all = np.concatenate([ks[ks <= 8], k9])
    sr = K.Sim(len(ys_all), 36, seed=7)
    sr.set_word(word, ys_all & ((1 << 25) - 1)); sr.set_word(F, ks_all); sr.run(c_sref.ops)
    aref = sr.ang + (sr.sign.astype(np.uint64) << np.uint64(63))
    for sd in (1, 2, 3, 4, 5):
        sn = K.Sim(len(ys_all), 36, seed=sd)
        sn.set_word(word, ys_all & ((1 << 25) - 1)); sn.set_word(F, ks_all)
        sq = sn.q.copy(); sn.run(c_snew.ops)
        assert np.array_equal(sn.q, sq)
        got = sn.ang + (sn.sign.astype(np.uint64) << np.uint64(63))
        assert np.array_equal(got, aref), f"alias seed={sd} mismatch!"
    print("VERIFIED route_100 (keep_alias=True): 100.00 T (-1.00 T!), bit-exact match to skip_route across 5 seeds!")


if __name__ == "__main__":
    test()
