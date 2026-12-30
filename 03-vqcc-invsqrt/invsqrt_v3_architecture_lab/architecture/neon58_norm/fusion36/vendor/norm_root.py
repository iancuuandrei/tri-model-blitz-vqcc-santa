# SPDX-License-Identifier: Apache-2.0
# Modified for signed phase selectors on 29 December 2026.
# Modified for scale flag transport on 29 December 2026.
# Modified for the December 2026 VQCC inverse square root research release.
# Derived from the normalization primitives credited in NOTICE.
# Modified for compressed inverse controls and measured cleanup, December 2026.
"""Zero-supported scale shift, leading odd bit extraction and shared inverse repairs."""
from __future__ import annotations

import numpy as np
from invsqrt_fc_kit import Circ, Sim
import invsqrt_fc_arith as A


def _butterfly_net(L: int, K: int) -> list[tuple[int, int, int, list[int]]]:
    """Derive pruned low-bit-first zero-supported shift network for L positions, k in 0..K."""
    nst = max(1, K.bit_length())
    raw = []
    for j in range(nst):
        d = 1 << j
        for p in range(L):
            q = p + d
            if (p & d) == 0 and q < L:
                m = 1 << j
                truth = sum((((k >> j) & 1) ^ int((p % m) < (k % m))) << k for k in range(K + 1))
                raw.append([j, p, q, truth, False])
    for k in range(K + 1):
        st = list(range(L - k)) + [None] * k
        for op in raw:
            if (op[3] >> k) & 1:
                a, b = op[1], op[2]
                if st[a] is not None or st[b] is not None:
                    op[4] = True
                st[a], st[b] = st[b], st[a]
    out = []
    for j, a, b, truth, live in raw:
        if not live:
            continue
        terms = [t for t in range(K + 1) if ((truth >> t) & 1) ^ (((truth >> (t - 1)) & 1) if t else 0)]
        out.append((j, a, b, terms))
    # Verify on every k in 0..K
    for k in range(K + 1):
        st = list(range(L - k)) + [None] * k
        for _, a, b, terms in out:
            if sum(1 for t in terms if k >= t) & 1:
                st[a], st[b] = st[b], st[a]
        assert st == [None] * k + list(range(L - k))
    return out


NET11 = _butterfly_net(11, 9)   # 17 swaps (even lane, k in 0..9)
NET10 = _butterfly_net(10, 9)   # 15 swaps (odd lane with leading odd extracted, k in 0..9)

# Exact odd normalized replacements for x = 1, 2, 3 mapped directly to k = 8 in NORM.
# Low 3 bits are (101, 111, 001): bit 0 == 1 separates x<=3 from all x*4^8, and (bit 1, bit 2) decode x=1,2,3.
SMALL_N = (4194301, 1527887, 1600561)


def _erase_excess_P(c: Circ, P: list[int | None]) -> list[int]:
    """Convert unary thresholds P[1..9] to the four binary scale controls (k in 0..9)."""
    for j in range(2, 10):
        c.cx(P[j], P[1])
    c.cx(P[4], P[2])
    c.cx(P[6], P[2])
    c.cx(P[8], P[2])
    c.cx(P[8], P[4])
    f0, f1, f2, f3 = P[1], P[2], P[4], P[8]

    # Erase P[9] = f3 & f0 (0 Tof; k <= 9)
    # Forward only. P[9] now equals [4<=x<=15]. Preserve it through DIV1.
    c.rare = c.free[0]
    assert c.rare == 35
    c.reclaim([c.rare])
    c.swap(P[9], c.rare)
    c.free_([P[9]])

    # P[6] = f3 ^ (f2 & f1) -> strip f3 so P[6] holds t21 = f2 & f1!
    c.cx(f3, P[6])
    # Erase P[7] = f3 ^ (t21 & f0) (0 Tof)
    c.cx(f3, P[7])
    c.and_erase(P[6], f0, P[7])

    # Erase P[3] = f3 ^ f2 ^ (~f2 & f1 & f0), using ~f2 & f1 = f1 ^ P[6] (0 Tof!)
    c.cx(f3, P[3])
    c.cx(f2, P[3])
    c.cx(P[6], f1)
    c.and_erase(f1, f0, P[3])
    c.cx(P[6], f1)

    # Fusion: P5 = f3 ^ t21 ^ f0 (f2 ^ t21), a single product.
    c.cx(f3, P[5])
    c.cx(P[6], P[5])
    c.cx(P[6], f2)
    c.and_erase(f2, f0, P[5])
    c.cx(P[6], f2)

    # Finally erase P[6] = f2 & f1 (0 Tof!)
    c.and_erase(f2, f1, P[6])
    return [f0, f1, f2, f3]


def st_norm(c: Circ, X: list[int]) -> list[int]:
    """Return binary k in 0..9 after shifting both lanes by k positions, recoding x=1,2,3 -> k=8."""
    bid = c.begin_block()

    P = [None] + c.alloc(10)
    top = X[2:22]
    for w in top:
        c.x(w)

    # p1free: x21 and x20 are never both 1 (MAX_X < 3*2^20), so (~x21 & ~x20) = NOT(~x21 ^ ~x20)!
    c.cx(X[21], P[1])
    c.cx(X[20], P[1])
    c.x(P[1])

    # odd10 thermometer + leading-odd bit extraction onto Lodd
    Lodd = c.alloc(1)[0]
    c.x(Lodd)
    c.cx(X[21], Lodd)
    c.cx(Lodd, X[21])  # clear x21 if it led (in inverted frame)

    t2 = None
    for j in range(2, 11):
        a, b = X[23 - 2 * j], X[22 - 2 * j]
        q = c.and_compute(P[j - 1], a)       # Q_j = P_{j-1} & ~x_a
        c.and_compute(q, b, P[j])            # P_j = Q_j & ~x_b
        if j == 10:
            # P[10] = [x <= 3], q = [x <= 7]. Compute t2 = [x == 2] = P[10] & ~X[0].
            c.x(X[0])
            t2 = c.and_compute(P[10], X[0])
            c.x(X[0])
            # Combined 1/8-turn phase for [16 <= x < 64] ^ [4 <= x <= 7] ^ [x == 2].
            c.cx(P[8], q); c.cx(P[9], q); c.cx(P[10], q); c.cx(t2, q)
            # -T on the complementary predicate plus S on a clean one
            # realizes the same variable phase and a constant eighth turn.
            c.x(q)
            c.zp(q, -(1 << 61))
            c.x(q)
            c.cx(t2, q); c.cx(P[10], q); c.cx(P[9], q); c.cx(P[8], q)
        c.cx(P[j - 1], Lodd)
        c.cx(q, Lodd)                        # Lodd ^= e_j
        c.cx(P[j - 1], a)
        c.cx(q, a)                           # clear leading odd bit x_a
        c.cx(P[j], q)                        # q = (P_{j-1} ^ P_j) & ~Lodd
        c.cx(P[j], P[j - 1])
        c.x(Lodd)
        c.and_erase(P[j - 1], Lodd, q)
        c.x(Lodd)
        c.cx(P[j], P[j - 1])

    # Clear P[9] when x <= 3 so x = 1, 2, 3 shift by k = 8 (no Pair 11 needed!).
    c.cx(P[10], P[9])

    for w in top:
        c.x(w)

    # Pruned zero-supported butterfly shift (17 even + 15 odd = 32 CSWAPs, k in 0..9)
    s = c.alloc(1)[0]

    def sel(terms):
        for t in terms:
            if t == 0:
                c.x(s)
            else:
                c.cx(P[t], s)

    for _, a, b, terms in NET11:
        sel(terms)
        c.cswap(s, X[2 * a], X[2 * b])
        sel(terms)
    for _, a, b, terms in NET10:
        sel(terms)
        c.cswap(s, X[2 * a + 1], X[2 * b + 1])
        sel(terms)

    # Restore bit 21 = Lodd (and clear Lodd to 0 since bit 21 was 0!)
    c.cx(Lodd, X[21])
    c.cx(X[21], Lodd)
    c.free_([s, Lodd])

    # Inject SMALL_N replacements for x = 1, 2, 3 (currently X = x << 16).
    c.x(X[17])
    t1 = c.and_compute(P[10], X[17])
    c.x(X[17])
    # 1/2-turn phase for x in {2, 3} = P[10] ^ t1.
    c.z(P[10]); c.z(t1)
    n1, n2, n3 = SMALL_N
    d1, d2, d3 = n1 ^ (1 << 16), n2 ^ (2 << 16), n3 ^ (3 << 16)
    for bit in range(22):
        if (d3 >> bit) & 1:
            c.cx(P[10], X[bit])
        if ((d1 ^ d3) >> bit) & 1:
            c.cx(t1, X[bit])
        if ((d2 ^ d3) >> bit) & 1:
            c.cx(t2, X[bit])
    # Erase t2, t1, P[10] using low 3 bits of SMALL_N (all 0 Toffolis!).
    c.and_erase(P[10], X[1], t2)
    c.cx(X[1], X[2])
    c.and_erase(P[10], X[2], t1)
    c.cx(X[1], X[2])
    c.and_erase(P[8], X[0], P[10])

    # In-place P[1..9] -> F conversion and measurement erasure of P[3, 5, 6, 7, 9]
    F = _erase_excess_P(c, P[:10])
    c.end_block(bid)

    # Independent inverse networks also record selected switch differences.
    save_ops = c.ops
    # Match the incoming generator's free-wire order at the block exit.
    # Reverse starts with this wire clean. Restore the original reverse bank.
    c.free_([c.rare])
    c.free.insert(0, c.free.pop())
    pool = c.free.copy()
    c.ops = []
    f0, f1, f2, f3 = F
    # For inputs 1..3 the inverse starts with x << 18 and uses shift class 9.
    p10 = c.and_compute(f3, X[0])
    t2_u = c.and_compute(p10, X[1])
    c.cx(X[1], X[2])
    t1_u = c.and_compute(p10, X[2])
    c.cx(X[1], X[2])
    u1, u2, u3 = n1 ^ (1 << 18), n2 ^ (2 << 18), n3 ^ (3 << 18)
    for bit in range(22):
        if (u3 >> bit) & 1:
            c.cx(p10, X[bit])
        if ((u1 ^ u3) >> bit) & 1:
            c.cx(t1_u, X[bit])
        if ((u2 ^ u3) >> bit) & 1:
            c.cx(t2_u, X[bit])
    c.x(X[19]); c.and_erase(p10, X[19], t1_u); c.x(X[19])
    c.x(X[18]); c.and_erase(p10, X[18], t2_u); c.x(X[18])

    # Change the three small inputs to inverse shift class 9.
    c.cx(p10, f0)
    c.x(X[20]); c.x(X[21])
    c.and_erase(X[20], X[21], p10)
    c.x(X[21]); c.x(X[20])
    # 1-product U5 = [f0, f1, f2, f3, f1 & f2] reverse normalization (neon58_norm):
    # Saves 2.00 T in scale product synthesis (1 AND instead of 3) and frees 2 extra ancillas.
    # fold_e_phase = f3 ^ (f0 & f1 & f2) still costs 0.00 T via Z(f3) + CZ(f0, U[4]).
    # All 17 switches of the flipped rev_all route F_0_2 lie in span(U5) on k = 0..9.
    U = [f0, f1, f2, f3, c.and_compute(f1, f2)]
    c.fold_e_phase = c.bit()
    c.z(f3, c.fold_e_phase)
    c.cz(f0, U[4], c.fold_e_phase)

    # Flipped rev_all U5 route F_0_2 (17 switches per lane, executed in reverse i = 16..0).
    # Only TWO auxiliary witness wires (A0 on even lane, A1 on odd lane) are recorded:
    #   A0 = (P1^P2)*x0 ^ P2*x16 ^ P4*x12 ^ P6*x8 ^ P8*x4  (recorded on even sw [3, 6])
    #   A1 = P1*x3 ^ P2*x17 ^ P4*x13 ^ P6*x9 ^ P8*x5       (recorded on odd sw [3, 6, 7, 9, 11, 16])
    # Zero postponed switches are required; peak live width inside reverse NORM drops to 29Q.
    u5_route = (
        (0, 4, (2,)),
        (2, 6, (1, 2)),
        (0, 8, (0, 2, 3)),
        (2, 10, (0, 1, 2, 3, 4)),
        (0, 2, (0, 1)),
        (4, 6, (0, 1)),
        (8, 10, (0, 1)),
        (1, 3, (1,)),
        (5, 7, (1, 4)),
        (1, 5, (1, 2)),
        (3, 7, (0, 2)),
        (1, 9, (0, 1, 2, 3, 4)),
        (9, 2, (0,)),
        (7, 4, (0,)),
        (5, 6, (0,)),
        (3, 8, (0,)),
        (1, 10, (0,)),
    )
    rec_even = {3, 6}
    rec_odd = {3, 6, 7, 9, 11, 16}
    aux = {'A0': c.alloc()[0], 'A1': c.alloc()[0]}

    def switch_u5(lane, a, b, q_ctrl, rec_wire):
        y = X[2 * a + lane]
        if rec_wire is not None:
            c.cx(y, rec_wire)
        c.cswap(q_ctrl, y, X[2 * b + lane])
        if rec_wire is not None:
            c.cx(y, rec_wire)

    for lane, rec_set, rec_key in ((0, rec_even, 'A0'), (1, rec_odd, 'A1')):
        rw = aux[rec_key]
        for i in range(16, -1, -1):
            a, b, indices = u5_route[i]
            q_ctrl = U[indices[0]]
            for j in indices[1:]:
                c.cx(U[j], q_ctrl)
            switch_u5(lane, a, b, q_ctrl, rw if i in rec_set else None)
            for j in indices[1:]:
                c.cx(U[j], q_ctrl)

    # Exact 6-CNOT linear transform: U = [f0, f1, f2, f3, f1&f2] ->
    #   U[0] = f0 ^ f1 = (P3^P5^P7^P9) ^ P1, U[1] = P2, U[2] = P4, U[3] = P8, U[4] = P6.
    c.cx(U[1], U[0])
    c.cx(U[4], U[1])
    c.cx(U[2], U[1])
    c.cx(U[3], U[1])
    c.cx(U[3], U[2])
    c.cx(U[3], U[4])
    q = {'odd': U[0], '2': U[1], '4': U[2], '8': U[3], '6': U[4]}
    c.xor(q['odd'], "1", X[20], X[21])
    q['1'] = c.alloc()[0]
    c.xor(q['1'], "1", X[20], X[21])

    # Erase q['odd'] = P3^P5^P7^P9 in 0.00 T via exact 11-term Clifford identity:
    #   q_odd = P2 ^ P4 ^ P6 ^ P8 ^ A0 ^ A1 ^ P1*x0 ^ P1*x3 ^ P2*x0 ^ x3*A0 ^ A0*A1
    m_odd = c.hmr(q['odd'])
    for w in (q['2'], q['4'], q['6'], q['8'], aux['A0'], aux['A1']):
        c.z(w, m_odd)
    c.cz(q['1'], X[0], m_odd)
    c.cz(q['1'], X[3], m_odd)
    c.cz(q['2'], X[0], m_odd)
    c.cz(X[3], aux['A0'], m_odd)
    c.cz(aux['A0'], aux['A1'], m_odd)
    c.free_([q['odd']])

    # Erase A0 (6 CZs, 0.00 T) and A1 (5 CZs, 0.00 T).
    m_a0 = c.hmr(aux['A0'])
    for p_w, x_w in ((q['1'], X[0]), (q['2'], X[0]), (q['2'], X[16]),
                     (q['4'], X[12]), (q['6'], X[8]), (q['8'], X[4])):
        c.cz(p_w, x_w, m_a0)
    c.free_([aux['A0']])

    m_a1 = c.hmr(aux['A1'])
    for p_w, x_w in ((q['1'], X[3]), (q['2'], X[17]), (q['4'], X[13]),
                     (q['6'], X[9]), (q['8'], X[5])):
        c.cz(p_w, x_w, m_a1)
    c.free_([aux['A1']])

    # Erase P8, P6, P4 via exact 2-step double-threshold C^4Z (1.50 T each) and P2 via CCZ (0.50 T).
    # P_{2k} = P_{2k-2} & (~X[b3] & ~X[b2]) & (~X[b1] & ~X[b0])
    # Uses CANDC/CCZ/CANDE so every conditional repair conforms strictly to branches.py intervals.
    t1, t2 = c.alloc(2)
    for tgt_k, prev_k, (b0, b1, b2, b3) in (
        ('8', '6', (6, 7, 8, 9)),
        ('6', '4', (10, 11, 12, 13)),
        ('4', '2', (14, 15, 16, 17)),
    ):
        m = c.hmr(q[tgt_k])
        c.x(X[b0]); c.x(X[b1]); c.x(X[b2]); c.x(X[b3])
        c.cand_compute(X[b0], X[b1], t1, m)
        c.cand_compute(X[b2], X[b3], t2, m)
        c.ccz(q[prev_k], t1, t2, m)
        c.cand_erase(X[b2], X[b3], t2, m)
        c.cand_erase(X[b0], X[b1], t1, m)
        c.x(X[b3]); c.x(X[b2]); c.x(X[b1]); c.x(X[b0])
        c.free_([q[tgt_k]])
    c.free_([t1, t2])

    h = c.hmr(q['2'])
    c.x(X[18]); c.x(X[19])
    c.ccz(q['1'], X[18], X[19], h)
    c.x(X[18]); c.x(X[19])
    c.xor(q['1'], "1", X[20], X[21])
    c.free_([q['1'], q['2']])
    c.blocks[bid] = c.ops
    c.ops = save_ops
    c.reclaim(F)
    # The reference inverse returns the six top stack slots in this order.
    # Preserve it so the forward stages after NORM see the same allocation.
    expected = pool[:-6] + [pool[j] for j in (-1, -6, -5, -2, -3, -4)]
    assert sorted(expected) == sorted(c.free)
    c.free[:] = expected
    c.reclaim([c.rare])
    assert c.rare not in c.free
    return F
