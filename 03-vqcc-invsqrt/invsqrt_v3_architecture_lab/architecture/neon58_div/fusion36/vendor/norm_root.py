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
    # Besides the four binary bits, only three pairwise products are needed.
    # P7 = f3 XOR f0*f1*f2 for classes 0..9, even after the small recode.
    # Their span contains the control of each switch on its live classes.
    U = [f0, f1, f2, f3, c.and_compute(f0, f1), c.and_compute(f0, f2), c.and_compute(f1, f2)]
    c.fold_e_phase = c.bit()
    c.z(f3, c.fold_e_phase)
    c.cz(f0, U[6], c.fold_e_phase)

    # Per-lane switches in forward order. The last two columns give
    # U indices for a parity control and records to receive the change.
    # A before/after CNOT pair saves the XOR difference of either endpoint.
    # "hm" is a single parity accumulated from both lanes.
    routes = (
        (
            [0, 7, [0], []],
            [2, 5, [0], []],
            [4, 3, [0], []],
            [6, 1, [0], ['a8']],
            [8, 9, [0, 5], ['a2', 'a6']],
            [0, 4, [2], ['a7']],
            [0, 8, [0, 1, 2, 3, 4, 5], []],
            [0, 10, [0, 1, 4, 5], ['a6']],
            [2, 6, [0, 1, 2], []],
            [2, 8, [1], []],
            [2, 10, [2, 3, 4, 6], ['a8']],
            [4, 6, [1], []],
            [1, 3, [0, 1], ['hm']],
            [5, 7, [0, 1], []],
            [1, 5, [0, 1, 2], []],
            [1, 9, [1, 2, 3, 6], []],
            [3, 7, [0, 2], []],
        ),
        (
            [7, 3, [2, 4], ['b8']],
            [9, 1, [1, 2, 3, 6], []],
            [9, 5, [0, 1, 2, 4], []],
            [5, 3, [0, 1], ['b7', 'b8', 'hm']],
            [9, 7, [1], []],
            [4, 0, [1, 2], []],
            [6, 2, [2], ['hm']],
            [4, 2, [1], ['b6']],
            [8, 0, [1, 2, 3, 6], []],
            [8, 6, [0, 1], []],
            [10, 0, [0, 1, 5, 6], ['b2', 'b8']],
            [10, 2, [0, 2, 3], ['b8', 'hm']],
            [2, 1, [0, 5], []],
            [4, 5, [0, 6], ['hm']],
            [6, 9, [0], []],
            [8, 7, [0], []],
            [10, 3, [0], ['b7', 'b8', 'hm']],
        ),
    )
    aux = {k: c.alloc()[0] for k in ('a6', 'a7', 'a8', 'b2', 'hm', 'b7', 'b8')}

    def switch(lane, a, b, q, records):
        y = X[2 * a + lane]
        for k in records:
            c.cx(y, aux[k])
        c.cswap(q, y, X[2 * b + lane])
        for k in records:
            c.cx(y, aux[k])

    for lane, route in enumerate(routes):
        for i in range(16, -1, -1):
            # Postpone disjoint switches until two records have been released.
            if (lane == 0 and i == 4) or (lane == 1 and i in (5, 6, 7)):
                continue
            a, b, indices, records = route[i]
            q = U[indices[0]]
            for j in indices[1:]:
                c.cx(U[j], q)
            switch(lane, a, b, q, records)
            for j in indices[1:]:
                c.cx(U[j], q)
    c.cx(X[7], aux['b8'])

    # P_i = [inverse class >= i]. Q_i = P_i XOR P3 for odd i >=5,
    # Q_i = P_i for even i. The last row initially gives Q9 XOR P1.
    transform = (
        (6, 4), (6, 3), (6, 1), (6, 0), (5, 6), (5, 2), (6, 5),
        (4, 6), (4, 2), (4, 0), (6, 4), (3, 6), (3, 5), (3, 0),
        (2, 6), (2, 4), (2, 0), (1, 6), (6, 1), (0, 6), (6, 0),
    )
    for u, v in transform:
        c.cx(U[u], U[v])
    q = dict(zip(('2', '4', '5', '6', '7', '8', '9'), U))
    c.xor(q['9'], "1", X[20], X[21])
    # Each expression is the sign bit of the indicated measured value,
    # as a polynomial of degree at most two on reachable states. Numeric
    # labels are Q wires, x labels are physical data positions at this cut.
    # The first two repairs refer to a partially unshifted word. In a8, hm
    # has yet to receive the odd switch at index 6.
    repairs = {
        'p9': '4 4*x12 5 5*b8 8 8*a8 8*x5 a8*b8',
        'a8': (
            '1*x12 1*x2 2*x12 2*x2 4*b7 4*x2 5*x10 5*x14 5*x2 6*hm 6*x5 6*x6 7*x10 7*x12 '
            '8*x2 8*x4'
        ),
        'b8': '1*x7 2*b7 2*x17 2*x7 4*x13 5*b7 6*x9 7*x7 8*x5 x7',
        'p8': '6 6*7 6*b7 7*a7 a7 a7*b7',
        'a7': '1*a6 4*x0 4*x8 5*x0 5*x6 5*x8 6*x0 6*x6 7*x0 7*x6 7*x8',
        'b7': (
            '1*x5 1*x7 2*b6 2*x1 2*x3 4*b6 4*hm 4*x3 5*hm 5*x1 5*x5 5*x8 6*hm 6*x1 6*x5 '
            '6*x8 7*x7 7*x8'
        ),
        'p7': '1*a6 4 4*5 5 6 6*b6 a6*b6',
        'a6': '1*x16 6*x8 x16',
        'b6': '2*x1 2*x5 4*x1 4*x5 6*x9',
        'hm': (
            '1*x1 1*x12 1*x8 1*x9 2*b6 2*x12 2*x2 2*x3 2*x5 2*x6 2*x7 2*x8 2*x9 4*a6 4*x3 '
            '5*b6 5*x1 5*x8 6*x1 6*x2 6*x6 7*x15 7*x2 7*x6 7*x7 7*x8'
        ),
    }
    def erase(name):
        wire = q[name[1:]] if name[0]=='p' else aux[name]
        m = c.hmr(wire)
        def loc(k):
            if k[0] == 'x': return X[int(k[1:])]
            return q[k] if k.isdecimal() else aux[k]
        for term in repairs[name].split():
            if '*' in term:
                a, b = term.split('*')
                c.cz(loc(a), loc(b), m)
            else:
                c.z(loc(term), m)
        c.free_([wire])

    erase('p9')
    q['1'] = c.alloc()[0]
    c.xor(q['1'], "1", X[20], X[21])
    erase('a8')
    aux['b6'] = c.alloc()[0]
    for i, terms in ((7, '2468'), (6, '48'), (5, '26')):
        a, b, _, records = routes[1][i]
        control = q[terms[0]]
        for j in terms[1:]:
            c.cx(q[j], control)
        switch(1, a, b, control, records)
        for j in terms[1:]:
            c.cx(q[j], control)
    erase('b8')
    # The remaining even switch acts only on classes 0, 1, 2. P1 XOR P2
    # is the required control there. Higher classes have 0 at both ends.
    aux['a2'] = c.alloc()[0]
    c.cx(q['2'], q['1'])
    switch(0, 8, 9, q['1'], ('a2', 'a6'))
    c.cx(q['2'], q['1'])
    c.cx(X[16], aux['a2'])
    c.cx(X[18], aux['a2'])
    c.cx(X[16], aux['a6'])
    for name in ('p8', 'a7', 'b7', 'hm', 'p7', 'a6', 'b6'):
        erase(name)

    # At class 2, a2 and b2 are the leading bits. Their OR is one.
    # Above class 2 they vanish. Below it their product is zero.
    # Thus (a2 XOR P2) * (b2 XOR P2) = P3, without storing P3.
    # Only the P6 and P4 sign corrections may need the actual wire.
    # Their independent outcomes use it with probability 3/4.
    a, b = aux['a2'], aux['b2']
    c.cx(q['2'], a)
    c.cx(q['2'], b)
    z = q['6']
    m6 = c.hmr(z)
    c.cand_compute(a, b, z, m6)
    c.cx(z, q['5'])
    c.x(X[10]); c.x(X[11])
    c.ccz(q['5'], X[10], X[11], m6)
    c.x(X[10]); c.x(X[11])
    c.cx(z, q['5'])

    # Q5 = P5 XOR P3. The second term costs a CZ on the two records.
    m5 = c.hmr(q['5'])
    c.cz(a, b, m5)
    c.x(X[12]); c.x(X[13])
    c.ccz(q['4'], X[12], X[13], m5)
    c.x(X[12]); c.x(X[13])
    m4 = c.hmr(q['4'])
    c.x(X[14]); c.x(X[15])
    c.push_cond(m6)
    c.ccz(z, X[14], X[15], m4)
    c.pop_cond()
    # If m6 was set, the P4 correction is already complete.
    c.bit_store0(m4, m6)
    c.push_cond(m4)
    c.ccx(a, b, z)
    c.ccz(z, X[14], X[15])
    c.pop_cond()
    c.x(X[14]); c.x(X[15])

    # Now z = (m6 OR original_m4) AND P3. The retained classical
    # bits m6 and m4 are disjoint, so only one CZ repair can fire.
    prior = [m6, m4]
    tag = c.hmr(z)
    for m in prior:
        c.push_cond(m)
        c.cz(a, b, tag)
        c.pop_cond()
    c.free_([z, q['4'], q['5']])
    c.cx(q['2'], a)
    c.cx(q['2'], b)
    h = c.hmr(a)
    for x in (X[16], X[18]):
        c.z(x, h)
        c.cz(q['1'], x, h)
    c.cz(q['2'], X[16], h)
    h = c.hmr(b)
    c.cz(q['1'], X[1], h)
    c.cz(q['2'], X[1], h)
    c.cz(q['2'], X[17], h)
    c.free_([a, b])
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
