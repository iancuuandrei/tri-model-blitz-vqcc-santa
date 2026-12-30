# SPDX-License-Identifier: Apache-2.0
# Derived from the normalization primitives credited in NOTICE.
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
    c.and_erase(f3, f0, P[9])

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


def _recreate_excess_P(c: Circ, F: list[int]) -> list[int | None]:
    """Synthesize a shift-equivalent basis with P1 xor P9 (k in 0..9)."""
    f0, f1, f2, f3 = F
    p6 = c.alloc(1)[0]
    p5 = c.alloc(1)[0]
    p3 = c.alloc(1)[0]
    p7 = c.alloc(1)[0]
    p9 = None

    # Build P[6] = f2 & f1
    c.and_compute(f2, f1, p6)
    # Fusion: use p6 on the second factor and as an affine term.
    c.cx(p6, f2)
    c.and_compute(f2, f0, p5)
    c.cx(p6, f2)
    c.cx(p6, p5)
    c.cx(f3, p5)
    # Build P[3] = f3 ^ f2 ^ (~f2 & f1 & f0)
    c.cx(p6, f1)
    c.and_compute(f1, f0, p3)
    c.cx(p6, f1)
    c.cx(f2, p3)
    c.cx(f3, p3)
    # Build P[7] = f3 ^ (p6 & f0)
    c.and_compute(p6, f0, p7)
    c.cx(f3, p7)
    c.fold_e_phase = c.bit()
    c.z(p7, c.fold_e_phase)
    # Finish P[6] = f3 ^ (f2 & f1)
    c.cx(f3, p6)
    # Leave P[1] equal to P1 XOR P9. No separate P9 is needed.

    P = [None, f0, f1, p3, f2, p5, p6, p7, f3, p9]
    c.cx(P[8], P[4])
    c.cx(P[8], P[2])
    c.cx(P[6], P[2])
    c.cx(P[4], P[2])
    for j in range(8, 1, -1):
        c.cx(P[j], P[1])
    return P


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
            c.zp(q, 1 << 61)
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

    # Reverse both lanes with independent 17-switch networks.
    save_ops = c.ops
    c.ops = []
    f0, f1, f2, f3 = F
    # Un-inject SMALL_N to x << 18 (so x=1,2,3 shift down by k=9 in NET11 and X[20]=X[21]=0!).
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

    P_u = _recreate_excess_P(c, F)
    # Fold p10 = [x <= 3] into P_u[1] (= P1 ^ [4<=x<=15] -> P1 ^ [1<=x<=15]),
    # then erase p10 = ~X[20] & ~X[21] with 0 Toffolis (every x >= 4 has X >= 2^20)!
    c.cx(p10, P_u[1])
    c.x(X[20]); c.x(X[21])
    c.and_erase(X[20], X[21], p10)
    c.x(X[21]); c.x(X[20])
    # The inverse shift has six spare wires if the switch controls are
    # formed in place and P9 is retired via the P1 XOR P9 wire.
    # Record selected switch differences. Each record is a linear form
    # on the reachable data in that shift class. At a saved boundary t,
    # their product is the sum of leading products for classes in D.
    routes = (
        [(0, 7, [1, 2, 3, 4, 5, 6, 7, 8]), (2, 5, [1, 2, 3, 4, 5, 6, 7, 8]), (4, 3, [1, 2, 3, 4, 5, 6, 7, 8]), (6, 1, [1, 2, 3, 4, 5, 6, 7, 8]), (8, 9, [1, 2, 3, 4, 5, 6, 7, 8]), (0, 4, [4, 8]), (0, 8, [1, 6, 7]), (0, 10, [1]), (2, 6, [1, 3, 4, 5, 7, 8]), (2, 8, [2, 4, 6, 8]), (2, 10, [3, 6, 7]), (4, 6, [2, 4, 6]), (1, 3, [1, 3, 5, 8]), (5, 7, [1, 3, 5, 7]), (1, 5, [1, 3, 4, 5, 7, 8]), (1, 9, [2]), (3, 7, [1, 2, 3, 5, 6, 7, 8])],
        [(7, 3, [3, 7, 8]), (9, 1, [2]), (9, 5, [1, 5]), (5, 3, [1, 3, 5, 7]), (9, 7, [2, 4, 6, 8]), (4, 0, [2, 6]), (6, 2, [4, 8]), (4, 2, [2, 4, 6, 8]), (8, 0, [2]), (8, 6, [1, 3, 5, 7]), (10, 0, [1]), (10, 2, [1, 2, 3]), (2, 1, [1, 2, 3, 4, 5, 6, 7, 8]), (4, 5, [1, 2, 3, 4, 5, 6, 7, 8]), (6, 9, [1, 2, 3, 4, 5, 6, 7, 8]), (8, 7, [1, 2, 3, 4, 5, 6, 7, 8]), (10, 3, [1, 2, 3, 4, 5, 6, 7, 8])],
    )
    # Each entry holds t, D and two lists (switch indices, raw taps, row masks).
    cert = (
        (2, [2], [([4], [8, 9], [768, 0, 256]), ([10], [], [0, 1, 256])]),
        (6, [6], [([4, 7], [8], [256, 0, 0, 0, 0, 0, 16]), ([7], [], [0, 0, 5, 5, 0, 0, 16])]),
        (7, [7], [([5], [], [0, 0, 0, 0, 17, 8, 17, 8]), ([3, 16], [], [0, 12, 10, 129, 0, 0, 0, 8])]),
        (8, [4, 8], [([3, 10], [], [0, 66, 0, 194, 64, 34, 0, 10, 4]), ([0, 3, 10, 11, 16], [3], [8, 0, 258, 0, 64, 0, 16, 0, 4])]),
    )
    # Six lines for four quadratic repairs. Delay disjoint switches
    # until the P9 repair releases its two accumulators.
    late = ((4,), (5,6,7))
    aux = {tp:c.alloc()[0] for tp in ((2,1),(6,0),(7,0),(7,1),(8,0),(8,1))}

    def switches(defer):
        for lane,route in enumerate(routes):
            for i in range(len(route)-1,-1,-1):
                if (i in late[lane]) != defer: continue
                a,b,terms = route[i]
                if defer and lane==0:
                    # After P9 is retired, (8,9) only sees k=0,1,2.
                    terms=[1,2]
                q=P_u[terms[0]]
                for j in terms[1:]: c.cx(P_u[j],q)
                w=X[2*a+lane]
                for t,_,pair in cert:
                    if i in pair[lane][0]: c.cx(w,aux[t,lane])
                c.cswap(q,w,X[2*b+lane])
                for t,_,pair in cert:
                    if i in pair[lane][0]: c.cx(w,aux[t,lane])
                for j in terms[1:]: c.cx(P_u[j],q)
            for t,_,pair in cert:
                if defer != (t!=8): continue
                for j in pair[lane][1]: c.cx(X[2*j+lane],aux[t,lane])

    def pay(t,m,rows=None):
        # The saved product is the sum of the two-bit leading products
        # on D. On these classes each saved bit is exactly the leading bit.
        # Only classes <t can have an extra nonzero single factor.
        _,D,pair=next(x for x in cert if x[0]==t)
        a,b=aux[t,0],aux[t,1]
        c.cz(a,b,m)
        for s in D:
            c.z(P_u[s],m)
            if s!=t: c.z(P_u[s+1],m)
            for z in (a,b):
                c.cz(P_u[s],z,m)
                if s!=t: c.cz(P_u[s+1],z,m)
        for lane,q in enumerate((a,b)):
            tag=c.hmr(q)
            prev=0
            for s,row in enumerate(pair[lane][2] if rows is None else rows[lane]):
                for i in range(11):
                    if (prev^row)>>i&1:
                        if s: c.cz(P_u[s],X[2*i+lane],tag)
                        else: c.z(X[2*i+lane],tag)
                prev=row
        c.free_([a,b])

    switches(False)
    z=P_u[1]
    c.xor(z,"1",X[20],X[21])
    m=c.hmr(z)
    c.xor(z,"1",X[20],X[21])
    # Masks now refer to positions at the delayed-switch boundary.
    pay(8,m,[[0, 66, 0, 194, 64, 34, 0, 10, 4], [8, 0, 258, 0, 4, 0, 4, 0, 4]])
    for tp in ((2,0),(6,1)): aux[tp]=c.alloc()[0]
    switches(True)
    for t in range(7,0,-1):
        m=c.hmr(P_u[t+1])
        if (t,0) in aux:
            pay(t,m)
        else:
            a,b=X[20-2*t],X[21-2*t]
            c.x(a); c.x(b)
            c.ccz(P_u[t],a,b,m)
            c.x(b); c.x(a)
    c.xor(P_u[1],"1",X[20],X[21])
    c.free_(P_u[1:9])
    c.blocks[bid] = c.ops
    c.ops = save_ops
    c.reclaim(F)
    return F
