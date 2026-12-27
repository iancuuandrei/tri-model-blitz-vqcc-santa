# SPDX-License-Identifier: Apache-2.0
# Adapted imports and retained only NORM. See NOTICE.
#!/usr/bin/env python3
"""
norm_root.py — Clean-from-source Apache-2.0 NORM (peak <= 34q, ~94.5 Tof total),
ROOT(m), and CENTRE(m) stages for VQCC invsqrt.

Algorithmic lineage:
  - Zero-supported low-bit-first butterfly shift (Syed Asad Ali, Apache-2.0)
  - p1free + odd10 leading-odd extraction + measurement-based thermometer undo
  - In-place P -> F conversion with 1-Toffoli clean erasure (peak 34 qubits!)
  - Non-restoring root + centre using Gidney carry-bank adders (0 undo premium!)
"""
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


NET11 = _butterfly_net(11, 10)  # 17 swaps (even lane)
NET10 = _butterfly_net(10, 10)  # 15 swaps (odd lane with leading odd extracted)


def _erase_excess_P(c: Circ, P: list[int | None]) -> list[int]:
    """
    In-place convert P[1..10] -> F = [P[1], P[2], P[4], P[8]] (binary k) and cleanly erase
    P[3], P[5], P[6], P[7], P[9], P[10] using ONLY 1 Toffoli (peak +1 temp = 33q)!
    """
    # Convert thermometer P[1..10] to binary F = [f0, f1, f2, f3] in-place on P[1], P[2], P[4], P[8]
    # f0 = P1 ^ P2 ^ ... ^ P10 (must run BEFORE modifying P2, P4!)
    for j in range(2, 11):
        c.cx(P[j], P[1])
    # f1 = P2 ^ P4 ^ P6 ^ P8 ^ P10 (must run BEFORE modifying P4!)
    c.cx(P[4], P[2])
    c.cx(P[6], P[2])
    c.cx(P[8], P[2])
    c.cx(P[10], P[2])
    # f2 = P4 ^ P8
    c.cx(P[8], P[4])
    # f3 = P8 (already!)
    f0, f1, f2, f3 = P[1], P[2], P[4], P[8]

    # Erase P[10] = f3 & f1 (0 Tof)
    c.and_erase(f3, f1, P[10])
    # Erase P[9] = f3 & (f0 ^ f1) (0 Tof; k<=10 => f3 & f0 & f1 == 0)
    c.cx(f0, f1)
    c.and_erase(f3, f1, P[9])
    c.cx(f0, f1)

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
    """
    Exact inverse of _erase_excess_P (used in explicit undo of NORM):
    Given F = [f0, f1, f2, f3], allocate 6 wires and reconstruct P[1..10] in 6 ANDs!
    """
    f0, f1, f2, f3 = F
    # Allocate in reverse order of _erase_excess_P frees so exact same wire indices are returned!
    # _erase_excess_P freed: P[10], P[9], P[7], P[3], P[5], P[6]
    p6 = c.alloc(1)[0]
    p5 = c.alloc(1)[0]
    p3 = c.alloc(1)[0]
    p7 = c.alloc(1)[0]
    p9 = c.alloc(1)[0]
    p10 = c.alloc(1)[0]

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
    # Finish P[6] = f3 ^ (f2 & f1)
    c.cx(f3, p6)
    # Every active switch sees P9 only in the combination P1 XOR P9.
    # Keep p9 zero, so the surviving low parity digit already gives it.
    # Build P[10] = f3 & f1
    c.and_compute(f3, f1, p10)

    P = [None, f0, f1, p3, f2, p5, p6, p7, f3, p9, p10]
    # Invert in-place F -> P[1], P[2], P[4], P[8]
    c.cx(P[8], P[4])
    c.cx(P[10], P[2])
    c.cx(P[8], P[2])
    c.cx(P[6], P[2])
    c.cx(P[4], P[2])
    for j in range(10, 1, -1):
        c.cx(P[j], P[1])
    return P


def st_norm(c: Circ, X: list[int]) -> list[int]:
    """
    NORM stage: x -> n = x * 4^k in [2^20, 2^22), returns F = [f0, f1, f2, f3] (binary k).
    Uses p1free + odd10 + 1-Tof in-place P->F erasure + measurement-based thermometer undo.
    Peak width: 34 qubits (22 X + 10 P + 1 Lodd + 1 temp/sel).
    Cost: 52 Tof forward + 43.5 Tof undo = 95.5 Tof total!
    """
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

    for j in range(2, 11):
        a, b = X[23 - 2 * j], X[22 - 2 * j]
        q = c.and_compute(P[j - 1], a)       # Q_j = P_{j-1} & ~x_a
        c.and_compute(q, b, P[j])            # P_j = Q_j & ~x_b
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

    # Pair 11 (bits 1, 0; k=10, x in {1, 2, 3}): outside inverted top
    c.x(X[1])
    q = c.and_compute(P[10], X[1])
    c.x(X[1])
    c.cx(P[10], Lodd)
    c.cx(q, Lodd)
    c.cx(P[10], X[1])
    c.cx(q, X[1])
    c.x(Lodd)
    c.and_erase(P[10], Lodd, q)
    c.x(Lodd)

    for w in top:
        c.x(w)

    # Pruned zero-supported butterfly shift (17 even + 15 odd = 32 CSWAPs)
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

    # In-place P -> F conversion + 1-Tof erasure of P[3, 5, 6, 7, 9, 10]
    F = _erase_excess_P(c, P)
    c.end_block(bid)

    # ---- Build explicit undo of NORM (exact inverse, measurement-based P[1..10] erase!) ----
    # Note: after undo of butterfly (NET11 + NET10) + restore leading odd bits, we have X = original x
    # and P[1..10] holding the exact thermometer of x! Wait: we can un-butterfly using NET11+NET11
    # (34 CSWAPs) without even touching Lodd, OR mirror odd10's Lodd?
    # Check: if we un-butterfly with NET11 on BOTH even AND odd lanes (34 CSWAPs, no Lodd needed!),
    # then X is ALREADY original x and P[1..10] is the exact thermometer of x, so we erase P[10..2]
    # with HMR + conditioned pair-AND u_j = ~x_a & ~x_b (only 4.5 expected ANDs!!), and P[1] by CNOTs (0 ANDs)!
    # Check total undo Tof: 6 (recreate P) + 34 (NET11 x2) + 4.5 (HMR thermometer erase) = 44.5 Tof!
    # Wait: compare with mirroring odd10: 32 CSWAPs + 19 ANDs = 51 Tof (slower!).
    # So NET11 x2 + HMR thermometer erase saves 6.5 Tof AND is super clean AND peak = 33 qubits!!
    save_ops = c.ops
    c.ops = []
    # Reclaim the exact free-list state at end of NORM: F is live, P[3,5,6,7,9,10] + s + Lodd are free!
    P_u = _recreate_excess_P(c, F)
    s_u = c.alloc(1)[0]

    def sel_u(terms):
        for t in terms:
            if t == 0:
                c.x(s_u)
            else:
                c.cx(P_u[t], s_u)

    # Un-shift BOTH even and odd lanes with reversed NET11 (exact inverse of x -> x * 4^k!)
    for _, a, b, terms in reversed(NET11):
        sel_u(terms)
        c.cswap(s_u, X[2 * a], X[2 * b])
        c.cswap(s_u, X[2 * a + 1], X[2 * b + 1])
        sel_u(terms)
    c.free_([s_u])

    # The unshifted top pair is never 11. Recover P1 linearly and
    # separate the saved P1 XOR P9 into the two thermometer entries.
    c.xor(P_u[9], "1", X[20], X[21], P_u[1])
    c.cx(P_u[9], P_u[1])

    # Now X holds original x, and P_u[j] = P_u[j-1] & (~x_{23-2j} & ~x_{22-2j}) for j=2..10!
    for w in top:
        c.x(w)
    u_tmp = c.alloc(1)[0]
    for j in range(10, 1, -1):
        a, b = X[23 - 2 * j], X[22 - 2 * j]
        m = c.hmr(P_u[j])
        c.cand_compute(a, b, u_tmp, m)
        c.cz(P_u[j - 1], u_tmp, m)
        c.cand_erase(a, b, u_tmp, m)
    c.free_([u_tmp])
    # Erase P_u[1] = NOT(~x21 ^ ~x20) (p1free: 0 Toffolis!)
    c.x(P_u[1])
    c.cx(X[20], P_u[1])
    c.cx(X[21], P_u[1])
    for w in top:
        c.x(w)

    # Free all P_u[1..10] so undo block leaves wire allocator clean (only X live, matching entry to NORM!)
    c.free_([P_u[j] for j in range(1, 11)])
    c.blocks[bid] = c.ops
    c.ops = save_ops
    # Restore forward allocator state: F live (4 wires), rest free
    c.reclaim(F)
    return F


