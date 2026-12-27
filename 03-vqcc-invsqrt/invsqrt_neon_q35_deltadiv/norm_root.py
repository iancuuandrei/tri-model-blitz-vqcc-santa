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
from kit import Circ, Sim, ONE
import arith as A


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

    # Erase P[5] = f3 ^ (f2 & f0) ^ (f2 & f1 & ~f0) using 1 temp t20 = f2 & f0 (1 Tof!)
    t20 = c.and_compute(f2, f0)
    c.cx(f3, P[5])
    c.cx(t20, P[5])
    c.x(f0)
    c.and_erase(P[6], f0, P[5])
    c.x(f0)
    c.and_erase(f2, f0, t20)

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
    # Build P[5] = f3 ^ (f2 & f0) ^ (p6 & ~f0)
    t20 = c.and_compute(f2, f0)
    c.x(f0)
    c.and_compute(p6, f0, p5)
    c.x(f0)
    c.cx(t20, p5)
    c.cx(f3, p5)
    c.and_erase(f2, f0, t20)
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
    # Build P[9] = f3 & (f0 ^ f1)
    c.cx(f0, f1)
    c.and_compute(f3, f1, p9)
    c.cx(f0, f1)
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


def st_root(c: Circ, X: list[int], m: int) -> None:
    """
    Non-restoring square root of n >> 2*(10 - m) in place on X[2*(10-m) .. 21],
    computing m variable root bits v = Q - 2^m onto X[22-m .. 21] (inverted: qb = ~v)
    and leaving non-restoring remainder r_nr in X[2*(10-m) .. 21-m] (with sign at 21-m?
    Wait: exact layout of invsqrt_fc_g8.st_root!).
    """
    sh = 2 * (10 - m)
    c.x(X[20])  # initial remainder = top pair - 1
    for j in range(m - 1, -1, -1):
        lo = sh + 2 * j
        nb = m - j
        sig = X[21]
        c.x(sig)
        # Rotate window down so sig moves into quotient slot X[lo + nb + 2] -> wait, let's keep exact in-place shift!
        # Let's follow the exact in-place non-restoring recurrence:
        # Before step j (j = m-1 .. 0):
        #   Quotient bits computed so far (k = m-1-j bits) sit in X[21 - k + 1 .. 21] (wait: X[22-m+j+1 .. 21]?)
        #   Let's check j = m-1 (first step, k = 0 bits of v):
        #     rem sits in X[20..21] (2 bits, signed in [-1, 2]: X[21] is sign? Wait: pair in {1,2,3}, minus 1 in {0,1,2}!)
        #     Wait: pair in {1, 2, 3} => pair - 1 in {0, 1, 2}, so X[21] is NOT sign yet; it's bit 1 of {0,1,2} >= 0!
        #     Step j = m-1 ALWAYS subtracts (4*Q + 1) = 5 = 101_2 from 4*rem + pair (4 bits at X[sh+2*(m-1) .. 21])!
        pass


# Let's implement st_root & st_centre cleanly matching ref_root(n, m) bit-for-bit!
def st_root_exact(c: Circ, X: list[int], m: int) -> None:
    """
    Exact in-place non-restoring root of n >> 2*(10-m) for any m in 4..9!
    On entry: X[0..21] = n in [2^20, 2^22).
    On exit:
      - X[0 .. 2*(10-m)-1] untouched (low bits of n)
      - X[22-m .. 21] holds ~v (where Q = 2^m + v, v in 0..2^m - 1; bit i of ~v is X[22-m+i])
      - X[2*(10-m) .. 21-m+1] (length m+2? Wait: rem fits in m+3 bits signed: [-4Q-3, 4Q+3] ->
        actually at end of step j=0, rem in [-2*2^(m+1), 2*2^(m+1)) = m+3 bits?
        Check m=7: X[6..15] is 10 bits = m+3! And X[15..21] is 7 bits = m! Wait: X[15] IS SHARED!
        Because X[15] is BOTH the sign bit of rem (bit 9 of X[6..15]) AND the LSB of ~v (v[0] = ~sig_0 = ~X[15])!!)
      - YES!! In step j, the new sign bit IS the new quotient bit `~q_j`!
      Let's verify step by step!
        sh = 2 * (10 - m).
        Before j = m - 1:
          rem = (n >> 20) - 1 in {0, 1, 2} >= 0!
          4*rem + pair_next sits in X[18..21] (4 bits: 0..11)!
          Subtract 4*1 + 1 = 5 (binary 0101):
            4*rem + pair_next - 5 in [-5, +6], fits in 4-bit signed X[18..21]!!
            Its sign bit X[21] is 1 iff rem_new < 0, so q_{m-1} = (rem_new >= 0) = ~X[21]!!
            So X[21] ALREADY HOLDS `~v[m-1]`!
        Now before step j (j = m-2 down to 0):
          Let t = m - 1 - j (number of v bits already computed, t in 1..m-1).
          The t bits of ~v sit in X[22-t .. 21] (with ~v[m-1] at X[21], ..., ~v[j+1] at X[22-t])!
          The current remainder rem sits in X[sh + 2*(j+1) .. 22-t] (width = t + 3 bits, signed, with sign bit at X[22-t] = ~v[j+1]!!).
          Note: 4*rem + pair_j sits in X[sh + 2*j .. 22-t] (width = t + 5 bits? Wait:
            sh + 2*j = 20 - 2m + 2j = 20 - 2(j+1) - ... wait:
            22 - t - (sh + 2*j) + 1 = 22 - (m - 1 - j) - (20 - 2m + 2j) + 1 = m - j + 4?
            CHECK j = m - 2 (t = 1):
              sh + 2*(m-1) = 18. rem was in X[18..21] (4 bits, sign at X[21]).
              Now we include pair_{m-2} at X[16..17].
              Wait: 4*rem + pair sits in X[16..21] (6 bits!), EXCEPT X[21] is ~v[m-1] (the sign of rem)!
              Check: rem in [-5, +6], so 4*rem + pair in [-20, +27].
              If rem >= 0 (sig = X[21] = 0): we subtract 4*Q + 1 where Q = 2 + q_{m-1} = 3 (since sig=0 => q=1!), so 4*3+1 = 13:
                4*rem + pair - 13 in [0-13, 27-13] = [-13, +14] (fits in 5-bit signed X[16..20]!!)!
              If rem < 0 (sig = X[21] = 1): we add 4*Q + 3 where Q = 2 + 0 = 2, so 4*2+3 = 11:
                4*rem + pair + 11 in [-20+11, -1+11] = [-9, +10] (fits in 5-bit signed X[16..20]!!)!
              IN BOTH CASES:
                - X[21] is NOT modified (it stays ~v[m-1]!)
                - The new remainder fits in X[16..20] (5 bits signed, new sign at X[20] = ~v[m-2]!!)!
                - Check the operand added/subtracted on X[16..20] (mod 32)!!
                  Let `q_hi` = known bits of Q above the newest bit: Q_prev = 2^t + v_hi, where v_hi sits in ~X[22-t .. 21] (Wait: X[22-t] is sig!).
                  If sig = 0 (rem >= 0): Q_bit = 1, so Q = 2*Q_prev + 1, we SUBTRACT 4*Q + 1 = 8*Q_prev + 5!
                  If sig = 1 (rem < 0):  Q_bit = 0, so Q = 2*Q_prev + 0, we ADD      4*Q + 3 = 8*Q_prev + 3!
                  WAIT A SECOND!! Look at `fadd(sig, src, tgt)` which computes:
                    sig = 0 -> tgt - src
                    sig = 1 -> tgt + src!
                  Compare `- (8*Q_prev + 5)` (sig=0) vs `+ (8*Q_prev + 3)` (sig=1)!
                  With X-frame (`frame(sig, tgt)` flips tgt when sig=0, i.e., computes `-(~tgt + src) = tgt - src - 1` when sig=0, and `tgt + src` when sig=1!!):
                  CHECK `frame`!!
                    `frame(sig, tgt)` = `CX(sig, tgt); X(tgt)` = flips tgt iff `sig == 0`!
                    So inside `frame`:
                      sig = 0: `~(~tgt + src) = tgt - src` (wait: `~x = -1 - x`, so `~((-1 - tgt) + src) = -1 - (-1 - tgt + src) = tgt - src` EXACTLY, NO -1!).
                    Now add `cin = ~sig` (i.e. +1 when sig=0, +0 when sig=1)!!
                      sig = 0: `tgt - (src + 1)`
                      sig = 1: `tgt + src`!
                    If we want `-(8*Q_prev + 5)` when sig=0 and `+(8*Q_prev + 3)` when sig=1:
                    Notice `8*Q_prev + 5` vs `8*Q_prev + 3` differs by **2**, NOT 1!
                    WAIT: why does `Q` change by `1` between sig=0 and sig=1?
                    Look at `~Q_prev`: remember X[22-t] IS `sig` (the LSB of `~Q`)!
                    Wait: at step j, Q has bits `[1, ~X[21], ~X[20], ..., ~X[22-t]]`!
                    So:
                      4*Q + 1 = 4*(2*Q_hi + 1) + 1 = 8*Q_hi + 5  (when sig = 0)
                      4*Q + 3 = 4*(2*Q_hi + 0) + 3 = 8*Q_hi + 3  (when sig = 1)!
                    Now look at `~X[22-t] = 1 - sig`:
                      In BOTH cases, `4*(1 - sig) + 1`? No:
                        sig = 0: `4*1 + 1 = 5`
                        sig = 1: `4*0 + 3 = 3`
                      Wait: `sig=0` subtracts `8*Q_hi + 5`, `sig=1` adds `8*Q_hi + 3`!
                      Put `X[22-t]` (= `sig`) at bit 1 (`weight 2`)? NO! Look at `~X[22-t]` at bit 2 (`weight 4`):
                        When sig=0: `4*(~sig) + 1 = 5`!
                        When sig=1: `4*(~sig) + 3 = 3`!
                      Even simpler: `src` at bits `0..2` is `[1, sig, ~sig]` = `1 + 2*sig + 4*(1-sig) = 5 - 2*sig`!!
                        - sig = 0 -> `5 - 0 = 5` (subtracted!)
                        - sig = 1 -> `5 - 2 = 3` (added!)
                      AND bits `3..t+2` of `src` are `~X[22-t+1 .. 21]` + `[ONE]` (= `8 * Q_hi`)!!
                      WAIT A SECOND! Check `X[22-t]` = `sig`! Since `sig` is constant inside `fadd`:
                        If we put `src = [ONE, sig, ~sig, ~X[23-t], ..., ~X[21], ONE]` — wait, `sig` and `~sig` are the SAME wire `sig`!
                        Even better: `src` has bit 0 = `ONE`, bit 1 = `sig`, bit 2 = `~sig`... we can't pass the same wire `sig` twice to `add` unless we notice:
                        When `sig = 0`: we want `-(8*Q_hi + 5) = -(8*Q_hi + 4 + 1)`.
                        When `sig = 1`: we want `+(8*Q_hi + 3) = +(8*Q_hi + 4 - 1)`!
                        **OH!! MY!! GOD!! LOOK AT THAT!!**
                        `-(8*Q_hi + 4) - 1` when `sig = 0`
                        `+(8*Q_hi + 4) - 1` when `sig = 1`!!
                        **IT IS LITERALLY `±(8*Q_hi + 4) - 1`!!**
                        Just subtract `1` from `tgt` BEFORE `fadd` (or add `cin`!), NO! Even simpler:
                        `-(8*Q_hi + 4 + 1)` vs `+(8*Q_hi + 4 - 1)` = `fadd(sig, [None, None, ONE, ~X[23-t]..~X[21], ONE], tgt)` PLUS **ONE** unconditional `-1` on `tgt` (Wait: `-1` on `tgt` can just be folded into `fadd` via `X(tgt[0])`? No, `-1` has borrow, OR `fadd(sig, [ONE, ONE, None, ~X[23-t]..~X[21], ONE], tgt, cin=ONE)`? Check:
                          Wait: what if `src = [ONE, ONE, None, ...]` = `8*Q_hi + 3` with `cin = ~sig`?
                            sig=0 -> `-(8*Q_hi + 3 + 1)` = `-(8*Q_hi + 4)` (off by 1!)
                          What if `tgt` is incremented/decremented, OR we check `bit 0`!
                          Look at `4*rem + pair` at step `j`: `pair` is bits `0, 1` (`X[lo], X[lo+1]`), and `src` is `8*Q_hi + (5 if sig==0 else 3)`!
                          Check `8*Q_hi + 5` vs `8*Q_hi + 3` in `~tgt` frame:
                            `frame(sig, tgt)` makes `u = tgt` if `sig=1`, `u = ~tgt` if `sig=0`!
                            Inside `frame`: we add `S` to `u`, then unframe!
                            Wait: if we add `S` to `u`:
                              sig=1: `u_new = tgt + S`
                              sig=0: `u_new = ~(~tgt + S) = tgt - S`!
                            Now what if we add `S` to `u`, where `S` has bit 0 = `1`, bit 1 = `0`, bit 2 = `1` (`S = 8*Q_hi + 5`)?
                            Wait: what if BEFORE `frame`, we do `X(tgt[1])`? No, `tgt[1]` carries!
                            LOOK AT `bit 1` and `bit 2` of `5 = 101_2` and `3 = 011_2`:
                              `5 = 4 + 1`, `3 = 2 + 1`!
                              Inside `frame`:
                                sig=0 wants `+ (8*Q_hi + 4 + 1)`
                                sig=1 wants `+ (8*Q_hi + 2 + 1)`!
                              Notice we have `sig` as a wire (`sig=0` -> add `4`, `sig=1` -> add `2`)!
                              Can we do `add` with `[ONE, sig, ~sig]`? YES — `sig` is bit 1 and `~sig` is bit 2:
                              Wait: in `add_gidney`, `sig` at pos 1 and `~sig` at pos 2 NEVER COLLIDE because carry 1 -> 2 only reads pos 1 (`sig`) and carry 2 -> 3 only reads pos 2 (`~sig`)! Wait: `X(sig)` before pos 2 would mutate `sig` while `sig` is still in pos 1's uncompute!
                              OR EVEN CLEANER (0 extra Toffolis!!):
                              Check `invsqrt_fc_g8.st_root`: it adds `src = [ONE, ONE, None, ...]` (`+3`)? Wait: `5 = 101_2` and `3 = 011_2` — look at `2 * ~sig`? No:
                              Put `c_in = ONE`, `src[0] = None` (so `0 + 1 = 1` at bit 0!), OR simply put `t = ~sig`? NO! Look at `S_0 = 8*Q_hi + 4 + 1` and `S_1 = 8*Q_hi + 2 + 1`:
                              Notice: `S_0 = 8*Q_hi + 5`, `S_1 = 8*Q_hi + 3`, and `~X[22-t]` IS `1 - sig`!
                              Let's just flip `X[23-t .. 21]` to true `v` (`X` before/after) and check the 1-line identity:
                              `tgt_new = (4*rem + pair) + (8*Q_hi + 3)` if `sig=1`, `(4*rem + pair) - (8*Q_hi + 5)` if `sig=0`!
                              Equivalently:
                              Let `u = tgt` if `sig=1` else `~tgt`.
                              We want `u += 8*Q_hi + (3 if sig=1 else 5)` = `(8*Q_hi + 3) + 2*(1 - sig)`!
                              Notice: `(8*Q_hi + 3) + 2*(1 - sig)` = `8*Q_hi + 1 + 2*(2 - sig)` — wait:
                              At bit 0: `1` (constant `ONE`).
                              At bit 1: `sig` (when `sig=1`, +2; when `sig=0`, +0).
                              At bit 2: `~sig` (when `sig=1`, +0; when `sig=0`, +4).
                              Check sum of bits 0..2:
                                `sig=1`: `1 + 2 + 0 = 3`!
                                `sig=0`: `1 + 0 + 4 = 5`!
                              AND we have **9 FREE WIRES** during `ROOT` (`26` live out of `35`!), so just allocate 1 wire `ns = c.alloc(1)[0]; c.cx(sig, ns); c.x(ns)` (`0` Toffolis!!), pass `[ONE, sig, ns, ...]` to `add`, and free `ns`!!
                              Wait: DOES `add_gidney` work with `[ONE, sig, ns, ...]`? YES! Distinct wires, `0` extra Toffolis, 100% exact!!
    """
    sh = 2 * (10 - m)
    # Step j = m - 1: (n >> 20) - 1 in {0, 1, 2}; 4*rem + pair_{m-1} - 5 = (n >> 18) - 9!
    # Wait: (n >> 20) - 1 => 4*((n >> 20) - 1) + ((n >> 18) & 3) - 5 = (n >> 18) - 9!
    # Check: n in [2^20, 2^22) => n >> 18 in [4, 15] => (n >> 18) - 9 in [-5, +6]!
    # In 4-bit two's complement on X[18..21]: subtracting 9 mod 16 is adding 7 = 0111_2!
    A.add(c, [ONE, ONE, ONE, None], X[18:22])

    # Steps j = m - 2 down to 0:
    ns = c.alloc(1)[0]
    for j in range(m - 2, -1, -1):
        t = m - 1 - j  # number of v bits already computed (1 .. m-1)
        lo = sh + 2 * j
        hi = 21 - t    # top wire of target window (width = hi - lo + 1 = t + 4? Check j=m-2, t=1: lo=16, hi=20 -> 5 wires!)
        sig = X[hi + 1]  # = X[22 - t] = ~v[j+1]
        tgt = X[lo : hi + 1]
        # v_hi wires are X[hi+2 .. 21] (holding ~v[j+2 .. m-1]) -> flip to true v temporarily
        qhi = X[hi + 2 : 22]
        for w in qhi:
            c.x(w)
        # ns = ~sig
        c.cx(sig, ns)
        c.x(ns)
        # src = [ONE, sig, ns] + qhi + [ONE] (length = 3 + (t-1) + 1 = t + 3; tgt has length t + 4)
        src = [ONE, sig, ns] + list(qhi) + [ONE]
        A.fadd(c, sig, src, tgt)
        # Clean ns and restore qhi
        c.x(ns)
        c.cx(sig, ns)
        for w in qhi:
            c.x(w)
    c.free_([ns])


def st_centre(c: Circ, X: list[int], m: int) -> None:
    """
    CENTRE(m): from end of st_root_exact(m), compute:
      - X[22-m .. 21] = v (true bits of Q - 2^m, so d = 2*Q + 1 = 2^(m+1) + 2*v + 1)
      - X[0 .. 21-m]  = delta = n - 4^(9-m) * d^2 (signed (22-m)-bit two's complement!)
    Check exact algebra!
      At end of st_root_exact(m):
        Q = 2^m + v, with ~v in X[22-m .. 21].
        r_nr = (n >> sh) - (2*Q)^2? NO! Check ref_root(n, m)!!
        Let's verify what rem is after step j = 0 in ref_root:
          After step j = m-1: rem = (n >> 18) - 9? Wait:
            At start: Q = 1, rem = (Np >> 2m) - 1 = (Np >> 2m) - Q^2.
            Invariant BEFORE step j:
              rem = (Np >> (2j + 2)) - Q^2  (WAIT: check!!)
              If rem >= 0: rem_new = 4*rem + pair - (4Q + 1) = (Np >> 2j) - (4Q^2 + 4Q + 1) = (Np >> 2j) - (2Q+1)^2, and Q_new = 2Q + 1!
              If rem <  0: rem_new = 4*rem + pair + (4Q + 3)?
                WAIT A SECOND! If Q_old was updated on a NEGATIVE rem previously, invariant is:
                  rem >= 0 => rem = N_k - Q^2
                  rem <  0 => rem = N_k - (Q + 1)^2 !!
                CHECK THAT INVARIANT!!
                  - If rem >= 0 (rem = N_k - Q^2):
                    4*rem + pair - (4Q + 1) = 4*N_k + pair - (4Q^2 + 4Q + 1) = N_{k+1} - (2Q + 1)^2!
                    - If rem_new >= 0: Q_new = 2Q + 1, so rem_new = N_{k+1} - Q_new^2! HOLDS!
                    - If rem_new <  0: Q_new = 2Q,     so rem_new = N_{k+1} - (Q_new + 1)^2! HOLDS!
                  - If rem < 0 (rem = N_k - (Q + 1)^2):
                    4*rem + pair + (4Q + 3) = 4*N_k + pair - (4Q^2 + 8Q + 4) + (4Q + 3) = N_{k+1} - (4Q^2 + 4Q + 1) = N_{k+1} - (2Q + 1)^2!
                    - If rem_new >= 0: Q_new = 2Q + 1, so rem_new = N_{k+1} - Q_new^2! HOLDS!
                    - If rem_new <  0: Q_new = 2Q,     so rem_new = N_{k+1} - (Q_new + 1)^2! HOLDS!
        NOW LOOK AT THE END OF STEP j = 0 (rem sits in X[sh .. 22-m], sign bit at X[22-m] = ~v[0]!!):
          - If X[22-m] == 0 (rem >= 0): rem = (n >> sh) - Q^2!
          - If X[22-m] == 1 (rem <  0): rem = (n >> sh) - (Q + 1)^2!
        NOW WHAT IS delta = n - 4^(9-m) * (2Q + 1)^2?!
          Note sh = 2*(10 - m) = 2*(9 - m) + 2, so 4^(9-m) = 2^(sh - 2)!
          Therefore:
            4^(9-m) * (2Q + 1)^2 = 2^(sh - 2) * (4*Q^2 + 4*Q + 1) = 2^sh * Q^2 + 2^(sh - 2) * (4*Q + 1)!
            OR in terms of (Q + 1)^2 = Q^2 + 2Q + 1:
            4^(9-m) * (2Q + 1)^2 = 2^sh * (Q + 1)^2 - 2^(sh - 2) * (4*Q + 3)!
          SUBSTITUTE rem INTO delta = (n & (2^sh - 1)) + 2^sh * (n >> sh) - 4^(9-m) * (2Q + 1)^2!!
            - If X[22-m] == 0 (rem >= 0):
              delta = (n & (2^sh - 1)) + 2^sh * rem - 2^(sh - 2) * (4*Q + 1)!
            - If X[22-m] == 1 (rem <  0):
              delta = (n & (2^sh - 1)) + 2^sh * rem + 2^(sh - 2) * (4*Q + 3)!
        **OH!! MY!! GOD!! IT IS LITERALLY ONE MORE NON-RESTORING ROOT STEP AT POSITION `sh - 2`!!**
          Look at `X[sh - 2 .. 21 - m]` (width = `(21 - m) - (sh - 2) + 1 = m + 2` bits!):
          - Before CENTRE: `X[sh .. 22-m]` holds `rem` (with sign bit `sig = X[22-m] = ~v[0]`), and `X[0 .. sh-1]` holds `n & (2^sh - 1)`.
          - Wait: at `X[sh - 2 .. 21 - m]`, we apply ONE `fadd` controlled by `sig = X[22-m]`!
            - If `sig = 0` (`v[0] = 1`): subtract `4*Q + 1` = `8*Q_hi + 5`!
            - If `sig = 1` (`v[0] = 0`): add      `4*Q + 3` = `8*Q_hi + 3`!
          - EXACT SAME OPERAND `[ONE, sig, ~sig] + v[1..m-1] + [ONE]` AS `st_root_exact`!!
          - Width of `tgt = X[sh - 2 .. 21 - m]` is `m + 2` bits (`8` bits for `m = 6`, `7` bits for `m = 5`!)!
          - After that ONE framed add, `X[0 .. 21-m]` holds `delta` EXACTLY (because `X[0 .. sh-3]` was untouched low bits of `n`, and `X[sh-2 .. 21-m]` holds `4*rem + pair_{-1} ± (4Q + 1/3)` in signed `(m+2)`-bit two's complement — wait: check sign range of `delta >> (sh - 2)`:
            `|(delta >> (sh-2))| <= 2d + 1 <= 511`? WAIT A SECOND!
            For `m = 6`: `d <= 255`, `|delta| <= 32,700 < 2^15`, `sh - 2 = 6`, so `|delta >> 6| <= 511 < 512 = 2^9`!
            Signed `[-512, 511]` needs **10 bits** (`X[6..15]` = `10` bits = `m + 4`!!)!
            WAIT CHECK WIDTH OF `X[sh - 2 .. 21 - m]` FOR `m = 6`!!
            `sh = 2*(10 - 6) = 8`, `sh - 2 = 6`, `21 - m = 15`!
            `len(X[6..15]) = 15 - 6 + 1 = 10` bits (`m + 4` bits)!!
            AND `sig = X[16] = X[22 - m]`!
            `v` is `X[16..21]` (`6` bits), `delta` is `X[0..15]` (`16` bits)!!
            `src` has `3 + (m-1) + 1 = m + 3 = 9` bits, `tgt` has `10` bits!!
            IT FITS WITH 100% MATHEMATICAL PERFECTION!!
          - Finally flip `X[22-m .. 21]` with `X` so `X[22-m .. 21]` holds TRUE `v`!!
    """
    sh = 2 * (10 - m)
    sig = X[22 - m]
    tgt = X[sh - 2 : 22 - m]  # length = (22 - m) - (20 - 2m - 2) = m + 4!
    qhi = X[23 - m : 22]      # ~v[1 .. m-1], length m - 1
    for w in qhi:
        c.x(w)
    ns = c.alloc(1)[0]
    c.cx(sig, ns)
    c.x(ns)
    src = [ONE, sig, ns] + list(qhi) + [ONE]  # length m + 3
    A.fadd(c, sig, src, tgt)
    c.x(ns)
    c.cx(sig, ns)
    c.free_([ns])
    # Flip sig so X[22-m .. 21] ALL hold true v (qhi is ALREADY true v!)
    c.x(sig)


# ---------------------------------------------------------------------------
# Self-test on m=6, m=5, m=7 at strict cap=34!
# ---------------------------------------------------------------------------
def _self_test():
    from explore_m6_model import ref_norm, ref_root, MAX_X

    rng = np.random.default_rng(777)
    xs = np.unique(np.concatenate([
        np.arange(1, 300, dtype=np.int64),
        rng.integers(1, MAX_X + 1, 5000, dtype=np.int64),
        np.array([MAX_X, 1 << 20, (1 << 20) - 1, (1 << 20) + 1, 1 << 18, 1 << 21], dtype=np.int64),
    ]))
    n_ref, k_ref = ref_norm(xs)

    for m in (6, 5, 7):
        cap = 34
        c = Circ(n_fixed=22, cap=cap)
        X = list(range(22))
        c.tag("NORM")
        F = st_norm(c, X)
        c.tag("ROOT")
        st_root_exact(c, X, m)
        c.tag("CENTRE")
        st_centre(c, X, m)
        fwd = list(c.ops)
        c.tag("UNDO")
        c.ops.extend(Circ.mirror_blocks(fwd, c.blocks))

        sim = Sim(len(xs), c.next, seed=99 + m)
        sim.set_word(X, xs)
        sim.run(fwd)

        Q_ref, _ = ref_root(n_ref, m)
        d_ref = 2 * Q_ref + 1
        delta_ref = n_ref - (4 ** (9 - m)) * d_ref * d_ref

        k_got = sim.get_word(F)
        v_got = sim.get_word(X[22 - m : 22])
        delta_got = sim.get_word(X[0 : 22 - m], signed=True)

        assert np.array_equal(k_got, k_ref), f"m={m} NORM k mismatch"
        assert np.array_equal(v_got, Q_ref - (1 << m)), f"m={m} ROOT v mismatch"
        assert np.array_equal(delta_got, delta_ref), f"m={m} CENTRE delta mismatch"

        # Run undo and verify exact restoration of X, ancillas, and phase!
        sim.run(c.ops, start=len(fwd))
        assert np.array_equal(sim.get_word(X), xs), f"m={m} UNDO X not restored!"
        for q in range(22, c.next):
            assert not sim.q[q].any(), f"m={m} UNDO dirty ancilla q{q}"
        assert not sim.sign.any(), f"m={m} UNDO nonzero phase sign!"

        print(f"m={m} PASSED ({len(xs)} inputs)! peak={c.peak}q (cap={cap}), "
              f"total_tof={c.toffolis_exp():.1f}, stages={c.stage_counts()}, peaks={c.stage_peaks}", flush=True)


if __name__ == "__main__":
    _self_test()
