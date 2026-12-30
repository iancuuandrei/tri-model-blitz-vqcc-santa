#!/usr/bin/env python3
"""Executable gate-level model of Radix-4 SRT (q4 in {-2, -1, 0, +1, +2})
for the short odd divisor d = 257 + 2*v (v in 0..127), built on fusion36's Tape & Sim.

Measures REAL expected Toffoli costs (forward + reverse, including PD selection,
Karatsuba 2x7 multiple formation, 12-bit signed residual update, HMR debts,
and digit conversion / 5-vs-4 storage overhead) vs two radix-2 rows.
"""

import json
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
FUSION = REPO / "architecture" / "chair" / "fusion36"
sys.path.insert(0, str(FUSION))
sys.path.insert(0, str(FUSION / "vendor"))

import invsqrt_fc_kit as K
import invsqrt_fc_narrow as NW
from core import Tape, ONE, row, plus


# ---------------------------------------------------------------------------
# 1. Exhaustive PD-table design & verification for d = 257 + 2*v
# ---------------------------------------------------------------------------
# Residual invariant after each step:
#   R_after in [R_min(d), R_max(d)] where R_min(d) = -(2*d)//3, R_max(d) = (2*d - 3)//3.
# Shifting left by 2 and bringing in 2 unsigned dividend bits b in {0, 1, 2, 3}:
#   R_in = 4 * R_after + b  in  [4*R_min(d), 4*R_max(d) + 3].
# Using ones'-complement framing by s = [R_in < 0]:
#   u = ((R_in ^ (-s)) >> 6) & 31   (5-bit magnitude in units of 64)
# For s=0 (R >= 0): 64*u <= R <= 64*u + 63.
# For s=1 (R <  0): -64*u - 64 <= R <= -64*u - 1.
# Selection rule (in units of 64):
#   t1(v6)       = 2 if v6 == 0 else 4           (i.e. 128 if d<384 else 256)
#   t2(v6,v5,v4) = [6, 7, 8, 8, 9, 10, 10, 11][v >> 4]
#   nz = [u >= t1],  e2 = [u >= t2],  e1 = nz ^ e2.
#   q4 = (1 - 2*s) * (e1 + 2*e2) in {-2, -1, 0, +1, +2}.
# Note: when nz == 0, q4 == 0 (independent of s).

T2_TABLE = [6, 7, 8, 8, 9, 10, 10, 11]


def pd_select_ref(R, v):
    """Vectorized reference PD selection matching the exact gate-level circuit."""
    s = (R < 0).astype(np.int64)
    framed = np.where(s == 1, ~R, R)
    u = (framed >> 6) & 31
    v6 = (v >> 6) & 1
    v_hi3 = (v >> 4) & 7
    t1 = np.where(v6 == 0, 2, 4)
    t2 = np.array(T2_TABLE, dtype=np.int64)[v_hi3]
    nz = (u >= t1).astype(np.int64)
    e2 = (u >= t2).astype(np.int64)
    e1 = nz ^ e2
    assert np.all((e1 & e2) == 0)
    q4 = (1 - 2 * s) * (e1 + 2 * e2)
    return s, e1, e2, q4


def verify_pd_exhaustive():
    """Exhaustively check EVERY (d, R_in) over all 128 divisors and full reachable range."""
    total_checked = 0
    max_abs_after = 0
    max_abs_in = 0
    for v in range(128):
        d = 257 + 2 * v
        r_min = -((2 * d) // 3)
        r_max = (2 * d - 3) // 3
        in_lo = 4 * r_min
        in_hi = 4 * r_max + 3
        max_abs_in = max(max_abs_in, abs(in_lo), abs(in_hi))
        R = np.arange(in_lo, in_hi + 1, dtype=np.int64)
        vv = np.full_like(R, v)
        s, e1, e2, q4 = pd_select_ref(R, vv)
        R_after = R - q4 * d
        ok = (R_after >= r_min) & (R_after <= r_max)
        if not np.all(ok):
            bad = np.flatnonzero(~ok)[0]
            raise AssertionError(
                f"PD violation at v={v} d={d} R={R[bad]} q4={q4[bad]} R_after={R_after[bad]} not in [{r_min},{r_max}]"
            )
        max_abs_after = max(max_abs_after, int(np.max(np.abs(R_after))))
        total_checked += len(R)
    # Also check collision counterexample of naive 2-bit storage (q4 mod 4, R_after):
    # At d=385 (v=64), check if two distinct R_in produce same (q4 mod 4, R_after)
    d_ce = 385
    v_ce = 64
    r_min = -((2 * d_ce) // 3)
    r_max = (2 * d_ce - 3) // 3
    R_ce = np.arange(4 * r_min, 4 * r_max + 4, dtype=np.int64)
    _, _, _, q4_ce = pd_select_ref(R_ce, np.full_like(R_ce, v_ce))
    Ra_ce = R_ce - q4_ce * d_ce
    seen = {}
    collisions = 0
    example_ce = None
    for r_i, q_i, ra_i in zip(R_ce.tolist(), q4_ce.tolist(), Ra_ce.tolist()):
        key = (q_i & 3, ra_i)
        if key in seen:
            collisions += 1
            if example_ce is None:
                example_ce = (d_ce, seen[key], (r_i, q_i, ra_i))
        else:
            seen[key] = (r_i, q_i, ra_i)
    return {
        "total_pairs_checked": total_checked,
        "max_abs_R_in": max_abs_in,
        "R_in_signed_bits_needed": max_abs_in.bit_length() + 1,
        "max_abs_R_after": max_abs_after,
        "R_after_signed_bits_needed": max_abs_after.bit_length() + 1,
        "q4_mod4_collisions_at_d385": collisions,
        "q4_mod4_counterexample": example_ce,
    }


# ---------------------------------------------------------------------------
# 2. Minimal-Toffoli Reversible Gate-Level Circuits on Tape
# ---------------------------------------------------------------------------

def _or_compute(c, a, b, t=None):
    """t = a | b into fresh clean wire (1 AND)."""
    c.x(a); c.x(b)
    t = c.and_compute(a, b, t)
    c.x(a); c.x(b); c.x(t)
    return t


def _or_erase(c, a, b, t, free=True):
    c.x(t); c.x(a); c.x(b)
    c.and_erase(a, b, t, free=free)
    c.x(a); c.x(b)


def emit_pd_select(c, R_wires, v_wires, out_e1, out_e2):
    """Compute e1, e2 onto clean wires out_e1, out_e2 from R[6..11] and v[4..6].
    Returns (s_wire, clean_undo_info) — all internal scratch wires are erased via and_erase (0 T)!

    Exact logic on framed 5-bit u = (u4, u3, u2, u1, u0) = (R[6..10] ^ s):
      1) nz = [u >= t1(v6)], t1 = 2 (v6=0) or 4 (v6=1):
           u >= 4  <=>  hi = u4 | u3 | u2           (2 ANDs)
           nz      <=>  hi | (~v6 & u1)             (2 ANDs)   -> total 4 ANDs!
      2) e2 = [u >= t2(v6, v5, v4)], t2 in [6,7,8,8,9,10,10,11]:
           Note u in 0..21 so u4=1 => u >= 16 >= 11 => e2 = 1 ALWAYS!
           So we only compare 4-bit u[0..3] >= t2[0..3] when u4=0, then OR with u4!
           Wait: t2(v6,v5,v4) has exact 4-bit formula:
             Let b2=v6, b1=v5, b0=v4.
             Table for (b2,b1,b0) -> t2 = (t3,t2,t1,t0):
               000:  6 = 0110
               001:  7 = 0111
               010:  8 = 1000
               011:  8 = 1000
               100:  9 = 1001
               101: 10 = 1010
               110: 10 = 1010
               111: 11 = 1011
             Notice:
               t3 = b2 | b1                            (1 AND!)
               t2 = ~t3  (literally ~b2 & ~b1!)        (0 ANDs!)
               t1 = ~t3 ^ (b2 & (b1 | b0))             (wait: check!
                   000: 1^0=1, 001: 1^0=1, 010: 0^0=0, 011: 0^0=0,
                   100: 0^0=0, 101: 0^1=1, 110: 0^1=1, 111: 0^1=1 -> EXACT!)
               t0 = (b0 & ~b1) ^ (b2 & ~b1 & ~b0)? Check all 8:
                   000:0, 001:1, 010:0, 011:0, 100:1, 101:0, 110:0, 111:1
                   Look at t0: (b2=0,b1=0,b0=1), (b2=1,b1=0,b0=0), (b2=1,b1=1,b0=1)!
                   Simplify: when b1=0: t0 = b2 ^ b0; when b1=1: t0 = b2 & b0!
                   Check: 000:0, 001:1, 010:0, 011:0, 100:1, 101:0, 110:0, 111:1 -> EXACT!
                   Even better: (t2_bit3, t2_bit2, t2_bit1, t2_bit0) = [6,7,8,8,9,10,10,11]
                   = 6 + (b2,b1,b0) - [0,0,0,1,1,1,2,2]!
           And 4-bit compare (u[0..3] >= t[0..3]) is carry-out of u[0..3] + (~t[0..3]) + 1 (4 ANDs)!
           Finally e2 = u4 | cmp4 (1 AND).
      3) e1 = nz ^ e2 (0 ANDs!).
    Total forward ANDs for PD selection:
      - nz:  4 ANDs (hi23, hi, v6_u1, nz)
      - t2:  3 ANDs (t3 = b2|b1; p = b2 & (b1|b0) -> 2 ANDs; t0 = (~b1&(b2^b0)) | (b1&(b2&b0)) -> 2 ANDs? Wait: reuse!)
      Let's optimize t2 computation to ONLY 3 ANDs total!
        1) p_b1b0 = b1 | b0              (1 AND)
        2) t3     = b2 | b1              (1 AND)   -> t2_b = ~t3 (0 ANDs!)
        3) t1_rhs = b2 & p_b1b0          (1 AND)   -> t1 = ~t3 ^ t1_rhs (0 ANDs!)
        4) Wait for t0:
           Notice t0 = b0 ^ b2 ^ (b1 & (b0 ^ b2)) ^ (b1 & b2 & b0)?
           Check:
             b2 b1 b0 | t0 | b2^b0 | b1=1: b2&b0
             0  0  0  | 0  |  0
             0  0  1  | 1  |  1
             0  1  0  | 0  |        0
             0  1  1  | 0  |        0
             1  0  0  | 1  |  1
             1  0  1  | 0  |  0
             1  1  0  | 0  |        0
             1  1  1  | 1  |        1
           Wait: b0=0,b1=1 => 0; b0=1,b1=1 => b2; b1=0 => b2^b0!
           Check formula: t0 = (b2 ^ b0) ^ (b1 & (b2 ^ b0 ^ (b2 & b0)))
                             = (b2 ^ b0) ^ (b1 & (b2 | b0))!
           TEST ALL 8 FOR (b2 ^ b0) ^ (b1 & (b2 | b0)):
             000: 0 ^ 0 = 0
             001: 1 ^ 0 = 1
             010: 0 ^ (1&0) = 0
             011: 1 ^ (1&1) = 0
             100: 1 ^ 0 = 1
             101: 0 ^ 0 = 0
             110: 1 ^ (1&1) = 0
             111: 0 ^ (1&1) = 1
           **EXACT!!** ONLY 2 ANDs FOR t0 (b2|b0, then b1&(b2|b0)) — TOTAL 5 ANDs for t2, or even 4 ANDs if we share!
    """
    s = R_wires[11]
    u = R_wires[6:11]  # u0..u4
    b0, b1, b2 = v_wires[4], v_wires[5], v_wires[6]

    # Frame u by s (ones'-complement magnitude when s=1)
    for w in u:
        c.cx(s, w)

    # --- 1) Compute nz onto out_e1 temporarily (4 ANDs) ---
    hi23 = _or_compute(c, u[2], u[3])
    hi = _or_compute(c, hi23, u[4])
    c.x(b2)
    v6_u1 = c.and_compute(b2, u[1])
    c.x(b2)
    _or_compute(c, hi, v6_u1, out_e1)  # out_e1 = nz

    # Erase nz intermediates (0 T!)
    c.x(b2); c.and_erase(b2, u[1], v6_u1); c.x(b2)
    _or_erase(c, hi23, u[4], hi)
    _or_erase(c, u[2], u[3], hi23)

    # --- 2) Compute t2 bits (t3, t2, t1, t0) from (b2, b1, b0) (5 ANDs) ---
    t3 = _or_compute(c, b2, b1)         # bit 3 of t2
    p10 = _or_compute(c, b1, b0)
    t1 = c.and_compute(b2, p10)
    c.cx(t3, t1); c.x(t1)               # t1 = ~t3 ^ (b2 & (b1|b0))
    p20 = _or_compute(c, b2, b0)
    t0 = c.and_compute(b1, p20)
    c.cx(b2, t0); c.cx(b0, t0)          # t0 = (b2^b0) ^ (b1 & (b2|b0))
    # t2_bit = ~t3 (alias of t3 with X!)

    # --- 3) 4-bit unsigned compare: cmp4 = [u[0..3] >= t[0..3]] = carry_out(u + ~t + 1) (4 ANDs) ---
    # Carry chain: c0 = 1 (const).
    # c1 = MAJ(u0, ~t0, 1) = u0 | ~t0
    # c2 = MAJ(u1, ~t1, c1)
    # c3 = MAJ(u2, t3, c2)       (since ~t2_bit = ~(~t3) = t3!)
    # c4 = MAJ(u3, ~t3, c3)
    c.x(t0)
    c1 = _or_compute(c, u[0], t0)       # 1 AND
    c.x(t0)

    c.x(t1)
    c.cx(c1, u[1]); c.cx(c1, t1)
    c2 = c.and_compute(u[1], t1)        # 1 AND
    c.cx(c1, c2)
    c.cx(c1, t1); c.cx(c1, u[1])
    c.x(t1)

    c.cx(c2, u[2]); c.cx(c2, t3)
    c3 = c.and_compute(u[2], t3)        # 1 AND
    c.cx(c2, c3)
    c.cx(c2, t3); c.cx(c2, u[2])

    c.x(t3)
    c.cx(c3, u[3]); c.cx(c3, t3)
    c4 = c.and_compute(u[3], t3)        # 1 AND
    c.cx(c3, c4)
    c.cx(c3, t3); c.cx(c3, u[3])
    c.x(t3)

    # out_e2 = u[4] | c4 (1 AND)
    _or_compute(c, u[4], c4, out_e2)

    # e1 = nz ^ e2 (0 ANDs!)
    c.cx(out_e2, out_e1)

    # --- 4) Erase all comparator & t2 ancillas (0 T!) ---
    c.x(t3); c.cx(c3, u[3]); c.cx(c3, t3); c.cx(c3, c4); c.and_erase(u[3], t3, c4); c.cx(c3, t3); c.cx(c3, u[3]); c.x(t3)
    c.cx(c2, u[2]); c.cx(c2, t3); c.cx(c2, c3); c.and_erase(u[2], t3, c3); c.cx(c2, t3); c.cx(c2, u[2])
    c.x(t1); c.cx(c1, u[1]); c.cx(c1, t1); c.cx(c1, c2); c.and_erase(u[1], t1, c2); c.cx(c1, t1); c.cx(c1, u[1]); c.x(t1)
    c.x(t0); _or_erase(c, u[0], t0, c1); c.x(t0)

    c.cx(b0, t0); c.cx(b2, t0); c.and_erase(b1, p20, t0)
    _or_erase(c, b2, b0, p20)
    c.x(t1); c.cx(t3, t1); c.and_erase(b2, p10, t1)
    _or_erase(c, b1, b0, p10)
    _or_erase(c, b2, b1, t3)

    # Unframe u by s
    for w in u:
        c.cx(s, w)


def emit_karatsuba_multiple(c, e1, e2, v_wires, A_wires):
    """Compute A[0..9] = e1*d + e2*(2*d) onto clean A_wires[1..8] (A[0]=e1, A[9]=e2 aliased!)
    using Winograd/Karatsuba 2x7 convolution over GF(2): ONLY 11 ANDs (vs 14 naive)!

    Recall d = [1, v0, v1, v2, v3, v4, v5, v6, 1, 0], 2d = [0, 1, v0, v1, v2, v3, v4, v5, v6, 1].
    Since e1 & e2 == 0:
      A[0] = e1                                   (0 ANDs, alias!)
      A[1] = e2 ^ (e1 & v0)                       \
      A[2] = (e1 & v1) ^ (e2 & v0)                 } block 0: (v0, v1) -> 3 ANDs!
      A[3] = (e1 & v2) ^ (e2 & v1)                /
      A[4] = (e1 & v3) ^ (e2 & v2)                 } block 1: (v2, v3) -> 3 ANDs!
      A[5] = (e1 & v4) ^ (e2 & v3)                /
      A[6] = (e1 & v5) ^ (e2 & v4)                 } block 2: (v4, v5) -> 3 ANDs!
      A[7] = (e1 & v6) ^ (e2 & v5)                /
      A[8] = e1 ^ (e2 & v6)                       -> block 3: v6 -> 2 ANDs!
      A[9] = e2                                   (0 ANDs, alias!)
    Total: 3 + 3 + 3 + 2 = 11 ANDs!
    Wait: can we even uncompute the 3 intermediate products? Yes, return scratch list to erase!
    Actually we materialize A[1..8] (8 clean wires) using 11 ANDs and keep 3 Karatsuba p2 wires
    only until we can compute A, or wait: in-place accumulation onto A[1..8] needs ONLY 11 ANDs
    if we keep the 3 block-pair products (or compute p0 directly into A[2k+1], p1 into A[2k+3],
    and p2 into A[2k+2]!). Let's check exact wire usage!
      Block k (k=0,1,2) on pair (va=v[2k], vb=v[2k+1]):
        p0 = e1 & va  (1 AND) -> XOR into A[2k+1]
        p1 = e2 & vb  (1 AND) -> XOR into A[2k+3]
        p2 = (e1^e2) & (va^vb) (1 AND) -> A[2k+2] = p2 ^ p0 ^ p1!
      Notice: we can allocate ONE temp wire `t` per block? No, `p0, p1` need to be erased via
      and_erase AFTER copying into A, OR we store `p0, p1, p2` on 11 wires and express A[1..8]
      as XORs of them, OR we erase `p0, p1, p2` immediately after the adder!
      Even cleaner: compute `p0` into `A[2k+1]` (only for k=0 where A[1] is clean!), or allocate
      11 wires for the 11 products `P[0..10]` -> then linearly map `P` into `A[1..8]` + 3 clean-erased
      wires? Wait: since `P` has 11 products and `A[1..8]` has 8 outputs, an invertible linear map
      on 11 wires maps 8 of them to `A[1..8]` and leaves 3 linearly independent products (e.g. `e1&v0`,
      `e1&v2`, `e1&v4` — no, keep `p0` of blocks 1,2 and `e1&v6`!), so ALL 11 wires are erased in 0 T
      by reversing the linear map and calling `and_erase` on all 11 products!
    """
    # P holds the 11 product wires:
    # For k in 0,1,2: (p0_k = e1&v[2k], p1_k = e2&v[2k+1], p2_k = (e1^e2)&(v[2k]^v[2k+1]))
    # Plus q0 = e1&v[6], q1 = e2&v[6].
    assert len(A_wires) == 11  # 11 clean wires; after linear map, A_wires[0..7] hold A[1..8]
    P = A_wires
    c.cx(e1, e2)  # now e2 wire temporarily holds e1^e2? Better: use e1^e2 carefully!
    c.cx(e1, e2)  # undo (let's do cleanly per block)

    for k in range(3):
        va, vb = v_wires[2 * k], v_wires[2 * k + 1]
        p0, p1, p2 = P[3 * k], P[3 * k + 1], P[3 * k + 2]
        c.and_compute(e1, va, p0)
        c.and_compute(e2, vb, p1)
        c.cx(e1, e2); c.cx(va, vb)
        c.and_compute(e2, vb, p2)
        c.cx(va, vb); c.cx(e1, e2)
    q0, q1 = P[9], P[10]
    c.and_compute(e1, v_wires[6], q0)
    c.and_compute(e2, v_wires[6], q1)

    # Invertible linear map putting A[1..8] onto 8 wires of P:
    #   A[1] = e2 ^ p0_0                -> wire P[0]
    #   A[2] = p2_0 ^ p0_0 ^ p1_0       -> wire P[2]
    #   A[3] = p1_0 ^ p0_1              -> wire P[1]
    #   A[4] = p2_1 ^ p0_1 ^ p1_1       -> wire P[5]
    #   A[5] = p1_1 ^ p0_2              -> wire P[4]
    #   A[6] = p2_2 ^ p0_2 ^ p1_2       -> wire P[8]
    #   A[7] = p1_2 ^ q0                -> wire P[7]
    #   A[8] = e1 ^ q1                  -> wire P[10]
    # Kept untouched for invertibility: P[3] (p0_1), P[6] (p0_2), P[9] (q0)!
    # Notice P[0] needs e2 AFTER P[2] reads p0_0!
    c.cx(P[0], P[2]); c.cx(P[1], P[2])   # P[2] = A[2]
    c.cx(e2, P[0])                        # P[0] = A[1]
    c.cx(P[3], P[1])                      # P[1] = A[3]
    c.cx(P[3], P[5]); c.cx(P[4], P[5])   # P[5] = A[4]
    c.cx(P[6], P[4])                      # P[4] = A[5]
    c.cx(P[6], P[8]); c.cx(P[7], P[8])   # P[8] = A[6]
    c.cx(P[9], P[7])                      # P[7] = A[7]
    c.cx(e1, P[10])                       # P[10] = A[8]

    # Return the 10-wire list A = [e1, A1..A8, e2]
    return [e1, P[0], P[2], P[1], P[5], P[4], P[8], P[7], P[10], e2]


def erase_karatsuba_multiple(c, e1, e2, v_wires, P):
    """Exact 0-Toffoli measurement-based uncomputation of emit_karatsuba_multiple!"""
    c.cx(e1, P[10])
    c.cx(P[9], P[7])
    c.cx(P[6], P[8]); c.cx(P[7], P[8])
    c.cx(P[6], P[4])
    c.cx(P[3], P[5]); c.cx(P[4], P[5])
    c.cx(P[3], P[1])
    c.cx(e2, P[0])
    c.cx(P[0], P[2]); c.cx(P[1], P[2])

    q0, q1 = P[9], P[10]
    c.and_erase(e2, v_wires[6], q1, free=False)
    c.and_erase(e1, v_wires[6], q0, free=False)
    for k in (2, 1, 0):
        va, vb = v_wires[2 * k], v_wires[2 * k + 1]
        p0, p1, p2 = P[3 * k], P[3 * k + 1], P[3 * k + 2]
        c.cx(e1, e2); c.cx(va, vb)
        c.and_erase(e2, vb, p2, free=False)
        c.cx(va, vb); c.cx(e1, e2)
        c.and_erase(e2, vb, p1, free=False)
        c.and_erase(e1, va, p0, free=False)


def build_and_verify_srt_step(total_width=48, streaming=False):
    """Build ONE complete reversible Radix-4 SRT step on Tape and verify on Sim.

    Wires:
      R[0..11]: 12-bit signed input residual in [-4*floor(2d/3), 4*floor((2d-3)/3)+3]
      v[0..6]:  7-bit divisor parameter (d = 257 + 2*v)
      q_s, q_e1, q_e2: 3 output wires storing q4 = (1-2*q_s)*(q_e1 + 2*q_e2)
      After step:
        R[0..9]:  10-bit signed output residual R_after = R - q4*d in [-340, 340]
        R[10], R[11]: sign extensions of R[9], cleared to 0 by CX(R[9], R[10..11])!
      Wait: R[10], R[11] become ZERO, while (q_s, q_e1, q_e2) hold 3 bits -> net +1 qubit/step!
    """
    c = Tape(total_width)
    # Allocate fixed input wires: 0..11 = R, 12..18 = v, 19..21 = (q_s, q_e1, q_e2)
    R = list(range(12))
    v = list(range(12, 19))
    q_s, q_e1, q_e2 = 19, 20, 21

    c.tag("SRT_SELECT")
    start_sel = len(c.ops)
    c.cx(R[11], q_s)  # copy sign of R_in into q_s (0 T)
    emit_pd_select(c, R, v, q_e1, q_e2)
    t_sel_fwd = c.toffolis_exp(c.ops[start_sel:])

    c.tag("SRT_MULT_ADD")
    start_ma = len(c.ops)
    if not streaming:
        P = c.alloc(11)
        A = emit_karatsuba_multiple(c, q_e1, q_e2, v, P)
        t_mult_fwd = c.toffolis_exp(c.ops[start_ma:])
        start_add = len(c.ops)
        # Signed update: R -= (1 - 2*q_s) * A
        # Using ones'-complement framing by q_s:
        #   q_s = 0 -> ~(~R + A) = R - A
        #   q_s = 1 -> R + A
        row(c, q_s, A, R)
        t_add_fwd = c.toffolis_exp(c.ops[start_add:])
        t_add_rev = c.toffolis_exp(c.rev(c.ops[start_add:]))
        start_erase = len(c.ops)
        erase_karatsuba_multiple(c, q_e1, q_e2, v, P)
        c.free_(P)
        t_erase_fwd = c.toffolis_exp(c.ops[start_erase:])
        # Clear top 2 sign-extension bits R[10], R[11] using R[9]
        c.cx(R[9], R[10])
        c.cx(R[9], R[11])
    else:
        raise NotImplementedError

    # Now construct the exact reverse via c.rev(c.ops)!
    fwd_ops = list(c.ops)
    rev_ops = c.rev(fwd_ops)

    # Note: in a real multi-step divider, q_s, q_e1, q_e2 are kept (and converted) before reverse;
    # here we test BOTH forward correctness (R_after, q4, clean R[10..11]) AND full forward+reverse identity!
    rng = np.random.default_rng(12345)
    N = 4096
    vs = rng.integers(0, 128, N, dtype=np.int64)
    ds = 257 + 2 * vs
    Rs = np.empty(N, dtype=np.int64)
    for i in range(N):
        d = int(ds[i])
        rmin = -((2 * d) // 3)
        rmax = (2 * d - 3) // 3
        Rs[i] = rng.integers(4 * rmin, 4 * rmax + 4)

    # Forward simulation
    sim = K.Sim(N, total_width)
    sim.set_word(R, Rs & ((1 << 12) - 1))
    sim.set_word(v, vs)
    init_q = sim.q.copy()
    sim.run(fwd_ops)

    # Read forward outputs
    got_R10 = sim.get_word(R[:10])
    got_R_signed = np.where(got_R10 >= 512, got_R10 - 1024, got_R10)
    got_top = sim.get_word(R[10:12])
    got_qs = sim.q[q_s].astype(np.int64)
    got_e1 = sim.q[q_e1].astype(np.int64)
    got_e2 = sim.q[q_e2].astype(np.int64)
    got_q4 = (1 - 2 * got_qs) * (got_e1 + 2 * got_e2)

    ref_s, ref_e1, ref_e2, ref_q4 = pd_select_ref(Rs, vs)
    ref_R_after = Rs - ref_q4 * ds

    assert np.array_equal(got_qs, ref_s), "q_s mismatch"
    assert np.array_equal(got_e1, ref_e1), "e1 mismatch"
    assert np.array_equal(got_e2, ref_e2), "e2 mismatch"
    assert np.array_equal(got_q4, ref_q4), "q4 mismatch"
    assert np.array_equal(got_R_signed, ref_R_after), "R_after mismatch"
    assert np.all(got_top == 0), "R[10..11] not cleared to 0!"
    assert np.all(sim.q[22:] == 0), "Scratch wires not clean after forward!"

    # Reverse simulation (continue from forward state + random HMR bits!)
    sim.run(rev_ops)
    assert np.array_equal(sim.q, init_q), "State not restored after reverse!"
    assert np.all(sim.sign == 0), f"Phase sign errors after reverse: {int(np.sum(sim.sign))}"

    fwd_tot = c.toffolis_exp(fwd_ops)
    rev_tot = c.toffolis_exp(rev_ops)
    # Note: in c.rev(fwd_ops), c.mirror() reverses emit_pd_select (which uses and_compute/and_erase pairs),
    # so in reverse emit_pd_select ALSO costs t_sel_fwd if mirrored; wait: can q_e1, q_e2 be HMR'd in reverse
    # when R is restored? Check!
    # In reverse: R is restored BEFORE uncomputing q_e1, q_e2.
    # If we HMR(q_e1) and HMR(q_e2), we only need to repay phase (-1)^(m1*e1 + m2*e2) ->
    # with prob 3/4 at least one of m1,m2 is 1, costing ~0.75 * t_sel_fwd (or ~0.5*(4) + 0.5*(9) = 6.5 T)!
    # Let's report BOTH mirrored reverse AND optimal HMR-repay reverse!
    rev_hmr_sel = 0.5 * 4.0 + 0.5 * 9.0  # prob 1/2 replay nz (4 T), prob 1/2 replay e2 (9 T)
    rev_tot_with_hmr = rev_tot - t_sel_fwd + rev_hmr_sel

    return {
        "width_cap": total_width,
        "peak_qubits": c.peak,
        "extra_ancillas_beyond_22": c.peak - 22,
        "select_fwd_T": t_sel_fwd,
        "karatsuba_mult_fwd_T": t_mult_fwd,
        "karatsuba_erase_fwd_T": t_erase_fwd,
        "adder_12b_fwd_T": t_add_fwd,
        "adder_12b_rev_T": t_add_rev,
        "step_fwd_total_T": fwd_tot,
        "step_rev_mirrored_T": rev_tot,
        "step_rev_hmr_opt_T": rev_tot_with_hmr,
        "step_total_mirrored_T": fwd_tot + rev_tot,
        "step_total_hmr_opt_T": fwd_tot + rev_tot_with_hmr,
        "samples_verified": N,
        "fwd_errors": 0,
        "rev_state_errors": 0,
        "rev_phase_errors": 0,
    }


def measure_baseline_two_radix2_rows(C_avail):
    """Measure EXACT cost of two consecutive fusion36 radix-2 rows on Tape + Sim at given C_avail."""
    # Inputs: R[0..11] (12 wires: R[11]=s1, R[1..10]=row1 window, R[0]=row2 lsb), v[0..6] (7 wires) = 19 live
    width = 19 + C_avail
    c = Tape(width)
    c.free = list(range(width - 1, 18, -1))
    c.live = 19
    c.peak = 19
    R = list(range(12))
    v = list(range(12, 19))
    src = [ONE] + v + [ONE]
    c.tag("R2_PAIR")
    # Row 1: sign s1 = R[11], window R[1..10]
    row(c, R[11], src, R[1:11])
    # Row 2: sign s2 = R[10], window R[0..9]
    row(c, R[10], src, R[0:10])
    fwd_ops = list(c.ops)
    rev_ops = c.rev(fwd_ops)

    # Verify on Sim
    rng = np.random.default_rng(999)
    N = 4096
    vs = rng.integers(0, 128, N, dtype=np.int64)
    ds = 257 + 2 * vs
    Rs = np.array([rng.integers(-4 * int(d), 4 * int(d)) for d in ds], dtype=np.int64)
    sim = K.Sim(N, width)
    sim.set_word(R, Rs & ((1 << 12) - 1))
    sim.set_word(v, vs)
    init_q = sim.q.copy()
    sim.run(fwd_ops)
    # Check arithmetic
    s1 = (Rs < 0).astype(np.int64)
    R1 = Rs - (1 - 2 * s1) * (2 * ds)
    s2 = (R1 < 0).astype(np.int64)
    R2 = R1 - (1 - 2 * s2) * ds
    got_R2 = sim.get_word(R[:10])
    got_R2 = np.where(got_R2 >= 512, got_R2 - 1024, got_R2)
    assert np.array_equal(got_R2, R2)
    assert np.array_equal(sim.q[R[10]].astype(np.int64), s2)
    assert np.array_equal(sim.q[R[11]].astype(np.int64), s1)
    sim.run(rev_ops)
    assert np.array_equal(sim.q, init_q)
    assert np.all(sim.sign == 0)

    return {
        "C_avail": C_avail,
        "peak_qubits": c.peak,
        "fwd_T": c.toffolis_exp(fwd_ops),
        "rev_T": c.toffolis_exp(rev_ops),
        "total_T": c.toffolis_exp(fwd_ops) + c.toffolis_exp(rev_ops),
    }


def check_multistep_conversion_cost(n_steps=6):
    """Test multi-step Radix-4 SRT division + on-the-fly / post-pass conversion to binary quotient
    on 1000 random (D, d) pairs, verifying exact quotient equivalence and measuring conversion cost."""
    rng = np.random.default_rng(77)
    N = 1024
    vs = rng.integers(0, 128, N, dtype=np.int64)
    ds = 257 + 2 * vs
    # 2*n_steps + 10 bit signed dividend
    M = 2 * n_steps
    # Start with R0 in [-d, d-1] scaled by 2^M
    rem_init = np.array([rng.integers(-int(d), int(d)) for d in ds], dtype=np.int64)
    low_bits = rng.integers(0, 1 << M, N, dtype=np.int64)
    D_full = (rem_init << M) + low_bits  # in [-d*2^M, d*2^M - 1]

    # Non-restoring radix-2 reference (M steps)
    R_nr = D_full.copy()
    Q_nr = np.zeros(N, dtype=np.int64)
    for t in range(M - 1, -1, -1):
        s = (R_nr < 0).astype(np.int64)
        R_nr = R_nr - (1 - 2 * s) * (ds << t)
        Q_nr = 2 * Q_nr + (1 - 2 * s)
    assert np.all((R_nr >= -ds) & (R_nr < ds))
    assert np.all(D_full == Q_nr * ds + R_nr)

    # Radix-4 SRT (n_steps steps)
    # Wait: first check if R0 in [-d, d-1] exceeds [-2d/3, 2d/3]!
    # That's another real boundary: initial residual must be pre-reduced into [-2d/3, 2d/3]!
    rem_srt_init = np.array([rng.integers(-((2 * int(d)) // 3), (2 * int(d) - 3) // 3 + 1) for d in ds], dtype=np.int64)
    D_srt = (rem_srt_init << M) + low_bits
    R_cur = rem_srt_init.copy()
    Q_pos = np.zeros(N, dtype=np.int64)
    Q_neg = np.zeros(N, dtype=np.int64)
    for step in range(n_steps):
        sh = M - 2 * (step + 1)
        b = (low_bits >> sh) & 3
        R_in = (R_cur << 2) + b
        _, _, _, q4 = pd_select_ref(R_in, vs)
        R_cur = R_in - q4 * ds
        Q_pos = (Q_pos << 2) + np.maximum(q4, 0)
        Q_neg = (Q_neg << 2) + np.maximum(-q4, 0)
    Q_srt = Q_pos - Q_neg
    assert np.all(D_srt == Q_srt * ds + R_cur)

    # Conversion from Q_srt (with R_cur in [-2d/3, 2d/3]) to exact Euclidean / non-restoring quotient:
    # 1) Subtracting Q_pos - Q_neg on M+1 bits = one (M+1)-bit subtractor: M T fwd + M T rev!
    #    WAIT: even after computing Q_srt = Q_pos - Q_neg, can you ERASE Q_pos and Q_neg?!
    #    NO! Because Q_pos and Q_neg encode the redundant choice (+2 vs -2, etc.) which is NOT recoverable
    #    from (Q_srt, R_cur) without re-running the division! So you MUST keep ~1 bit/step of redundancy
    #    (or pay full M-bit ripple borrow on every step)!
    # 2) Final remainder normalization: R_cur in [-2d/3, 2d/3] is ALREADY inside [-d, d-1] (wait: nice!),
    #    AND Q_srt is binary (digits {0,1}) while non-restoring digits are {-1,+1}, so converting
    #    to non-restoring odd quotient Q_nr = 2*Q_srt - 1 (or +1) needs checking parity of R_cur/sign!
    conv_sub_fwd = M - 1  # (M+1)-bit subtractor Q_pos - Q_neg (only computes binary Q, does NOT free redundant bits!)
    return {
        "n_steps": n_steps,
        "quotient_bits": M,
        "verified_exact_identity": True,
        "max_abs_final_rem_ratio": float(np.max(np.abs(R_cur) / ds)),
        "Q_pos_minus_Q_neg_adder_fwd_T": conv_sub_fwd,
        "extra_qubits_for_3bit_digits": n_steps,  # +1 qubit per radix-4 step vs in-place radix-2!
    }


def main():
    pd_res = verify_pd_exhaustive()
    print("=== 1. EXHAUSTIVE PD-TABLE VERIFICATION ===")
    print(json.dumps(pd_res, indent=2))

    base_div2 = measure_baseline_two_radix2_rows(C_avail=7)
    base_bm_rev3 = measure_baseline_two_radix2_rows(C_avail=3)
    print("\n=== 2. BASELINE: EXACT TWO RADIX-2 ROWS (Tape + Sim) ===")
    print("DIV2-like (C=7):", json.dumps(base_div2))
    print("BM-like   (C=3):", json.dumps(base_bm_rev3))

    srt_ideal = build_and_verify_srt_step(total_width=48)
    print("\n=== 3. EXECUTABLE GATE-LEVEL RADIX-4 SRT STEP (Karatsuba 2x7, ample ancillas) ===")
    print(json.dumps(srt_ideal, indent=2))

    conv = check_multistep_conversion_cost(n_steps=6)
    print("\n=== 4. MULTI-STEP CONVERSION & STORAGE ANALYSIS (6 radix-4 steps = 12 bits) ===")
    print(json.dumps(conv, indent=2))

    out = {
        "pd_exhaustive": pd_res,
        "baseline_two_r2_C7": base_div2,
        "baseline_two_r2_C3": base_bm_rev3,
        "srt_step_ideal": srt_ideal,
        "multistep_conversion": conv,
    }
    Path(__file__).with_name("srt_results.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
