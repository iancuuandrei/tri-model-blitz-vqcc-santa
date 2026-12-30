# SPDX-License-Identifier: Apache-2.0
"""Exact in-place reversible Möbius tail update F = H/(1+A*H) = E/C at normalized cuts.

Investigates the exact Möbius tail update from ../chair/lifting.py using 4..15 spare words:
  1. Exact D-conjugation theorem: F = M_{z^2 Q / D}(H) = D * M_{z^2 Q}(E), E = H / D = D * Delta,
     eliminating the 32..34-word power series A = z^2 Q / D, the 33..35-word C, and erased S_{<2m}.
  2. Exact characteristic-2 Catalan-Frobenius 2-stage telescoping factorization (exact mod z^60):
       Stage 1: e1 = e0 + z^2 Q e0^2
       Stage 2: F_tilde = e1 * (1 + w + w^3 + w^7),  w = (z^2 Q e1)^2
     plus the 3-stage ultra-low-spare variant (4 spare words = 48 ancilla qubits).
  3. Exact reversible gate-level compilation and verification (TestSim / ExactGateSim) BOTH WAYS,
     clean scratch, arbitrary phase conservation, and ALL HMR signs checked independently on
     ALL 102,400 local weighted moments + 14 historical witnesses + 631 directed cases + edge cases
     (Q[0]=0, H[0]=0, H=0, Q=0).
  4. Parametric 4..15 spare-word cost ledger and exact integration into ../chair/price.py DP screen.

Reuses read-only references from ../chair/{core,direct,lifting,pivot,price}.py and
../../s3_chien_s2_council_01/neon_walk/check.py (Apache-2.0, upstream credits retained).
Writes ONLY ./receipt.json inside neon_blocks.
"""
from collections import Counter
from functools import cache
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import numpy as np

assert sys.flags.isolated and sys.dont_write_bytecode and os.getenv("CUDA_VISIBLE_DEVICES") == ""

HERE = Path(__file__).resolve().parent
CHAIR = HERE.parents[0] / "chair"
sys.path.insert(0, str(CHAIR))

import core
import direct as chair_direct
import lifting as chair_lifting
import pivot as chair_pivot
import price as chair_price

g = chair_pivot.g
MUL12_TERMS = chair_pivot.mulTerms[12]
TestSim = chair_pivot.TestSim
bitpack = chair_pivot.bitpack
xorprod = chair_pivot.xorprod

# ---------------------------------------------------------------------------
# 1. GF(4096) linear / Frobenius / Tellegen evaluation-interpolation tables
# ---------------------------------------------------------------------------
def _mul12_cols(c):
    return tuple(g.mul12(c, 1 << i) for i in range(12))

@cache
def _lin_cols_mul(c, frob_pow=0):
    """12 column masks for x -> c * x^(2^frob_pow) in GF(4096)."""
    if c == 0:
        return (0,) * 12
    cols = []
    for i in range(12):
        v = 1 << i
        for _ in range(frob_pow):
            v = g.mul12(v, v)
        cols.append(g.mul12(c, v))
    return tuple(cols)

@cache
def _frob_ops(frob_pow):
    """Exact in-place CX gate sequence for x -> x^(2^frob_pow) on 12 wires."""
    cols = _lin_cols_mul(1, frob_pow)
    rows = g.rows_from_cols(cols, 12)
    return g.cx_ops_for_rows(rows)

@cache
def _frob_inv_ops(frob_pow):
    return tuple(reversed(_frob_ops(frob_pow)))

@cache
def _pow12(a, e):
    r = 1
    b = a
    while e:
        if e & 1:
            r = g.mul12(r, b)
        b = g.mul12(b, b)
        e >>= 1
    return r

@cache
def _vandermonde_inv(points):
    """Invert R x R Vandermonde matrix V[i, d] = points[i]^d over GF(4096)."""
    R = len(points)
    aug = [[_pow12(points[i], d) for d in range(R)] + [int(i == j) for j in range(R)] for i in range(R)]
    for col in range(R):
        piv = next(r for r in range(col, R) if aug[r][col])
        aug[col], aug[piv] = aug[piv], aug[col]
        iv = g.INV12[aug[col][col]]
        row_c = [g.mul12(v, iv) for v in aug[col]]
        aug[col] = row_c
        for r in range(R):
            if r != col and aug[r][col]:
                fac = aug[r][col]
                aug[r] = [aug[r][k] ^ g.mul12(fac, row_c[k]) for k in range(2 * R)]
    inv = tuple(tuple(row[R:]) for row in aug)
    # inv[d][i] satisfies sum_i inv[d][i] * points[i]^m == delta_{d, m}
    return inv

@cache
def _cyclic_points(M):
    """Return M distinct M-th roots of unity in GF(4096) when M | 4095, else (0..M-1)."""
    if 4095 % M == 0:
        step = 4095 // M
        pts = tuple(g.EXP12[(i * step) % 4095] for i in range(M))
        assert len(set(pts)) == M
        return pts, True
    return tuple(range(M)), False

@cache
def _best_wrap_modulus(D, a, b):
    """Smallest M <= D+1 allowing exact extraction of coeffs a..b of a degree-D poly."""
    # Need M | 4095 with M >= max(b + 1, D - a + 1), or fall back to full interpolation D + 1.
    lb = max(b + 1, D - a + 1)
    best = D + 1
    for M in range(lb, D + 1):
        if 4095 % M == 0:
            best = M
            break
    return best

@cache
def _wrap_interp_weights(M, a, b):
    """For points = _cyclic_points(M), return w[i][r-a] so sum_i w[i][r-a] P(pts[i]) = coeff_r(P)."""
    pts, is_cyclic = _cyclic_points(M)
    if is_cyclic:
        # In GF(4096) (char 2), M is odd (since M | 4095), so M = 1 in GF(2)!
        # Thus sum_{i=0}^{M-1} (omega^i)^k = M if M | k else 0 = 1 if M | k else 0.
        # Hence coeff_r = sum_i omega^{-i*r} P(omega^i).
        step = 4095 // M
        w = []
        for i in range(M):
            row = tuple(g.EXP12[(-i * r * step) % 4095] for r in range(a, b + 1))
            w.append(row)
        return pts, tuple(w)
    inv = _vandermonde_inv(pts)
    w = tuple(tuple(inv[r][i] for r in range(a, b + 1)) for i in range(M))
    return pts, w

@cache
def _tellegen_plan(p, q, valid_ds):
    """Exact rank R = p + q - 1 Tellegen evaluation-interpolation plan for Toeplitz block.
    valid_ds: tuple of (d, a_idx) pairs where 0 <= d < p + q - 1 maps to A[a_idx].
    Returns tuple of (left_pairs, right_pairs, out_pairs) per rank-1 term.
    """
    R = p + q - 1
    pts = tuple(range(R))
    inv = _vandermonde_inv(pts)
    terms = []
    for i in range(R):
        al = pts[i]
        left = tuple((a_idx, inv[d][i]) for d, a_idx in valid_ds if inv[d][i])
        right = tuple((k, _pow12(al, q - 1 - k)) for k in range(q) if _pow12(al, q - 1 - k))
        out = tuple((r, _pow12(al, r)) for r in range(p) if _pow12(al, r))
        if left and right and out:
            terms.append((left, right, out))
    return tuple(terms)

# ---------------------------------------------------------------------------
# 2. Fast Clifford-optimal HMR payment & ExactGateSim primitives
# ---------------------------------------------------------------------------
def _xor_scaled(sim, src, dst, c, frob_pow=0):
    if c:
        sim.xor_linear_cols(src, dst, _lin_cols_mul(c, frob_pow))

def payprod_fast(sim, left, right, mids, scale=1, frob_out=0):
    """Pay scale * (left * right)^(2^frob_out) into 12 HMR mids using 6x fewer CNOTs (0 T)."""
    if scale == 0:
        return
    for l, r, o in MUL12_TERMS:
        mo = g.mul12(scale, o)
        for _ in range(frob_out):
            mo = g.mul12(mo, mo)
        if not mo:
            continue
        la = g.bits(l); rb = g.bits(r)
        p1, p2 = la[0], rb[0]
        for i in la[1:]:
            sim.cx(left[i], left[p1])
        for i in rb[1:]:
            sim.cx(right[i], right[p2])
        for b in g.bits(mo):
            sim.pay_cz(mids[b], left[p1], right[p2])
        for i in reversed(rb[1:]):
            sim.cx(right[i], right[p2])
        for i in reversed(la[1:]):
            sim.cx(left[i], left[p1])

def payprod_multi(sim, left, right, out_mids_weights, frob_out=0):
    """Pay multiple scaled copies of (left * right)^(2^frob_out) into distinct mid-word lists (0 T)."""
    for l, r, o in MUL12_TERMS:
        targets = []
        for mids, c in out_mids_weights:
            mo = g.mul12(c, o)
            for _ in range(frob_out):
                mo = g.mul12(mo, mo)
            if mo:
                targets.append((mids, g.bits(mo)))
        if not targets:
            continue
        la = g.bits(l); rb = g.bits(r)
        p1, p2 = la[0], rb[0]
        for i in la[1:]:
            sim.cx(left[i], left[p1])
        for i in rb[1:]:
            sim.cx(right[i], right[p2])
        for mids, bs in targets:
            for b in bs:
                sim.pay_cz(mids[b], left[p1], right[p2])
        for i in reversed(rb[1:]):
            sim.cx(right[i], right[p2])
        for i in reversed(la[1:]):
            sim.cx(left[i], left[p1])

def xorprod_frob(sim, a, b, dst, frob_a=0, frob_b=0, frob_dst=0):
    """Exact dst ^= (a^(2^frob_a) * b^(2^frob_b))^(2^frob_dst) in-place with 0 spare words, 42 T.
    Requires a, b, dst pairwise disjoint.
    """
    if frob_a:
        sim.apply_linear(a, _frob_ops(frob_a))
    if frob_b:
        sim.apply_linear(b, _frob_ops(frob_b))
    if frob_dst:
        sim.apply_linear(dst, _frob_inv_ops(frob_dst))
    xorprod(sim, a, b, dst)
    if frob_dst:
        sim.apply_linear(dst, _frob_ops(frob_dst))
    if frob_b:
        sim.apply_linear(b, _frob_inv_ops(frob_b))
    if frob_a:
        sim.apply_linear(a, _frob_inv_ops(frob_a))

def payprod_frob(sim, a, b, mids, frob_a=0, frob_b=0, frob_out=0):
    """Pay (a^(2^frob_a) * b^(2^frob_b))^(2^frob_out) into mids with 0 spare words, 0 T."""
    if frob_a:
        sim.apply_linear(a, _frob_ops(frob_a))
    if frob_b:
        sim.apply_linear(b, _frob_ops(frob_b))
    payprod_fast(sim, a, b, mids, 1, frob_out)
    if frob_b:
        sim.apply_linear(b, _frob_inv_ops(frob_b))
    if frob_a:
        sim.apply_linear(a, _frob_inv_ops(frob_a))

def toeplitz_block_xor(sim, A_regs, B_regs, Out_regs, shift_s, frob_A=0, frob_B=0, frob_out=0):
    """Compute Out[r] ^= (sum_{k} A[shift_s + r - k]^(2^frob_A) * B[k]^(2^frob_B))^(2^frob_out).
    Uses ONLY 3 spare words (36 qubits) for Tellegen evaluation-interpolation, exploiting
    exact A<->B convolution symmetry so rank is p_eff + min(nA_eff, q_eff) - 1, or 0 spare words
    when direct schoolbook has <= R terms. Returns number of GF(4096) multiplications used.
    """
    p = len(Out_regs)
    q = len(B_regs)
    nA = len(A_regs)
    if p == 0 or q == 0 or nA == 0:
        return 0
    # Trim inactive rows/cols/diagonals
    active_r = [r for r in range(p) if any(0 <= shift_s + r - k < nA for k in range(q))]
    active_k = [k for k in range(q) if any(0 <= shift_s + r - k < nA for r in active_r)]
    if not active_r or not active_k:
        return 0
    r0, r1 = active_r[0], active_r[-1] + 1
    k0, k1 = active_k[0], active_k[-1] + 1
    active_a = [a for a in range(nA) if any(k0 <= shift_s + r - a < k1 for r in range(r0, r1))]
    a0, a1 = active_a[0], active_a[-1] + 1
    p_eff = r1 - r0
    q_eff = k1 - k0
    nA_eff = a1 - a0
    new_s = shift_s + r0 - k0 - a0
    out_sub = Out_regs[r0:r1]
    A_sub = A_regs[a0:a1]
    B_sub = B_regs[k0:k1]
    # Exploit exact symmetry sum A[s+r-k] B[k] == sum B[s+r-a] A[a] to minimize rank p + min(nA, q) - 1!
    if nA_eff < q_eff:
        A_sub, B_sub = B_sub, A_sub
        frob_A, frob_B = frob_B, frob_A
        nA_eff, q_eff = q_eff, nA_eff
    pairs = [(r, k, new_s + r - k) for r in range(p_eff) for k in range(q_eff) if 0 <= new_s + r - k < nA_eff]
    R = p_eff + q_eff - 1
    a_set = {w[0] for w in A_sub}
    disjoint_AB = all(w[0] not in a_set for w in B_sub)
    if len(pairs) <= R:
        for r, k, ai in pairs:
            if disjoint_AB or A_sub[ai][0] != B_sub[k][0]:
                xorprod_frob(sim, A_sub[ai], B_sub[k], out_sub[r], frob_A, frob_B, frob_out)
            else:
                t = sim.alloc(12)
                _xor_scaled(sim, A_sub[ai], t, 1, frob_B)
                xorprod_frob(sim, A_sub[ai], t, out_sub[r], frob_A, 0, frob_out)
                _xor_scaled(sim, A_sub[ai], t, 1, frob_B)
                sim.release(t)
        return len(pairs)
    valid_ds = tuple((d, new_s + d - (q_eff - 1)) for d in range(R) if 0 <= new_s + d - (q_eff - 1) < nA_eff)
    plan = _tellegen_plan(p_eff, q_eff, valid_ds)
    u = sim.alloc(12); v = sim.alloc(12); prod_w = sim.alloc(12)
    for left, right, out in plan:
        for ai, c in left:
            _xor_scaled(sim, A_sub[ai], u, c, frob_A)
        for ki, c in right:
            _xor_scaled(sim, B_sub[ki], v, c, frob_B)
        xorprod(sim, u, v, prod_w)
        for ri, c in out:
            c_eff = c
            for _ in range(frob_out):
                c_eff = g.mul12(c_eff, c_eff)
            _xor_scaled(sim, prod_w, out_sub[ri], c_eff, frob_out)
        mids = sim.hmr(prod_w, release=False)
        payprod_fast(sim, u, v, mids)
        sim.settle(mids)
        for ki, c in reversed(right):
            _xor_scaled(sim, B_sub[ki], v, c, frob_B)
        for ai, c in reversed(left):
            _xor_scaled(sim, A_sub[ai], u, c, frob_A)
    sim.release(prod_w); sim.release(v); sim.release(u)
    return len(plan)

def toeplitz_block_pay_hmr(sim, A_regs, B_regs, Out_mids, shift_s, frob_A=0, frob_B=0, frob_out=0):
    """Exact 0-T HMR payment corresponding to toeplitz_block_xor (uses <= 2 spare words)."""
    p = len(Out_mids)
    q = len(B_regs)
    nA = len(A_regs)
    if p == 0 or q == 0 or nA == 0:
        return
    active_r = [r for r in range(p) if any(0 <= shift_s + r - k < nA for k in range(q))]
    active_k = [k for k in range(q) if any(0 <= shift_s + r - k < nA for r in active_r)]
    if not active_r or not active_k:
        return
    r0, r1 = active_r[0], active_r[-1] + 1
    k0, k1 = active_k[0], active_k[-1] + 1
    active_a = [a for a in range(nA) if any(k0 <= shift_s + r - a < k1 for r in range(r0, r1))]
    a0, a1 = active_a[0], active_a[-1] + 1
    p_eff = r1 - r0
    q_eff = k1 - k0
    nA_eff = a1 - a0
    new_s = shift_s + r0 - k0 - a0
    out_sub = Out_mids[r0:r1]
    A_sub = A_regs[a0:a1]
    B_sub = B_regs[k0:k1]
    if nA_eff < q_eff:
        A_sub, B_sub = B_sub, A_sub
        frob_A, frob_B = frob_B, frob_A
        nA_eff, q_eff = q_eff, nA_eff
    pairs = [(r, k, new_s + r - k) for r in range(p_eff) for k in range(q_eff) if 0 <= new_s + r - k < nA_eff]
    R = p_eff + q_eff - 1
    a_set = {w[0] for w in A_sub}
    disjoint_AB = all(w[0] not in a_set for w in B_sub)
    if len(pairs) <= R:
        for r, k, ai in pairs:
            if disjoint_AB or A_sub[ai][0] != B_sub[k][0]:
                payprod_frob(sim, A_sub[ai], B_sub[k], out_sub[r], frob_A, frob_B, frob_out)
            else:
                t = sim.alloc(12)
                _xor_scaled(sim, A_sub[ai], t, 1, frob_B)
                payprod_frob(sim, A_sub[ai], t, out_sub[r], frob_A, 0, frob_out)
                _xor_scaled(sim, A_sub[ai], t, 1, frob_B)
                sim.release(t)
        return
    valid_ds = tuple((d, new_s + d - (q_eff - 1)) for d in range(R) if 0 <= new_s + d - (q_eff - 1) < nA_eff)
    plan = _tellegen_plan(p_eff, q_eff, valid_ds)
    u = sim.alloc(12); v = sim.alloc(12)
    for left, right, out in plan:
        for ai, c in left:
            _xor_scaled(sim, A_sub[ai], u, c, frob_A)
        for ki, c in right:
            _xor_scaled(sim, B_sub[ki], v, c, frob_B)
        payprod_multi(sim, u, v, [(out_sub[ri], c) for ri, c in out], frob_out=frob_out)
        for ki, c in reversed(right):
            _xor_scaled(sim, B_sub[ki], v, c, frob_B)
        for ai, c in reversed(left):
            _xor_scaled(sim, A_sub[ai], u, c, frob_A)
    sim.release(v); sim.release(u)

# ---------------------------------------------------------------------------
# 3. Optimal DP Lower-Unitriangular Toeplitz Multiply / Divide (3 spare words)
# ---------------------------------------------------------------------------
def _cross_mul_cost(p, q, nA, shift_s):
    active_r = [r for r in range(p) if any(0 <= shift_s + r - k < nA for k in range(q))]
    active_k = [k for k in range(q) if any(0 <= shift_s + r - k < nA for r in active_r)]
    if not active_r or not active_k:
        return 0
    r0, r1 = active_r[0], active_r[-1] + 1
    k0, k1 = active_k[0], active_k[-1] + 1
    active_a = [a for a in range(nA) if any(k0 <= shift_s + r - a < k1 for r in range(r0, r1))]
    a0, a1 = active_a[0], active_a[-1] + 1
    p_eff = r1 - r0; q_eff = k1 - k0; nA_eff = a1 - a0
    new_s = shift_s + r0 - k0 - a0
    nz = sum(1 for r in range(p_eff) for k in range(q_eff) if 0 <= new_s + r - k < nA_eff)
    return min(nz, p_eff + min(q_eff, nA_eff) - 1)

@cache
def _tri_dp(n, nA, sh):
    """Exact optimal binary split for in-place mul/div by 1 + z^sh * A[0..nA-1] on length n."""
    if n <= sh or nA == 0:
        return 0, 0
    best = (10**9, 1)
    for s in range(1, n):
        c = _tri_dp(s, nA, sh)[0] + _tri_dp(n - s, nA, sh)[0] + _cross_mul_cost(n - s, s, nA, s - sh)
        if c < best[0]:
            best = (c, s)
    return best

def tri_toeplitz_inplace(sim, A_regs, V_regs, sh=1, inverse=False, frob_A=0):
    """In-place V <- (1 + z^sh * A^(2^frob_A))^(+-1) * V mod z^n using ONLY 3 spare words."""
    n = len(V_regs)
    nA = len(A_regs)
    if n <= sh or nA == 0:
        return 0
    _, s = _tri_dp(n, nA, sh)
    if not inverse:
        m = tri_toeplitz_inplace(sim, A_regs, V_regs[s:], sh, False, frob_A)
        m += toeplitz_block_xor(sim, A_regs, V_regs[:s], V_regs[s:], s - sh, frob_A=frob_A)
        m += tri_toeplitz_inplace(sim, A_regs, V_regs[:s], sh, False, frob_A)
    else:
        m = tri_toeplitz_inplace(sim, A_regs, V_regs[:s], sh, True, frob_A)
        m += toeplitz_block_xor(sim, A_regs, V_regs[:s], V_regs[s:], s - sh, frob_A=frob_A)
        m += tri_toeplitz_inplace(sim, A_regs, V_regs[s:], sh, True, frob_A)
    return m

def tri_toeplitz_suffix(sim, A_regs, V_regs, prot, sh=1, frob_A=0):
    """Update ONLY V[prot:] by (1 + z^sh * A^(2^frob_A)) * V, leaving V[:prot] UNTOUCHED."""
    m = tri_toeplitz_inplace(sim, A_regs, V_regs[prot:], sh, False, frob_A)
    m += toeplitz_block_xor(sim, A_regs, V_regs[:prot], V_regs[prot:], prot - sh, frob_A=frob_A)
    return m

# ---------------------------------------------------------------------------
# 4. Stage 1: Exact In-Place Quadratic Frobenius e1 = e0 + z^2 Q e0^2 (3 spare words)
# ---------------------------------------------------------------------------
@cache
def _stage1_dp(L, m):
    """Optimal disjoint top-down partition of [2, L) for e <- e + z^2 Q e^2."""
    n_even_Q = (m + 1) // 2
    n_odd_Q = m // 2

    def block_cost(lo, hi):
        # Even targets 2i in [lo, hi): i in [(lo+1)//2 .. (hi-1)//2]
        # Need sum_j Q[2j] * e[i - 1 - j]^2 => r = i - i0, k in [0 .. (hi-1)//2 - 1], j = (i0 - 1) + r - k
        cost = 0
        # Even
        i0 = (lo + 1) // 2; i1 = (hi - 1) // 2 + 1
        if i0 < i1:
            k_hi = i1 - 1
            cost += _cross_mul_cost(i1 - i0, k_hi, n_even_Q, i0 - 1)
        # Odd: 2i+1 in [lo, hi) => i in [lo//2 .. (hi-2)//2]
        i0 = lo // 2; i1 = (hi - 2) // 2 + 1
        if i0 < i1:
            k_hi = i1 - 1
            cost += _cross_mul_cost(i1 - i0, k_hi, n_odd_Q, i0 - 1)
        return cost

    dp = {2: (0, [])}
    for hi in range(3, L + 1):
        # Disjointness: lo >= floor((hi - 1) / 2)
        min_lo = max(2, (hi - 1) // 2)
        best = (10**9, None)
        for lo in range(min_lo, hi):
            c = dp[lo][0] + block_cost(lo, hi)
            if c < best[0]:
                best = (c, dp[lo][1] + [(lo, hi)])
        dp[hi] = best
    return dp[L]

def stage1_inplace(sim, Q_regs, E_regs):
    """Exact in-place e <- e + z^2 Q e^2 mod z^L using ONLY 3 spare words (36 qubits)."""
    L = len(E_regs); m = len(Q_regs)
    _, blocks = _stage1_dp(L, m)
    Q_even = Q_regs[0::2]
    Q_odd = Q_regs[1::2]
    muls = 0
    for lo, hi in reversed(blocks):
        # Even targets 2i in [lo, hi)
        i0 = (lo + 1) // 2; i1 = (hi - 1) // 2 + 1
        if i0 < i1:
            muls += toeplitz_block_xor(
                sim, Q_even, E_regs[:i1 - 1], [E_regs[2 * i] for i in range(i0, i1)],
                shift_s=i0 - 1, frob_A=0, frob_B=1, frob_out=0
            )
        # Odd targets 2i+1 in [lo, hi)
        i0 = lo // 2; i1 = (hi - 2) // 2 + 1
        if i0 < i1:
            muls += toeplitz_block_xor(
                sim, Q_odd, E_regs[:i1 - 1], [E_regs[2 * i + 1] for i in range(i0, i1)],
                shift_s=i0 - 1, frob_A=0, frob_B=1, frob_out=0
            )
    return muls

# ---------------------------------------------------------------------------
# 5. Kernel 1 (B <= 15 spare words): Optimal 2-Stage Catalan-Frobenius M_{z^2 Q}
# ---------------------------------------------------------------------------
def _u_to_Ktail_inplace(sim, u_regs, reverse=False):
    """Exact in-place u[0..n-1] <-> u + x^4 * u^3 mod x^n (n <= 12) using <= 3 spare words."""
    n = len(u_regs)
    if n <= 4:
        return 0
    # Blocks of size <= 4: [4..min(8,n)) and [8..min(12,n))
    blocks = []
    if n > 4:
        blocks.append((4, min(8, n)))
    if n > 8:
        blocks.append((8, min(12, n)))
    order = blocks if reverse else list(reversed(blocks))
    muls = 0
    for lo, hi in order:
        # Target u[k] (lo <= k < hi) receives c[k - 4] = sum_{a + 2b = k - 4} u[a] * u[b]^2
        # Split k - 4 into even (2r) and odd (2r + 1):
        #   c[2r]   = sum_b u[2(r - b)]   * u[b]^2   (A = u[0::2], B = u[0..r], shift = r0)
        #   c[2r+1] = sum_b u[2(r - b)+1] * u[b]^2   (A = u[1::2], B = u[0..r], shift = r0)
        c_lo, c_hi = lo - 4, hi - 4
        # Even c indices 2r in [c_lo, c_hi)
        r0 = (c_lo + 1) // 2; r1 = (c_hi - 1) // 2 + 1
        if r0 < r1:
            max_b = r1 - 1
            muls += toeplitz_block_xor(
                sim, u_regs[0:2 * r1:2], u_regs[:max_b + 1],
                [u_regs[4 + 2 * r] for r in range(r0, r1)],
                shift_s=r0, frob_A=0, frob_B=1, frob_out=0
            )
        # Odd c indices 2r+1 in [c_lo, c_hi)
        r0 = c_lo // 2; r1 = (c_hi - 2) // 2 + 1
        if r0 < r1:
            max_b = r1 - 1
            muls += toeplitz_block_xor(
                sim, u_regs[1:2 * r1:2], u_regs[:max_b + 1],
                [u_regs[4 + 2 * r + 1] for r in range(r0, r1)],
                shift_s=r0, frob_A=0, frob_B=1, frob_out=0
            )
    return muls

def _apply_c_word_from_u(sim, u_regs, k, E_regs, target_shift):
    """Compute single scalar w = (u * u^2)[k] into 1 word, apply w to E[target_shift:], HMR-erase w (0 T)."""
    w = sim.alloc(12)
    muls = 0
    # c[k] = sum_{0 <= b <= k//2} u[k - 2b] * u[b]^2
    for b in range(k // 2 + 1):
        a = k - 2 * b
        if a != b:
            xorprod_frob(sim, u_regs[a], u_regs[b], w, 0, 1, 0)
        else:
            t = sim.alloc(12)
            _xor_scaled(sim, u_regs[b], t, 1, 1)
            xorprod(sim, u_regs[a], t, w)
            _xor_scaled(sim, u_regs[b], t, 1, 1)
            sim.release(t)
        muls += 1
    # Apply w * E[i] into E[target_shift + i] (disjoint since target_shift >= 28 > L - target_shift)
    L = len(E_regs)
    for i in range(L - target_shift):
        xorprod(sim, w, E_regs[i], E_regs[target_shift + i])
        muls += 1
    # Exact 0-T HMR erase of w
    mids = sim.hmr(w)
    for b in range(k // 2 + 1):
        a = k - 2 * b
        if a != b:
            payprod_frob(sim, u_regs[a], u_regs[b], mids, 0, 1, 0)
        else:
            t = sim.alloc(12)
            _xor_scaled(sim, u_regs[b], t, 1, 1)
            payprod_fast(sim, u_regs[a], t, mids)
            _xor_scaled(sim, u_regs[b], t, 1, 1)
            sim.release(t)
    sim.settle(mids)
    return muls

def moebius_Q_B15(sim, Q_regs, E_regs):
    """Exact in-place M_{z^2 Q}(E) = E / (1 + z^2 Q E) mod z^L (L in {34, 36}) using <= 15 spare words."""
    L = len(E_regs)
    assert L in (34, 36)
    d_full = (L - 1) // 2 - 1  # 15 for L=34, 16 for L=36
    p = 12                     # 12 held words + 3 scratch = 15 spare words
    ledger = Counter()

    # Stage 1: e1 = e0 + z^2 Q e0^2 (3 spare words)
    ledger["stage1"] += stage1_inplace(sim, Q_regs, E_regs)

    # Stage 2, Step 1: Allocate u[0..11] (12 words) = (Q * e1 mod z^12)^2
    u = [sim.alloc(12) for _ in range(p)]
    ledger["s2_u12"] += toeplitz_block_xor(sim, Q_regs[:p], E_regs[:p], u, shift_s=0, frob_out=1)

    # Step 2: u[0..11] -> K_tail[0..11] in-place
    ledger["s2_ktail_fwd"] += _u_to_Ktail_inplace(sim, u, reverse=False)

    # Step 3: Apply K_tail[0..11] to E[d_full : L] leaving E[0 : d_full] untouched
    E_even = E_regs[0::2]
    E_odd = E_regs[1::2]
    prot_even = (d_full + 1) // 2  # smallest i with 2i >= d_full
    prot_odd = d_full // 2         # smallest i with 2i+1 >= d_full
    ledger["s2_apply_hi"] += tri_toeplitz_suffix(sim, u, E_even, prot_even, sh=2)
    ledger["s2_apply_hi"] += tri_toeplitz_suffix(sim, u, E_odd, prot_odd, sh=2)

    # Step 4: Reverse K_tail[0..11] -> u[0..11] in-place
    ledger["s2_ktail_rev"] += _u_to_Ktail_inplace(sim, u, reverse=True)

    # Step 5: Apply c[8 .. d_full-5] into E[28..L-1] while u[0..11] is live (peak <= 14 words!)
    for idx_k in range(p, d_full):
        ledger["s2_c_hi"] += _apply_c_word_from_u(sim, u, idx_k - 4, E_regs, 2 * idx_k + 4)

    # Step 6: HMR-erase u[6..11] at 0 T, keeping u[0..5] alive!
    mids_hi = [sim.hmr(w) for w in u[6:]]
    toeplitz_block_pay_hmr(sim, Q_regs[:p], E_regs[:p], mids_hi, shift_s=6, frob_out=1)
    for ms in mids_hi:
        sim.settle(ms)
    u = u[:6]

    # Step 7: Apply u_0^4 * c[0 .. d_full-13] into E[28..L-1] (peak <= 11 words!)
    n_u7 = d_full - 12  # 3 for L=34, 4 for L=36
    c_lo = [sim.alloc(12) for _ in range(n_u7)]
    # c_lo[0..n_u7-1] = (u * u^2)[0..n_u7-1]
    for r in range(n_u7):
        for b in range(r // 2 + 1):
            a = r - 2 * b
            if a != b:
                xorprod_frob(sim, u[a], u[b], c_lo[r], 0, 1, 0)
            else:
                t = sim.alloc(12)
                _xor_scaled(sim, u[b], t, 1, 1)
                xorprod(sim, u[a], t, c_lo[r])
                _xor_scaled(sim, u[b], t, 1, 1)
                sim.release(t)
            ledger["s2_u7"] += 1
    for r in range(n_u7):
        w = sim.alloc(12)
        xorprod_frob(sim, u[0], c_lo[r], w, 2, 0, 0)  # u[0]^4 * c_lo[r]
        ledger["s2_u7"] += 1
        tsh = 28 + 2 * r
        for i in range(L - tsh):
            xorprod(sim, w, E_regs[i], E_regs[tsh + i])
            ledger["s2_u7"] += 1
        ms = sim.hmr(w)
        payprod_frob(sim, u[0], c_lo[r], ms, 2, 0, 0)
        sim.settle(ms)
    # HMR-erase c_lo at 0 T
    for r in range(n_u7):
        ms = sim.hmr(c_lo[r])
        for b in range(r // 2 + 1):
            a = r - 2 * b
            if a != b:
                payprod_frob(sim, u[a], u[b], ms, 0, 1, 0)
            else:
                t = sim.alloc(12)
                _xor_scaled(sim, u[b], t, 1, 1)
                payprod_fast(sim, u[a], t, ms)
                _xor_scaled(sim, u[b], t, 1, 1)
                sim.release(t)
        sim.settle(ms)

    # Step 8: Compute u_hi = u[12 .. d_full-1] (reads unmodified E[0..d_full-1]), apply into E[28..L-1], HMR-erase
    n_uhi = d_full - p  # 3 for L=34, 4 for L=36
    u_hi = [sim.alloc(12) for _ in range(n_uhi)]
    ledger["s2_uhi_build"] += toeplitz_block_xor(
        sim, Q_regs[:d_full], E_regs[:d_full], u_hi, shift_s=p, frob_out=1
    )
    # Apply u_hi (starting at z^28 -> even/odd shift 14) into E[28..L-1] (reads E[0..L-29])
    e_hi_even = E_regs[28::2]
    e_hi_odd = E_regs[29::2]
    ledger["s2_uhi_apply"] += toeplitz_block_xor(sim, u_hi, E_regs[0:2 * len(e_hi_even):2], e_hi_even, shift_s=0)
    ledger["s2_uhi_apply"] += toeplitz_block_xor(sim, u_hi, E_regs[1:2 * len(e_hi_odd):2], e_hi_odd, shift_s=0)
    mids_uhi = [sim.hmr(w) for w in u_hi]
    toeplitz_block_pay_hmr(sim, Q_regs[:d_full], E_regs[:d_full], mids_uhi, shift_s=p, frob_out=1)
    for ms in mids_uhi:
        sim.settle(ms)

    # Step 9: Recurse on unmodified E[0..d_full-1] using ALREADY-LIVE u[0..5]!
    # Transform u[0..5] -> K_tail[0..5] (2 muls: u[4]^=u[0]^3, u[5]^=u[1]*u[0]^2)
    ledger["s2_mid_ktail"] += _u_to_Ktail_inplace(sim, u, reverse=False)
    E_mid = E_regs[:d_full]
    ledger["s2_apply_mid"] += tri_toeplitz_suffix(sim, u, E_mid[0::2], 3, sh=2)  # 2*3 = 6
    ledger["s2_apply_mid"] += tri_toeplitz_suffix(sim, u, E_mid[1::2], 3, sh=2)  # 2*3+1 = 7 (wait: 5 is untouched!)
    # Note: E[0..5] is untouched (even 0,2,4 -> prot=3; odd 1,3,5 -> prot=3).
    ledger["s2_mid_ktail"] += _u_to_Ktail_inplace(sim, u, reverse=True)
    # HMR-erase u[1..5] at 0 T, keeping u[0] alive!
    mids_u15 = [sim.hmr(w) for w in u[1:]]
    toeplitz_block_pay_hmr(sim, Q_regs[:6], E_regs[:6], mids_u15, shift_s=1, frob_out=1)
    for ms in mids_u15:
        sim.settle(ms)

    # Step 10: Base case E[0..5]: apply u[0] to E[4], E[5], then HMR-erase u[0]
    xorprod(sim, u[0], E_regs[0], E_regs[4])
    xorprod(sim, u[0], E_regs[1], E_regs[5])
    ledger["s2_base"] += 2
    ms0 = sim.hmr(u[0])
    payprod_frob(sim, Q_regs[0], E_regs[0], ms0, 0, 0, 1)
    sim.settle(ms0)

    return ledger

# ---------------------------------------------------------------------------
# 6. Kernel 2 (B <= 4 spare words = 48 qubits): Ultra-Low-Spare 3-Stage Frobenius
# ---------------------------------------------------------------------------
def _eval_trilinear_block_3words(sim, Q_regs, E_regs, target_even, target_odd,
                                 d_max, a_even, b_even, a_odd, b_odd):
    """Add [x^a..x^b](E_parity(x) * Q^(2)(x) * E^(2)(x)) into disjoint target_even / target_odd
    using ONLY 3 spare words (36 qubits) via modular-wrap evaluation over GF(4096).
    """
    # All three factors truncated to degree d_max -> product degree D = 3 * d_max.
    D = 3 * d_max
    a_min = min([x for x in (a_even, a_odd) if x is not None])
    b_max = max([x for x in (b_even, b_odd) if x is not None])
    M = _best_wrap_modulus(D, a_min, b_max)
    pts, w = _wrap_interp_weights(M, a_min, b_max)
    u = sim.alloc(12); v = sim.alloc(12); p = sim.alloc(12)
    nQ = min(len(Q_regs), d_max + 1)
    nE = d_max + 1
    E_ev_src = E_regs[0:2 * nE:2]
    E_od_src = E_regs[1:2 * nE:2]
    muls = 0
    for i, al in enumerate(pts):
        pows = [_pow12(al, k) for k in range(d_max + 1)]
        # p = Q^(2)(al) * E^(2)(al)
        for k in range(nQ):
            _xor_scaled(sim, Q_regs[k], u, pows[k], 1)
        for k in range(nE):
            _xor_scaled(sim, E_regs[k], v, pows[k], 1)
        xorprod(sim, u, v, p)
        muls += 1
        for k in range(nE - 1, -1, -1):
            _xor_scaled(sim, E_regs[k], v, pows[k], 1)
        for k in range(nQ - 1, -1, -1):
            _xor_scaled(sim, Q_regs[k], u, pows[k], 1)
        # Even targets
        if target_even:
            for k in range(len(E_ev_src)):
                _xor_scaled(sim, E_ev_src[k], u, pows[k], 0)
            xorprod(sim, p, u, v)
            muls += 1
            for r_idx, dst in enumerate(target_even):
                _xor_scaled(sim, v, dst, w[i][a_even + r_idx - a_min], 0)
            ms = sim.hmr(v, release=False)
            payprod_fast(sim, p, u, ms)
            sim.settle(ms)
            for k in range(len(E_ev_src) - 1, -1, -1):
                _xor_scaled(sim, E_ev_src[k], u, pows[k], 0)
        # Odd targets
        if target_odd:
            for k in range(len(E_od_src)):
                _xor_scaled(sim, E_od_src[k], u, pows[k], 0)
            xorprod(sim, p, u, v)
            muls += 1
            for r_idx, dst in enumerate(target_odd):
                _xor_scaled(sim, v, dst, w[i][a_odd + r_idx - a_min], 0)
            ms = sim.hmr(v, release=False)
            payprod_fast(sim, p, u, ms)
            sim.settle(ms)
            for k in range(len(E_od_src) - 1, -1, -1):
                _xor_scaled(sim, E_od_src[k], u, pows[k], 0)
        # Recompute u, v and HMR-erase p (0 T)
        for k in range(nQ):
            _xor_scaled(sim, Q_regs[k], u, pows[k], 1)
        for k in range(nE):
            _xor_scaled(sim, E_regs[k], v, pows[k], 1)
        ms = sim.hmr(p, release=False)
        payprod_fast(sim, u, v, ms)
        sim.settle(ms)
        for k in range(nE - 1, -1, -1):
            _xor_scaled(sim, E_regs[k], v, pows[k], 1)
        for k in range(nQ - 1, -1, -1):
            _xor_scaled(sim, Q_regs[k], u, pows[k], 1)
    sim.release(p); sim.release(v); sim.release(u)
    return muls

def _eval_u3_block_4words(sim, Q_regs, E_regs, target_even, target_odd,
                          d_max, a_even, b_even, a_odd, b_odd):
    """Add [x^a..x^b](E_parity(x) * (Q^(2)(x) * E^(2)(x))^3) into disjoint target_even / target_odd
    using EXACTLY 4 spare words (48 qubits) via modular-wrap evaluation over GF(4096).
    """
    D = 7 * d_max  # deg(E_p) <= d_max, deg((Q^2 E^2)^3) <= 6 * d_max
    a_min = min([x for x in (a_even, a_odd) if x is not None])
    b_max = max([x for x in (b_even, b_odd) if x is not None])
    M = _best_wrap_modulus(D, a_min, b_max)
    pts, w = _wrap_interp_weights(M, a_min, b_max)
    a_w = sim.alloc(12); b_w = sim.alloc(12); t_w = sim.alloc(12); p_w = sim.alloc(12)
    nQ = min(len(Q_regs), d_max + 1)
    nE = d_max + 1
    E_ev_src = E_regs[0:2 * nE:2]
    E_od_src = E_regs[1:2 * nE:2]
    muls = 0
    for i, al in enumerate(pts):
        pows = [_pow12(al, k) for k in range(d_max + 1)]
        # t_w = Q^(2)(al) * E^(2)(al)
        for k in range(nQ):
            _xor_scaled(sim, Q_regs[k], a_w, pows[k], 1)
        for k in range(nE):
            _xor_scaled(sim, E_regs[k], b_w, pows[k], 1)
        xorprod(sim, a_w, b_w, t_w)
        muls += 1
        for k in range(nE - 1, -1, -1):
            _xor_scaled(sim, E_regs[k], b_w, pows[k], 1)
        for k in range(nQ - 1, -1, -1):
            _xor_scaled(sim, Q_regs[k], a_w, pows[k], 1)
        # p_w = t_w * t_w^2
        _xor_scaled(sim, t_w, a_w, 1, 1)
        xorprod(sim, t_w, a_w, p_w)
        muls += 1
        _xor_scaled(sim, t_w, a_w, 1, 1)
        # Even targets
        if target_even:
            for k in range(len(E_ev_src)):
                _xor_scaled(sim, E_ev_src[k], a_w, pows[k], 0)
            xorprod(sim, p_w, a_w, b_w)
            muls += 1
            for r_idx, dst in enumerate(target_even):
                _xor_scaled(sim, b_w, dst, w[i][a_even + r_idx - a_min], 0)
            ms = sim.hmr(b_w, release=False)
            payprod_fast(sim, p_w, a_w, ms)
            sim.settle(ms)
            for k in range(len(E_ev_src) - 1, -1, -1):
                _xor_scaled(sim, E_ev_src[k], a_w, pows[k], 0)
        # Odd targets
        if target_odd:
            for k in range(len(E_od_src)):
                _xor_scaled(sim, E_od_src[k], a_w, pows[k], 0)
            xorprod(sim, p_w, a_w, b_w)
            muls += 1
            for r_idx, dst in enumerate(target_odd):
                _xor_scaled(sim, b_w, dst, w[i][a_odd + r_idx - a_min], 0)
            ms = sim.hmr(b_w, release=False)
            payprod_fast(sim, p_w, a_w, ms)
            sim.settle(ms)
            for k in range(len(E_od_src) - 1, -1, -1):
                _xor_scaled(sim, E_od_src[k], a_w, pows[k], 0)
        # HMR-erase p_w = t_w * t_w^2 (0 T)
        _xor_scaled(sim, t_w, a_w, 1, 1)
        ms = sim.hmr(p_w, release=False)
        payprod_fast(sim, t_w, a_w, ms)
        sim.settle(ms)
        _xor_scaled(sim, t_w, a_w, 1, 1)
        # HMR-erase t_w = Q^(2)(al) * E^(2)(al) (0 T)
        for k in range(nQ):
            _xor_scaled(sim, Q_regs[k], a_w, pows[k], 1)
        for k in range(nE):
            _xor_scaled(sim, E_regs[k], b_w, pows[k], 1)
        ms = sim.hmr(t_w, release=False)
        payprod_fast(sim, a_w, b_w, ms)
        sim.settle(ms)
        for k in range(nE - 1, -1, -1):
            _xor_scaled(sim, E_regs[k], b_w, pows[k], 1)
        for k in range(nQ - 1, -1, -1):
            _xor_scaled(sim, Q_regs[k], a_w, pows[k], 1)
    sim.release(p_w); sim.release(t_w); sim.release(b_w); sim.release(a_w)
    return muls

def _compute_u_scalar(sim, Q_regs, E_regs, k, dst):
    """Compute dst ^= (sum_{j=0}^k Q[j] * E[k-j])^2 using 0 extra spare words, k+1 muls."""
    for j in range(k + 1):
        xorprod_frob(sim, Q_regs[j], E_regs[k - j], dst, 0, 0, 1)
    return k + 1

def _hmr_u_scalar(sim, Q_regs, E_regs, k, w):
    """HMR-erase w = (sum_{j=0}^k Q[j] * E[k-j])^2 at 0 T, 0 extra spare words."""
    ms = sim.hmr(w)
    for j in range(k + 1):
        payprod_frob(sim, Q_regs[j], E_regs[k - j], ms, 0, 0, 1)
    sim.settle(ms)

def moebius_Q_B4(sim, Q_regs, E_regs):
    """Exact in-place M_{z^2 Q}(E) mod z^L (L in {34, 36}) using ONLY <= 4 spare words (48 qubits)."""
    L = len(E_regs)
    assert L in (34, 36)
    ledger = Counter()

    # Stage 1: e1 = e0 + z^2 Q e0^2 (3 spare words)
    ledger["stage1"] += stage1_inplace(sim, Q_regs, E_regs)

    # Stage 2: e2 = e1 * (1 + z^4 * (Q e1)^2) in top-down disjoint blocks of size <= 4 (3 spare words!)
    hi = L
    while hi > 4:
        lo = max(4, hi - 4)
        ev_idx = [i for i in range(lo, hi) if i % 2 == 0]
        od_idx = [i for i in range(lo, hi) if i % 2 == 1]
        d_max = (hi - 1) // 2 - 2
        if d_max == 0:
            # Tiny base block E[4..5]: only u_0 = (Q_0 E_0)^2 (3 muls, 1 spare word!)
            u0 = sim.alloc(12)
            ledger["stage2"] += _compute_u_scalar(sim, Q_regs, E_regs, 0, u0)
            for idx in range(lo, hi):
                xorprod(sim, u0, E_regs[idx - 4], E_regs[idx])
                ledger["stage2"] += 1
            _hmr_u_scalar(sim, Q_regs, E_regs, 0, u0)
        else:
            a_ev = ev_idx[0] // 2 - 2 if ev_idx else None
            b_ev = ev_idx[-1] // 2 - 2 if ev_idx else None
            a_od = (od_idx[0] - 1) // 2 - 2 if od_idx else None
            b_od = (od_idx[-1] - 1) // 2 - 2 if od_idx else None
            ledger["stage2"] += _eval_trilinear_block_3words(
                sim, Q_regs, E_regs,
                [E_regs[i] for i in ev_idx], [E_regs[i] for i in od_idx],
                d_max, a_ev, b_ev, a_od, b_od
            )
        hi = lo

    # Stage 3: e3 = e2 * (1 + z^12 u^3 + z^16 u^4 + z^24 u^6 + z^28 u^7), u = (Q e2)^2
    # Two disjoint top-down target blocks: Block A = [24..L), Block B = [12..24).
    # Note u[0..11] reads only E[0..11], which is NEVER modified in Stage 3!
    # Block A: [24..L)
    evA = [i for i in range(24, L) if i % 2 == 0]
    odA = [i for i in range(24, L) if i % 2 == 1]
    dA = (L - 1) // 2 - 6  # 10 for L=34, 11 for L=36
    ledger["stage3_u3"] += _eval_u3_block_4words(
        sim, Q_regs, E_regs,
        [E_regs[i] for i in evA], [E_regs[i] for i in odA],
        dA, evA[0] // 2 - 6, evA[-1] // 2 - 6, (odA[0] - 1) // 2 - 6, (odA[-1] - 1) // 2 - 6
    )

    # Block A small terms: z^16 u^4 (u_0^4 at z^16, u_1^4 at z^24, u_2^4 at z^32),
    # z^24 u^6 (c_0^2 at z^24, c_1^2 at z^28, c_2^2 at z^32),
    # z^28 u^7 (u_0^4 c_0 at z^28, u_0^4 c_1 at z^30, u_0^4 c_2 at z^32, u_0^4 c_3 at z^34).
    # All applied to Block A [24..L) using <= 4 spare words and 0-T HMR cleanup!
    # (1) u_0 (1 word) -> u_0^4 at z^16 into [24..L); c_0 = u_0^3 -> c_0^2 at z^24, u_0^4 c_0 at z^28
    u0 = sim.alloc(12)
    ledger["stage3_small"] += _compute_u_scalar(sim, Q_regs, E_regs, 0, u0)
    for idx in range(24, L):
        xorprod_frob(sim, u0, E_regs[idx - 16], E_regs[idx], 2, 0, 0)
        ledger["stage3_small"] += 1
    # c_0 = u_0 * u_0^2 (uses u0, t, c0, p = 4 words!)
    c0 = sim.alloc(12); t = sim.alloc(12)
    _xor_scaled(sim, u0, t, 1, 1)
    xorprod(sim, u0, t, c0); ledger["stage3_small"] += 1
    _xor_scaled(sim, u0, t, 1, 1); sim.release(t)
    for idx in range(24, L):
        xorprod_frob(sim, c0, E_regs[idx - 24], E_regs[idx], 1, 0, 0)  # c_0^2 at z^24
        ledger["stage3_small"] += 1
    p = sim.alloc(12)
    xorprod_frob(sim, u0, c0, p, 2, 0, 0); ledger["stage3_small"] += 1  # u_0^4 c_0 at z^28
    for idx in range(28, L):
        xorprod(sim, p, E_regs[idx - 28], E_regs[idx])
        ledger["stage3_small"] += 1
    ms = sim.hmr(p); payprod_frob(sim, u0, c0, ms, 2, 0, 0); sim.settle(ms)
    # HMR-erase c0
    t = sim.alloc(12); _xor_scaled(sim, u0, t, 1, 1)
    ms = sim.hmr(c0); payprod_fast(sim, u0, t, ms); sim.settle(ms)
    _xor_scaled(sim, u0, t, 1, 1); sim.release(t)

    # (2) Keep u0 alive (1 word); allocate u1 (2 words):
    #   u_1^4 at z^24 into [24..L);
    #   c_1 = u_1 * u_0^2 -> c_1^2 at z^28, u_0^4 c_1 at z^30;
    #   t_2a = u_0 * u_1^2 (part of c_2) -> t_2a^2 at z^32, u_0^4 t_2a at z^32;
    #   if L==36: t_3a = u_1^3 (part of c_3) -> u_0^4 t_3a at z^34.
    u1 = sim.alloc(12)
    ledger["stage3_small"] += _compute_u_scalar(sim, Q_regs, E_regs, 1, u1)
    for idx in range(24, L):
        xorprod_frob(sim, u1, E_regs[idx - 24], E_regs[idx], 2, 0, 0)
        ledger["stage3_small"] += 1
    # c_1 = u_1 * u_0^2
    c1 = sim.alloc(12)
    xorprod_frob(sim, u1, u0, c1, 0, 1, 0); ledger["stage3_small"] += 1
    for idx in range(28, L):
        xorprod_frob(sim, c1, E_regs[idx - 28], E_regs[idx], 1, 0, 0)  # c_1^2 at z^28
        ledger["stage3_small"] += 1
    p = sim.alloc(12)
    xorprod_frob(sim, u0, c1, p, 2, 0, 0); ledger["stage3_small"] += 1  # u_0^4 c_1 at z^30
    for idx in range(30, L):
        xorprod(sim, p, E_regs[idx - 30], E_regs[idx])
        ledger["stage3_small"] += 1
    ms = sim.hmr(p); payprod_frob(sim, u0, c1, ms, 2, 0, 0); sim.settle(ms)
    ms = sim.hmr(c1); payprod_frob(sim, u1, u0, ms, 0, 1, 0); sim.settle(ms)
    # t_2a = u_0 * u_1^2 -> t_2a^2 at z^32 and u_0^4 t_2a at z^32
    t2a = sim.alloc(12)
    xorprod_frob(sim, u0, u1, t2a, 0, 1, 0); ledger["stage3_small"] += 1
    for idx in range(32, L):
        xorprod_frob(sim, t2a, E_regs[idx - 32], E_regs[idx], 1, 0, 0)
        ledger["stage3_small"] += 1
    p = sim.alloc(12)
    xorprod_frob(sim, u0, t2a, p, 2, 0, 0); ledger["stage3_small"] += 1
    for idx in range(32, L):
        xorprod(sim, p, E_regs[idx - 32], E_regs[idx])
        ledger["stage3_small"] += 1
    ms = sim.hmr(p); payprod_frob(sim, u0, t2a, ms, 2, 0, 0); sim.settle(ms)
    ms = sim.hmr(t2a); payprod_frob(sim, u0, u1, ms, 0, 1, 0); sim.settle(ms)
    # If L == 36: t_3a = u_1^3 -> u_0^4 t_3a at z^34 (peak 4 words: u0, u1, t3a, t/p)
    if L == 36:
        t3a = sim.alloc(12); t = sim.alloc(12)
        _xor_scaled(sim, u1, t, 1, 1)
        xorprod(sim, u1, t, t3a); ledger["stage3_small"] += 1
        _xor_scaled(sim, u1, t, 1, 1); sim.release(t)
        p = sim.alloc(12)
        xorprod_frob(sim, u0, t3a, p, 2, 0, 0); ledger["stage3_small"] += 1
        for idx in range(34, L):
            xorprod(sim, p, E_regs[idx - 34], E_regs[idx])
            ledger["stage3_small"] += 1
        ms = sim.hmr(p); payprod_frob(sim, u0, t3a, ms, 2, 0, 0); sim.settle(ms)
        t = sim.alloc(12); _xor_scaled(sim, u1, t, 1, 1)
        ms = sim.hmr(t3a); payprod_fast(sim, u1, t, ms); sim.settle(ms)
        _xor_scaled(sim, u1, t, 1, 1); sim.release(t)
    _hmr_u_scalar(sim, Q_regs, E_regs, 1, u1)

    # (3) u2 (with u0 still alive!): u_2^4 at z^32, t_2b = u_2 * u_0^2 -> t_2b^2 at z^32 and u_0^4 t_2b at z^32
    u2 = sim.alloc(12)
    ledger["stage3_small"] += _compute_u_scalar(sim, Q_regs, E_regs, 2, u2)
    for idx in range(32, L):
        xorprod_frob(sim, u2, E_regs[idx - 32], E_regs[idx], 2, 0, 0)
        ledger["stage3_small"] += 1
    t2b = sim.alloc(12)
    xorprod_frob(sim, u2, u0, t2b, 0, 1, 0); ledger["stage3_small"] += 1
    for idx in range(32, L):
        xorprod_frob(sim, t2b, E_regs[idx - 32], E_regs[idx], 1, 0, 0)
        ledger["stage3_small"] += 1
    p = sim.alloc(12)
    xorprod_frob(sim, u0, t2b, p, 2, 0, 0); ledger["stage3_small"] += 1
    for idx in range(32, L):
        xorprod(sim, p, E_regs[idx - 32], E_regs[idx])
        ledger["stage3_small"] += 1
    ms = sim.hmr(p); payprod_frob(sim, u0, t2b, ms, 2, 0, 0); sim.settle(ms)
    ms = sim.hmr(t2b); payprod_frob(sim, u2, u0, ms, 0, 1, 0); sim.settle(ms)
    _hmr_u_scalar(sim, Q_regs, E_regs, 2, u2)

    # (4) If L == 36: u3 (with u0 alive!) -> t_3b = u_3 * u_0^2 -> u_0^4 t_3b at z^34
    if L == 36:
        u3 = sim.alloc(12)
        ledger["stage3_small"] += _compute_u_scalar(sim, Q_regs, E_regs, 3, u3)
        t3b = sim.alloc(12)
        xorprod_frob(sim, u3, u0, t3b, 0, 1, 0); ledger["stage3_small"] += 1
        p = sim.alloc(12)
        xorprod_frob(sim, u0, t3b, p, 2, 0, 0); ledger["stage3_small"] += 1
        for idx in range(34, L):
            xorprod(sim, p, E_regs[idx - 34], E_regs[idx])
            ledger["stage3_small"] += 1
        ms = sim.hmr(p); payprod_frob(sim, u0, t3b, ms, 2, 0, 0); sim.settle(ms)
        ms = sim.hmr(t3b); payprod_frob(sim, u3, u0, ms, 0, 1, 0); sim.settle(ms)
        _hmr_u_scalar(sim, Q_regs, E_regs, 3, u3)

    # Block B: [12..24) — apply u_0^4 at z^16 into [16..24) while u0 is STILL alive, then HMR-erase u0!
    for idx in range(16, 24):
        xorprod_frob(sim, u0, E_regs[idx - 16], E_regs[idx], 2, 0, 0)
        ledger["stage3_small"] += 1
    _hmr_u_scalar(sim, Q_regs, E_regs, 0, u0)

    # Block B: z^12 u^3 into [12..24) (d_max = 5, 4 spare words!)
    evB = [i for i in range(12, 24) if i % 2 == 0]
    odB = [i for i in range(12, 24) if i % 2 == 1]
    ledger["stage3_u3"] += _eval_u3_block_4words(
        sim, Q_regs, E_regs,
        [E_regs[i] for i in evB], [E_regs[i] for i in odB],
        5, 0, 5, 0, 5
    )

    return ledger

# ---------------------------------------------------------------------------
# 7. Complete Tail-Update Wrappers: (E <-> F) and (H <-> F)
# ---------------------------------------------------------------------------
def tail_E_to_F(sim, D_regs, Q_regs, E_regs, kernel="B15", reverse=False):
    """Exact in-place E <-> F = D * M_{z^2 Q}(E) = E / C (where C^-1 = D + z^2 Q F)."""
    fn = moebius_Q_B15 if kernel == "B15" else moebius_Q_B4
    ledger = Counter()
    if not reverse:
        ledger.update(fn(sim, Q_regs, E_regs))
        ledger["mul_D"] += tri_toeplitz_inplace(sim, D_regs, E_regs, sh=1, inverse=False)
    else:
        ledger["div_D"] += tri_toeplitz_inplace(sim, D_regs, E_regs, sh=1, inverse=True)
        ledger.update(fn(sim, Q_regs, E_regs))
    return ledger

def tail_H_to_F(sim, D_regs, Q_regs, H_regs, kernel="B15"):
    """Exact involutive in-place H <-> F = H / (1 + (z^2 Q / D) H) = D * M_{z^2 Q}(H / D)."""
    fn = moebius_Q_B15 if kernel == "B15" else moebius_Q_B4
    ledger = Counter()
    ledger["div_D"] += tri_toeplitz_inplace(sim, D_regs, H_regs, sh=1, inverse=True)
    ledger.update(fn(sim, Q_regs, H_regs))
    ledger["mul_D"] += tri_toeplitz_inplace(sim, D_regs, H_regs, sh=1, inverse=False)
    return ledger

# ---------------------------------------------------------------------------
# 8. Exact Classical Reference & Algebraic Verification over ALL 102,414 + 631 cases
# ---------------------------------------------------------------------------
def poly_mul_mod(a, b, L):
    return core.prod(a, b)[:L]

def poly_sq_mod(a, L):
    out = np.zeros((L, a.shape[1]), np.int32)
    k = min(len(a), (L + 1) // 2)
    out[0:2 * k:2] = core.sq(a[:k])
    return out

def catalan_frobenius_word(Q, E, D, L):
    """Exact vectorized word reference for D * M_{z^2 Q}(E) mod z^L (L <= 124)."""
    w_cols = E.shape[1]
    z2Q = np.vstack([np.zeros((2, w_cols), np.int32), Q])[:L]
    # Stage 1: e1 = E + z^2 Q E^2
    e1 = E ^ poly_mul_mod(z2Q, poly_sq_mod(E, L), L)
    # Stage 2: w = (z^2 Q e1)^2; F_tilde = e1 * (1 + w + w^3 + w^7 [+ w^15 if L >= 60])
    y = poly_mul_mod(z2Q, e1, L)
    w1 = poly_sq_mod(y, L)
    w2 = poly_sq_mod(w1, L)
    w3 = poly_mul_mod(w1, w2, L)
    w4 = poly_sq_mod(w2, L)
    w7 = poly_mul_mod(w3, w4, L)
    mult = w1 ^ w3 ^ w7
    if L >= 60:
        w8 = poly_sq_mod(w4, L)
        w15 = poly_mul_mod(w7, w8, L)
        mult = mult ^ w15
    mult[0] ^= 1
    F_tilde = poly_mul_mod(e1, mult, L)
    F = poly_mul_mod(D, F_tilde, L)
    return F_tilde, F

def three_stage_frobenius_word(Q, E, D, L):
    """Exact vectorized word reference for 3-stage Frobenius (L <= 36)."""
    assert L <= 36
    w_cols = E.shape[1]
    z2Q = np.vstack([np.zeros((2, w_cols), np.int32), Q])[:L]
    e1 = E ^ poly_mul_mod(z2Q, poly_sq_mod(E, L), L)
    w1 = poly_sq_mod(poly_mul_mod(z2Q, e1, L), L)
    e2 = e1 ^ poly_mul_mod(e1, w1, L)
    w2 = poly_sq_mod(poly_mul_mod(z2Q, e2, L), L)
    w2_2 = poly_sq_mod(w2, L)
    w2_3 = poly_mul_mod(w2, w2_2, L)
    w2_4 = poly_sq_mod(w2_2, L)
    w2_6 = poly_sq_mod(w2_3, L)
    w2_7 = poly_mul_mod(w2_3, w2_4, L)
    mult = w2_3 ^ w2_4 ^ w2_6 ^ w2_7
    mult[0] ^= 1
    F_tilde = poly_mul_mod(e2, mult, L)
    F = poly_mul_mod(D, F_tilde, L)
    return F_tilde, F

def collect_instances():
    """Load ../tmp/S.npy and extract all (D, Q, E, H, F) packets for m=18 (L=34), m=17 (L=36),
    plus ALL 631 directed cases and synthetic zero-edge cases. Verify algebraic identities on ALL.
    """
    x = np.load(core.ROOT / "tmp" / "S.npy", allow_pickle=False, mmap_mode="r")
    oracle = core.read(core.ROOT / "receipts" / "direct.json")["VERIFIED"]
    assert core.sha(x) == oracle["raw_70_moments_sha256"]
    n_weighted = len(x) - 14

    buckets = {18: [], 17: []}  # (D[1..m], Q[0..m-1], E[0..L-1], H[0..L-1], F[0..L-1])
    alg_stats = {
        "weighted": Counter(),
        "historical": Counter(),
        "directed": Counter(),
    }

    def process_batch(s, tag, collect_cut_buckets=False):
        n = 35
        for idx, nn, dd, pp, qq in chair_lifting.convergents(s[:36], 18):
            t = s[:, idx]
            m = len(dd) - 1
            r = n - m
            L = 2 * r
            rec = alg_stats[tag]
            rec[f"cut_{m}"] += len(idx)
            if m == 0:
                rec["no_progress"] += len(idx)
                continue
            if m == 1:
                pp = np.zeros((1, len(idx)), np.int32)
            # Exact reference from lifting.py:
            pred = chair_lifting.series(nn, dd, 70)
            delta = pred[2 * m:] ^ t[2 * m:]
            a_ser = np.zeros((L, len(idx)), np.int32)
            a_ser[2:] = chair_lifting.series(qq, dd, L - 2)
            d2 = core.lift(core.sq(dd))
            H = core.prod(delta, d2)[:L]
            F_moeb = chair_lifting.moebius(H, a_ser)
            # Direct residual E, C from S:
            num = core.plus(core.prod(dd, t), nn)
            den = core.plus(core.prod(qq, t), pp)
            E = num[2 * m:2 * m + L]
            C = den[2 * m - 2:2 * m - 2 + L]
            assert (C[0] == 1).all()
            assert np.array_equal(E, core.prod(dd, delta)[:L])
            assert np.array_equal(H, core.prod(dd, E)[:L])
            # Verify C^-1 = D + z^2 Q F mod z^L
            z2Q = np.vstack([np.zeros((2, len(idx)), np.int32), qq])
            C_inv = core.plus(dd, core.prod(z2Q, F_moeb))[:L]
            prod_CCinv = core.prod(C, C_inv)[:L]
            assert (prod_CCinv[0] == 1).all() and not prod_CCinv[1:].any()
            assert np.array_equal(F_moeb, chair_lifting.series(E, C, L))
            # Verify Catalan-Frobenius word formula (exact for ALL L <= 124!)
            F_tilde_cf, F_cf = catalan_frobenius_word(qq, E, dd, L)
            assert np.array_equal(F_cf, F_moeb)
            # Verify involution: M_{z^2 Q}(F_tilde) == E
            E_back, _ = catalan_frobenius_word(qq, F_tilde_cf, dd, L)
            assert np.array_equal(E_back, E)
            # Verify 3-stage Frobenius when L <= 36
            if L <= 36:
                Ft3, F3 = three_stage_frobenius_word(qq, E, dd, L)
                assert np.array_equal(Ft3, F_tilde_cf) and np.array_equal(F3, F_moeb)
            rec["verified_cases"] += len(idx)
            rec["zero_Q0"] += core.pop(qq[0] == 0)
            rec["zero_H0"] += core.pop(H[0] == 0)
            rec["zero_H0_nonzero_H"] += core.pop((H[0] == 0) & H.any(axis=0))
            rec["zero_H_all"] += core.pop(~H.any(axis=0))
            rec["both_Q0_H0_zero"] += core.pop((qq[0] == 0) & (H[0] == 0))
            if collect_cut_buckets and m in (17, 18):
                buckets[m].append((dd[1:], qq, E, H, F_moeb))

    for k, b in core.batches(x, 4096):
        s = b.T.astype(np.int32)
        process_batch(s, "historical" if k >= n_weighted else "weighted", collect_cut_buckets=True)

    # Directed cases (631 total: 630 from special() + all-zero vector)
    directed_buckets = {18: [], 17: []}
    for _, _, s in chair_direct.special():
        process_batch(s, "directed", collect_cut_buckets=False)
        for idx, nn, dd, pp, qq in chair_lifting.convergents(s[:36], 18):
            m = len(dd) - 1
            if m in (17, 18):
                t = s[:, idx]; L = 2 * (35 - m)
                pred = chair_lifting.series(nn, dd, 70)
                delta = pred[2 * m:] ^ t[2 * m:]
                E = core.prod(dd, delta)[:L]
                H = core.prod(dd, E)[:L]
                _, F = catalan_frobenius_word(qq, E, dd, L)
                directed_buckets[m].append((dd[1:], qq, E, H, F))
    process_batch(np.zeros((70, 1), np.int32), "directed", collect_cut_buckets=False)

    def concat_bucket(lst):
        return tuple(np.hstack([item[j] for item in lst]) for j in range(5))

    main_18 = concat_bucket(buckets[18])
    main_17 = concat_bucket(buckets[17])
    dir_18 = concat_bucket(directed_buckets[18])
    dir_17 = concat_bucket(directed_buckets[17])

    # Explicit synthetic edge-case matrix (deterministic seed) hitting Q[0]=0, H[0]=0, Q=0, H=0, D=1, etc.
    rng = np.random.default_rng(20261228)
    synth = {}
    for m in (18, 17):
        L = 2 * (35 - m)
        n_syn = 64
        D_tail = rng.integers(0, 4096, size=(m, n_syn), dtype=np.int32)
        Q_mat = rng.integers(0, 4096, size=(m, n_syn), dtype=np.int32)
        E_mat = rng.integers(0, 4096, size=(L, n_syn), dtype=np.int32)
        # Edge rows:
        Q_mat[0, 0:16] = 0                 # Q[0] = 0
        E_mat[0, 8:24] = 0                 # E[0] = H[0] = 0 (overlap 8..15 hits BOTH Q[0]=0 & H[0]=0!)
        E_mat[:5, 24:32] = 0               # high-order leading zero in H
        Q_mat[:5, 32:40] = 0               # high-order leading zero in Q
        E_mat[:, 40:44] = 0                # identically zero tail H = E = 0
        Q_mat[:, 44:48] = 0                # identically zero cofactor Q = 0
        D_tail[:, 48:52] = 0               # D = 1
        Q_mat[0, 52:56] = 0; E_mat[:, 52:56] = 0  # both Q[0]=0 and H=0
        D_full = np.vstack([np.ones((1, n_syn), np.int32), D_tail])
        H_mat = core.prod(D_full, E_mat)[:L]
        _, F_mat = catalan_frobenius_word(Q_mat, E_mat, D_full, L)
        _, F3 = three_stage_frobenius_word(Q_mat, E_mat, D_full, L)
        assert np.array_equal(F_mat, F3)
        synth[m] = (D_tail, Q_mat, E_mat, H_mat, F_mat)

    assert main_18[0].shape[1] == 102376  # 102,362 weighted + 14 historical
    assert main_17[0].shape[1] == 38      # 38 weighted
    assert alg_stats["weighted"]["verified_cases"] == 102400
    assert alg_stats["historical"]["verified_cases"] == 14
    assert alg_stats["directed"]["verified_cases"] + alg_stats["directed"]["no_progress"] == 631

    return (main_18, main_17, dir_18, dir_17, synth), alg_stats

# ---------------------------------------------------------------------------
# 9. Exact Gate-Level Verification Runner (Both Ways, Clean Scratch, ALL HMR Signs)
# ---------------------------------------------------------------------------
def verify_gate_circuit(packet, m, mode, kernel, spare_words_cap, chunk_size=102400):
    """Run exact bit-packed reversible gate simulation on ALL columns of `packet` in chunks.
    Verifies forward output, reverse restoration, arbitrary external Z-phase conservation,
    clean scratch, peak qubits, and EVERY HMR sign independently across all shots.
    """
    D_tail, Q_mat, E_mat, H_mat, F_mat = packet
    L = 2 * (35 - m)
    n_total = D_tail.shape[1]
    assert D_tail.shape == (m, n_total) and Q_mat.shape == (m, n_total)
    assert E_mat.shape == (L, n_total) and H_mat.shape == (L, n_total) and F_mat.shape == (L, n_total)

    # Frame: left 2m words hold (D[1..m], Q[0..m-1]), right L=2r words hold payload (E or H).
    # Total persistent live words = m + m + L = 70 words = 840 qubits!
    base_live = 12 * (2 * m + L)
    assert base_live == 840
    inp_payload = E_mat if mode == "E_to_F" else H_mat

    ref_ledger = None
    total_hmr_lanes = 0
    total_nonzero_masks = 0
    max_pending_hmr = 0

    for start in range(0, n_total, chunk_size):
        end = min(n_total, start + chunk_size)
        rows = np.vstack([D_tail[:, start:end], Q_mat[:, start:end], inp_payload[:, start:end]])
        sim = TestSim(rows, 12 * spare_words_cap, base_live)
        D_regs = [list(range(12 * j, 12 * (j + 1))) for j in range(m)]
        Q_regs = [list(range(12 * (m + j), 12 * (m + j + 1))) for j in range(m)]
        P_regs = [list(range(12 * (2 * m + j), 12 * (2 * m + j + 1))) for j in range(L)]

        before = sim.v.copy()
        if mode == "E_to_F":
            fwd_muls = tail_E_to_F(sim, D_regs, Q_regs, P_regs, kernel=kernel, reverse=False)
        else:
            fwd_muls = tail_H_to_F(sim, D_regs, Q_regs, P_regs, kernel=kernel)
        sim.check_clean()

        fwd_T = sim.t_count()
        fwd_hmr = sim.next_mid
        assert fwd_T == 42 * sum(fwd_muls.values())
        # Verify exact output value on EVERY word of D, Q, and F!
        exp_mid = [w for row in np.vstack([D_tail[:, start:end], Q_mat[:, start:end], F_mat[:, start:end]])
                   for w in bitpack(row)]
        assert sim.v[:base_live] == exp_mid, f"Forward mismatch in {mode}/{kernel} m={m}"

        # Inject arbitrary non-trivial external Z-phase on transformed payload F
        ext_phase = 0
        for idx in range(2 * m, 2 * m + L):
            for bit in (0, 3, 7, 11):
                q = 12 * idx + bit
                sim.z_ext(q, sim.one)
                ext_phase ^= sim.v[q]

        # Reverse circuit
        if mode == "E_to_F":
            rev_muls = tail_E_to_F(sim, D_regs, Q_regs, P_regs, kernel=kernel, reverse=True)
        else:
            rev_muls = tail_H_to_F(sim, D_regs, Q_regs, P_regs, kernel=kernel)
        sim.check_clean()

        rev_T = sim.t_count() - fwd_T
        assert rev_T == 42 * sum(rev_muls.values())
        assert sim.v == before, f"Reverse value mismatch in {mode}/{kernel} m={m}"
        assert sim.phase == ext_phase, f"Phase mismatch in {mode}/{kernel} m={m}"
        assert sim.hmr_checked_lanes == sim.next_mid * (end - start)

        ledger = {
            "mode": mode,
            "kernel": kernel,
            "cut_m": m,
            "length_L": L,
            "base_live_Q_in_QD_frame": base_live,
            "base_live_Q_with_separate_N": base_live + 12 * m,
            "spare_qubits_used": sim.peak - base_live,
            "spare_words_used": (sim.peak - base_live) // 12,
            "peak_Q_in_QD_frame": sim.peak,
            "peak_Q_with_separate_N": sim.peak + 12 * m,
            "forward_muls": dict(sorted(fwd_muls.items())),
            "reverse_muls": dict(sorted(rev_muls.items())),
            "forward_total_muls": sum(fwd_muls.values()),
            "reverse_total_muls": sum(rev_muls.values()),
            "forward_T": fwd_T,
            "reverse_T": rev_T,
            "both_ways_T": fwd_T + rev_T,
            "forward_HMR_bits": fwd_hmr,
            "total_HMR_bits": sim.next_mid,
            "ops_both_ways": dict(sorted(sim.ops.items())),
        }
        if ref_ledger is None:
            ref_ledger = ledger
        else:
            assert ref_ledger == ledger
        total_hmr_lanes += sim.hmr_checked_lanes
        total_nonzero_masks += sum(sim.nonzero)
        max_pending_hmr = max(max_pending_hmr, sim.hmr_peak)

    ref_ledger["shots_verified"] = n_total
    ref_ledger["hmr_checked_lanes"] = total_hmr_lanes
    ref_ledger["hmr_nonzero_masks_across_chunks"] = total_nonzero_masks
    ref_ledger["max_pending_hmr_bits"] = max_pending_hmr
    ref_ledger["value_errors"] = 0
    ref_ledger["phase_errors"] = 0
    ref_ledger["hmr_errors"] = 0
    return ref_ledger

# ---------------------------------------------------------------------------
# 10. Parametric Spare-Word Trade-Off (B = 4..15) & Global < 300B DP Analysis
# ---------------------------------------------------------------------------
def parametric_B_curve(L, m):
    """Exact multiplication count of real in-place M_{z^2 Q} and E->F across B = 4..15 spare words."""
    d_full = (L - 1) // 2 - 1  # 15 for L=34, 16 for L=36
    s1 = _stage1_dp(L, m)[0]
    mul_D = _tri_dp(L, m, 1)[0]

    # Exact Stage 2 (B=4 3-stage) and Stage 3 (B=4 3-stage) counts
    s2_b4 = 0
    hi = L
    while hi > 4:
        lo = max(4, hi - 4)
        ev_idx = [i for i in range(lo, hi) if i % 2 == 0]
        od_idx = [i for i in range(lo, hi) if i % 2 == 1]
        d_max = (hi - 1) // 2 - 2
        if d_max == 0:
            s2_b4 += 1 + (hi - lo)
        else:
            a_min = min([x for x in (ev_idx[0] // 2 - 2 if ev_idx else None,
                                     (od_idx[0] - 1) // 2 - 2 if od_idx else None) if x is not None])
            b_max = max([x for x in (ev_idx[-1] // 2 - 2 if ev_idx else None,
                                     (od_idx[-1] - 1) // 2 - 2 if od_idx else None) if x is not None])
            M = _best_wrap_modulus(3 * d_max, a_min, b_max)
            s2_b4 += M * (1 + int(bool(ev_idx)) + int(bool(od_idx)))
        hi = lo

    # Stage 3 (3-stage) for B = 4..13:
    # Block A u^3 (4 words) + Block B u^3 (4 words) + small terms
    dA = (L - 1) // 2 - 6  # 10 for L=34, 11 for L=36
    evA = [i for i in range(24, L) if i % 2 == 0]
    odA = [i for i in range(24, L) if i % 2 == 1]
    MA = _best_wrap_modulus(7 * dA, min(evA[0] // 2 - 6, (odA[0] - 1) // 2 - 6),
                            max(evA[-1] // 2 - 6, (odA[-1] - 1) // 2 - 6))
    MB = _best_wrap_modulus(35, 0, 5)
    s3_u3_b4 = 4 * (MA + MB)
    # Small terms in B=4: exact count matching moebius_Q_B4
    s3_small_b4 = (
        1 + (L - 24) + 1 + (L - 24) + 1 + (L - 28)               # u0, c0
        + 2 + (L - 24) + 1 + (L - 28) + 1 + (L - 30)             # u1, c1
        + 1 + (L - 32) + 1 + (L - 32)                            # t2a
        + (1 + 1 + (L - 34) if L == 36 else 0)                   # t3a
        + 3 + (L - 32) + 1 + (L - 32) + 1 + (L - 32)             # u2, t2b
        + (4 + 1 + 1 + (L - 34) if L == 36 else 0)               # u3, t3b
        + 8                                                      # u0^4 into [16..24)
    )

    # Panel-streaming Stage 2 (for 3-stage, e2 = e1*(1 + z^4 u1)) with p = B - 3 words of u1 held
    def stage2_panel_cost(p):
        """Self-reducing top-down panel schedule for e1 <- e1 * (1 + z^4 u1) using p held + 3 scratch words."""
        N = L
        cost = 0
        while N > 4:
            d = (N - 1) // 2 - 1  # need u1[0..d-1]
            if d <= p:
                # Hold all u1[0..d-1], update E[d..N-1], HMR-erase, recurse N <- d
                cost += _cross_mul_cost(d, d, min(m, d), 0)  # compute u1[0..d-1]
                prot_e = (d + 1) // 2; prot_o = d // 2
                n_e = (N + 1) // 2; n_o = N // 2
                cost += _tri_dp(n_e - prot_e, d, 2)[0] + _cross_mul_cost(n_e - prot_e, prot_e, d, prot_e - 2)
                cost += _tri_dp(n_o - prot_o, d, 2)[0] + _cross_mul_cost(n_o - prot_o, prot_o, d, prot_o - 2)
                N = d
            else:
                # Top target block E[T..N-1] with N - T <= 2p + 4 and T >= d
                T = max(d, N - (2 * p + 4))
                # Panel 0: u1[0..p-1]
                cost += _cross_mul_cost(p, p, min(m, p), 0)
                prot_e = (T + 1) // 2; prot_o = T // 2
                n_e = (N + 1) // 2; n_o = N // 2
                cost += _tri_dp(n_e - prot_e, p, 2)[0] + _cross_mul_cost(n_e - prot_e, prot_e, p, prot_e - 2)
                cost += _tri_dp(n_o - prot_o, p, 2)[0] + _cross_mul_cost(n_o - prot_o, prot_o, p, prot_o - 2)
                # Remaining panels [a..b) of size <= p (disjoint from E[T..N-1]!)
                a = p
                while a < d:
                    b = min(d, a + p)
                    # Build u1[a..b-1] from Q[0..b-1], E[0..b-1]
                    cost += _cross_mul_cost(b - a, b, min(m, b), a)
                    # Apply u1[a..b-1] at shifts 2a+4..2b+2 into E[T..N-1]
                    ev_t = [i for i in range(T, N) if i % 2 == 0 and i >= 2 * a + 4]
                    od_t = [i for i in range(T, N) if i % 2 == 1 and i >= 2 * a + 4]
                    if ev_t:
                        r0 = ev_t[0] // 2; r1 = ev_t[-1] // 2 + 1
                        k_hi = r1 - 1 - (a + 2) + 1
                        cost += _cross_mul_cost(r1 - r0, k_hi, b - a, r0 - (a + 2))
                    if od_t:
                        r0 = (od_t[0] - 1) // 2; r1 = (od_t[-1] - 1) // 2 + 1
                        k_hi = r1 - 1 - (a + 2) + 1
                        cost += _cross_mul_cost(r1 - r0, k_hi, b - a, r0 - (a + 2))
                    a = b
                N = T
        return cost

    # For B >= 9 (p >= 6): Block B of Stage 3 ([12..24)) can hold u[0..5] (6 words) + 3 scratch = 9 words!
    # Compute u[0..5] (11 muls), c[0..5] via 6-word in-place or direct? Even simpler:
    # u[0..5] (6 words) -> c[0..5] needs 6+6=12 -> at B=15 Catalan-Frobenius merges Stage 2 & 3!
    # Exact Catalan-Frobenius cost for B = 14 (p = 11) and B = 15 (p = 12):
    def cf_exact_cost(p_hold):
        assert p_hold in (11, 12)
        c = s1
        c += _cross_mul_cost(p_hold, p_hold, min(m, p_hold), 0)  # u[0..p-1]
        # u -> K_tail -> u (2x): blocks [4..8) and [8..p_hold)
        kt = 0
        for lo, hi in ((4, 8), (8, p_hold)):
            c_lo, c_hi = lo - 4, hi - 4
            r0 = (c_lo + 1) // 2; r1 = (c_hi - 1) // 2 + 1
            if r0 < r1:
                kt += _cross_mul_cost(r1 - r0, r1, r1, r0)
            r0 = c_lo // 2; r1 = (c_hi - 2) // 2 + 1
            if r0 < r1:
                kt += _cross_mul_cost(r1 - r0, r1, r1, r0)
        c += 2 * kt
        # Apply K_tail[0..p-1] to E[d_full..L-1]
        n_e = (L + 1) // 2; n_o = L // 2
        pe = (d_full + 1) // 2; po = d_full // 2
        c += _tri_dp(n_e - pe, p_hold, 2)[0] + _cross_mul_cost(n_e - pe, pe, p_hold, pe - 2)
        c += _tri_dp(n_o - po, p_hold, 2)[0] + _cross_mul_cost(n_o - po, po, p_hold, po - 2)
        # Apply c[p_hold-4 .. d_full-5] scalar-by-scalar
        for idx_k in range(p_hold, d_full):
            k = idx_k - 4
            c += (k // 2 + 1) + (L - (2 * idx_k + 4))
        # Apply u_0^4 c[0 .. d_full-13]
        n_u7 = d_full - 12
        for r in range(n_u7):
            c += (r // 2 + 1) + 1 + (L - (28 + 2 * r))
        # Build & apply u[p_hold .. d_full-1]
        n_uhi = d_full - p_hold
        c += _cross_mul_cost(n_uhi, d_full, min(m, d_full), p_hold)
        t_start = 2 * p_hold + 4
        ev_n = len(range(t_start, L, 2))
        od_n = len(range(t_start + 1, L, 2))
        c += _cross_mul_cost(ev_n, ev_n, n_uhi, 0) + _cross_mul_cost(od_n, od_n, n_uhi, 0)
        # Recurse on E[0..d_full-1] with kept u[0..5]
        c += 4  # u[4..5] <-> K_tail[4..5] (2 + 2)
        ne_m = (d_full + 1) // 2; no_m = d_full // 2
        c += _tri_dp(ne_m - 3, 6, 2)[0] + _cross_mul_cost(ne_m - 3, 3, 6, 1)
        c += _tri_dp(no_m - 3, 6, 2)[0] + _cross_mul_cost(no_m - 3, 3, 6, 1)
        c += 2  # base E[4..5]
        return c

    rows = []
    for B in range(4, 16):
        p = B - 3
        s2_best = min(s2_b4, stage2_panel_cost(p))
        s2_alg = "3word_wrap" if s2_b4 <= stage2_panel_cost(p) else f"panel_p{p}"
        m_3stage = s1 + s2_best + s3_u3_b4 + s3_small_b4
        if B == 15:
            m_cf = cf_exact_cost(12)
            best_M = m_cf
            best_alg = "catalan_frobenius_2stage_p12"
        elif B == 14 and L == 34:
            # For L=34, d_full-5 = 10 < 11, so u[0..10] suffices for c[7..10]!
            m_cf = cf_exact_cost(11)
            best_M = m_cf
            best_alg = "catalan_frobenius_2stage_p11"
        else:
            best_M = m_3stage
            best_alg = f"frobenius_3stage_{s2_alg}"
        # Compare against price.py counterfactual C + tri at slots = B
        price_C = (L - 1) + math.ceil((L - 1) / B) * (m - 1)
        price_tri = chair_price.tri(L)
        rows.append({
            "B_spare_words": B,
            "spare_qubits": 12 * B,
            "Q_in_QD_frame": 840 + 12 * B,
            "Q_with_separate_N": 840 + 12 * (m + B),
            "algorithm": best_alg,
            "M_z2Q_muls_one_way": best_M,
            "mul_D_muls_one_way": mul_D,
            "E_to_F_muls_one_way": best_M + mul_D,
            "H_to_F_muls_one_way": best_M + 2 * mul_D,
            "E_to_F_T_both_ways": 84 * (best_M + mul_D),
            "H_to_F_T_both_ways": 84 * (best_M + 2 * mul_D),
            "price_py_counterfactual_C_plus_tri_muls": price_C + price_tri,
            "excess_E_to_F_over_price_py_muls_one_way": (best_M + mul_D) - (price_C + price_tri),
            "excess_E_to_F_over_price_py_T_both_ways": 84 * ((best_M + mul_D) - (price_C + price_tri)),
        })
    return rows

def global_dp_with_real_moebius():
    """Replace price.py's unphysical C+tri in middle(m, r, slots) with our REAL in-place E->F cost
    for EVERY tree level (m, r) and width Q in 889..1150, keeping price.py's optimistic merge/E/refresh/leaf
    unchanged, to test whether real in-place Möbius can ever reach < 300B.
    """
    @cache
    def real_E_to_F_muls(m, r, B):
        """Optimistic lower bound on our real in-place E->F = D * M_{z^2 Q}(E) for general (m, r, B)."""
        L = 2 * r
        if L <= 2:
            return _tri_dp(L, m, 1)[0]
        s1 = _stage1_dp(L, m)[0]
        mul_D = _tri_dp(L, m, 1)[0]
        if L <= 4:
            # X^2 == 0 mod z^4 -> ONLY Stage 1 + mul_D!
            return s1 + mul_D
        # General lower bound on Stage 2 (even granting all u held in spare words when B >= d_full + 3):
        d_full = (L - 1) // 2 - 1
        # Even if Stage 2 holds all d_full words of K_tail for free, it must still:
        # (a) compute u[0..d_full-1] = (Q * e1)^2 (at least 2*d_full - 1 if d_full <= m else d_full + m - 1)
        # (b) apply K_tail (even + odd, shift 2): tri(ceil(L/2), sh=2) + tri(floor(L/2), sh=2)
        u_build = _cross_mul_cost(d_full, d_full, min(m, d_full), 0)
        apply_k = _tri_dp((L + 1) // 2, d_full, 2)[0] + _tri_dp(L // 2, d_full, 2)[0]
        # Plus u^3 term when L > 12 (d_full > 4):
        kt = 0
        if d_full > 4:
            n_c = d_full - 4
            # at least 2*(even + odd of u*u^2 mod x^{n_c}) if computed and uncomputed, or 1x optimistic
            kt = _cross_mul_cost((n_c + 1) // 2, (n_c + 1) // 2, (n_c + 1) // 2, 0) + \
                 _cross_mul_cost(n_c // 2, n_c // 2, n_c // 2, 0)
        # For L in (34, 36) and B in 4..15, use our exact parametric table value!
        if L in (34, 36) and 4 <= B <= 15:
            tab = parametric_B_curve(L, m)
            return tab[B - 4]["E_to_F_muls_one_way"]
        return s1 + u_build + apply_k + kt + mul_D

    def middle_real(m, r, slots):
        L = 2 * r
        return chair_price.merge(m, r) + (m + L - 1) + real_E_to_F_muls(m, r, max(4, slots))

    @cache
    def dp_real(n, b, min_words):
        if n == 1:
            return 1, 0, "leaf"
        vals = []
        for m in range(1, n):
            r = n - m
            lhs = dp_real(m, b, min_words)[0]
            if b >= m + min_words:
                vals.append((lhs + dp_real(r, b - m, min_words)[0] + middle_real(m, r, b - m), m, "hold"))
            vals.append((lhs + dp_real(r, b, min_words)[0] + middle_real(m, r, b) + chair_price.refresh(m), m, "refresh"))
        return min(vals)

    leaf = core.read(core.ROOT / "receipts" / "leaf.json")["VERIFIED"]["ledger"]
    extra = 35 * (leaf["forward"] + leaf["reverse"] - 84)
    middle_T = chair_price.scalar_trace()["whole_both_ways"]

    best_DN = None
    best_DK = None
    best_fixed_m18_DN = None
    samples = {}
    for q in range(889, 1151):
        b = (q - 840) // 12
        residue = (q - 840) % 12
        req = math.ceil((leaf["aux"] - residue) / 12)
        val, top_m, decision = dp_real(35, b, req)
        front_T = val * 84 + extra
        dn_score = core.score(q, front_T + core.COST + core.S3)
        dk_score = core.score(q, front_T + middle_T + core.COST)
        # Also evaluate forced top cut m=18 (r=17, L=34, matching lifting.py's actual top cut)
        c18 = [dp_real(18, b, req)[0] + dp_real(17, b, req)[0] + middle_real(18, 17, b) + chair_price.refresh(18)]
        if b >= 18 + req:
            c18.append(dp_real(18, b, req)[0] + dp_real(17, b - 18, req)[0] + middle_real(18, 17, b - 18))
        front_T_18 = min(c18) * 84 + extra
        dn_score_18 = core.score(q, front_T_18 + core.COST + core.S3)
        row = {
            "Q": q,
            "spare_words": b,
            "top_m": top_m,
            "decision": decision,
            "front_T": front_T,
            "DN_budget_T": round(core.limits(q)["DN"], 4),
            "DN_score_B": round(dn_score, 6),
            "DK_score_B": round(dk_score, 6),
            "excess_over_DN_budget_T": round(front_T - core.limits(q)["DN"], 4),
            "forced_m18_front_T": front_T_18,
            "forced_m18_DN_score_B": round(dn_score_18, 6),
        }
        if best_DN is None or dn_score < best_DN["DN_score_B"]:
            best_DN = row
        if best_DK is None or dk_score < best_DK["DK_score_B"]:
            best_DK = row
        if best_fixed_m18_DN is None or dn_score_18 < best_fixed_m18_DN["forced_m18_DN_score_B"]:
            best_fixed_m18_DN = row
        if q in (889, 900, 924, 960, 1020):
            samples[str(q)] = row

    assert best_DN["DN_score_B"] > 300.0 and best_DK["DK_score_B"] > 300.0
    assert best_fixed_m18_DN["forced_m18_DN_score_B"] > 300.0
    return {"best_DN": best_DN, "best_DK": best_DK, "best_forced_m18_DN": best_fixed_m18_DN, "selected_Q": samples}

# ---------------------------------------------------------------------------
# 11. Main Entry Point
# ---------------------------------------------------------------------------
def main():
    print("Step 1: Algebraic verification on 102,400 weighted + 14 historical + 631 directed...", flush=True)
    (main_18, main_17, dir_18, dir_17, synth), alg_stats = collect_instances()
    print("VERIFIED algebraic identities:", {k: dict(v) for k, v in alg_stats.items()}, flush=True)

    print("Step 2: Gate-level verification on small/edge/directed & L=36 cohorts first...", flush=True)
    gate_results = {}
    # Fast smoke & edge verification (synthetic edge cases + L=36 main 38 shots + directed)
    gate_results["B15_E_to_F_L34_synth_edges"] = verify_gate_circuit(synth[18], 18, "E_to_F", "B15", 15)
    gate_results["B15_E_to_F_L36_synth_edges"] = verify_gate_circuit(synth[17], 17, "E_to_F", "B15", 15)
    gate_results["B15_H_to_F_L34_synth_edges"] = verify_gate_circuit(synth[18], 18, "H_to_F", "B15", 15)
    gate_results["B15_H_to_F_L36_synth_edges"] = verify_gate_circuit(synth[17], 17, "H_to_F", "B15", 15)
    gate_results["B15_E_to_F_L36_main"] = verify_gate_circuit(main_17, 17, "E_to_F", "B15", 15)
    gate_results["B15_H_to_F_L36_main"] = verify_gate_circuit(main_17, 17, "H_to_F", "B15", 15)
    gate_results["B15_E_to_F_L34_directed"] = verify_gate_circuit(dir_18, 18, "E_to_F", "B15", 15)
    gate_results["B15_E_to_F_L36_directed"] = verify_gate_circuit(dir_17, 17, "E_to_F", "B15", 15)
    print("VERIFIED B15 edge/directed/L36:",
          "L34 E->F", gate_results["B15_E_to_F_L34_synth_edges"]["forward_T"], "T/dir,",
          gate_results["B15_E_to_F_L34_synth_edges"]["spare_words_used"], "words;",
          "L36 E->F", gate_results["B15_E_to_F_L36_main"]["forward_T"], "T/dir,",
          gate_results["B15_E_to_F_L36_main"]["spare_words_used"], "words", flush=True)

    gate_results["B4_E_to_F_L34_synth_edges"] = verify_gate_circuit(synth[18], 18, "E_to_F", "B4", 4)
    gate_results["B4_E_to_F_L36_synth_edges"] = verify_gate_circuit(synth[17], 17, "E_to_F", "B4", 4)
    gate_results["B4_H_to_F_L34_synth_edges"] = verify_gate_circuit(synth[18], 18, "H_to_F", "B4", 4)
    gate_results["B4_H_to_F_L36_synth_edges"] = verify_gate_circuit(synth[17], 17, "H_to_F", "B4", 4)
    gate_results["B4_E_to_F_L36_main"] = verify_gate_circuit(main_17, 17, "E_to_F", "B4", 4)
    gate_results["B4_H_to_F_L36_main"] = verify_gate_circuit(main_17, 17, "H_to_F", "B4", 4)
    gate_results["B4_E_to_F_L34_directed"] = verify_gate_circuit(dir_18, 18, "E_to_F", "B4", 4)
    gate_results["B4_E_to_F_L36_directed"] = verify_gate_circuit(dir_17, 17, "E_to_F", "B4", 4)
    print("VERIFIED B4 edge/directed/L36:",
          "L34 E->F", gate_results["B4_E_to_F_L34_synth_edges"]["forward_T"], "T/dir,",
          gate_results["B4_E_to_F_L34_synth_edges"]["spare_words_used"], "words;",
          "L36 E->F", gate_results["B4_E_to_F_L36_main"]["forward_T"], "T/dir,",
          gate_results["B4_E_to_F_L36_main"]["spare_words_used"], "words", flush=True)

    print("Step 3: Full 102,376-shot gate-level verification (L=34: 102,362 weighted + 14 historical)...", flush=True)
    gate_results["B15_E_to_F_L34_main"] = verify_gate_circuit(main_18, 18, "E_to_F", "B15", 15)
    print("VERIFIED B15 E->F L=34 (102376 shots):",
          gate_results["B15_E_to_F_L34_main"]["forward_T"], "T/dir,",
          gate_results["B15_E_to_F_L34_main"]["spare_words_used"], "spare words", flush=True)

    gate_results["B15_H_to_F_L34_main"] = verify_gate_circuit(main_18, 18, "H_to_F", "B15", 15)
    print("VERIFIED B15 H->F L=34 (102376 shots):",
          gate_results["B15_H_to_F_L34_main"]["forward_T"], "T/dir,",
          gate_results["B15_H_to_F_L34_main"]["spare_words_used"], "spare words", flush=True)

    gate_results["B4_E_to_F_L34_main"] = verify_gate_circuit(main_18, 18, "E_to_F", "B4", 4)
    print("VERIFIED B4 E->F L=34 (102376 shots):",
          gate_results["B4_E_to_F_L34_main"]["forward_T"], "T/dir,",
          gate_results["B4_E_to_F_L34_main"]["spare_words_used"], "spare words", flush=True)

    print("Step 4: Parametric B=4..15 ledger & global <300B DP integration...", flush=True)
    curve_34 = parametric_B_curve(34, 18)
    curve_36 = parametric_B_curve(36, 17)
    # Cross-check exact compiled gate counts against parametric curve!
    assert gate_results["B15_E_to_F_L34_main"]["forward_total_muls"] == curve_34[-1]["E_to_F_muls_one_way"]
    assert gate_results["B15_E_to_F_L36_main"]["forward_total_muls"] == curve_36[-1]["E_to_F_muls_one_way"]
    assert gate_results["B4_E_to_F_L34_main"]["forward_total_muls"] == curve_34[0]["E_to_F_muls_one_way"]
    assert gate_results["B4_E_to_F_L36_main"]["forward_total_muls"] == curve_36[0]["E_to_F_muls_one_way"]

    dp_screen = global_dp_with_real_moebius()
    print("VERIFIED global DP with real in-place Möbius:", dp_screen["best_DN"], flush=True)

    # Deterministic receipt.json (no volatile timestamps or RSS values inside JSON!)
    receipt = {
        "VERIFIED": {
            "scope": (
                "Exact in-place reversible gate-level Möbius tail updates E <-> F = D * M_{z^2 Q}(E) = E/C "
                "and H <-> F = H/(1 + (z^2 Q / D) H) at normalized top cuts m=18 (L=34) and m=17 (L=36), "
                "using 4..15 spare words in the 840-qubit (D, Q, payload) frame (or +12m if N is retained). "
                "No cut selector, no (N,D)<->(Q,D) cofactor transform, no E formation, and no 2x2 merge claimed."
            ),
            "input_S_sha256": core.read(core.ROOT / "receipts" / "direct.json")["VERIFIED"]["raw_70_moments_sha256"],
            "imported_gate_library_sha256": core.digest(core.C1 / "neon_walk" / "check.py"),
            "algebraic_verification": {k: dict(sorted(v.items())) for k, v in alg_stats.items()},
            "stage1_optimal_muls": {
                "L34_m18": _stage1_dp(34, 18)[0],
                "L36_m17": _stage1_dp(36, 17)[0],
            },
            "tri_D_optimal_muls": {
                "L34_m18": _tri_dp(34, 18, 1)[0],
                "L36_m17": _tri_dp(36, 17, 1)[0],
            },
            "gate_verified_circuits": gate_results,
            "total_hmr_lanes_checked": sum(v["hmr_checked_lanes"] for v in gate_results.values()),
            "all_value_phase_hmr_errors": 0,
            "parametric_ledger_L34_m18": curve_34,
            "parametric_ledger_L36_m17": curve_36,
        },
        "PROJECTED": {
            "global_DP_screen_with_real_inplace_moebius": dp_screen,
            "structural_obstructions": [
                "Accessing A = z^2 Q / D directly via recurrence requires m in {17, 18} > 15 words of LFSR state; full A takes 32..34 words.",
                "Direct in-place F = E * (D + z^2 Q F) simultaneously requires low E_{<k} and low F_{<k-1}; online C = (D + z^2 Q F)^-1 requires up to 33..35 words of state.",
                f"Even with exact D-conjugation (eliminating A and C completely) and 2-stage Catalan-Frobenius telescoping, real in-place E->F costs {curve_34[-1]['E_to_F_muls_one_way']} muls/dir (B=15) to {curve_34[0]['E_to_F_muls_one_way']} muls/dir (B=4) at L=34 (and {curve_36[-1]['E_to_F_muls_one_way']}..{curve_36[0]['E_to_F_muls_one_way']} muls/dir at L=36), strictly exceeding price.py's already-failing (>300B) counterfactual C+tri (225..327 muls/dir at L=34).",
                "Supplying Q (m=17..18 words) itself either adds 12m = 204..216 qubits (Q >= 1092..1236) or requires an in-place reversible (N,D)<->(Q,D) modular inversion on top of the tail update."
            ],
            "complete_Q": None,
            "charged_T": None,
            "net_saving": None,
            "build": False,
        },
    }
    txt = json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    (HERE / "receipt.json").write_text(txt, encoding="utf-8")
    print("WROTE deterministic receipt.json sha256:", hashlib.sha256(txt.encode("utf-8")).hexdigest(), flush=True)

if __name__ == "__main__":
    main()
