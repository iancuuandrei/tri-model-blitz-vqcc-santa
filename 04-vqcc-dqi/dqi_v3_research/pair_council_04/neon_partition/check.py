# SPDX-License-Identifier: Apache-2.0
"""Council 4 · neon_partition: Algebraic root-pair extraction for F_r over GF(2^12) (mod 0x1053).

Addresses the prior 11-fold additive Graeffe cost (15,708 T one-way / 31,416 T both ways at r=35)
and the impossibility of storing a second dense polynomial (Q=1,260), without redoing the same
construction. Evaluates finite-field additive subspaces, Lagrange & finite differences, reversible
folding, subfield descent, characteristic-2 tangent Graeffe, and amortized in-place deflation.

Suites:
  Suite 1: Exact additive-subspace folding taxonomy (numeric 0x1053 vs subfield-aligned GF(64),
           GF(16), GF(8)), Linear Kneser rank checks, exact integer worst-case fiber bounds,
           in-place reversible folding impossibility theorem, global width ceiling Q_max = 1,101,
           and clean-ancilla growth across all odd degrees r = 35, 33, ..., 3.
  Suite 2: Exact reversible pebbling DP (Bennett 1989) for top-down bit extraction on full (L=11)
           and Hermite-jet truncated (L=8) chains, dirty-bank bilinear cross-term witness &
           clean-window bandwidth bound on S_0..S_34, and homomorphic anti-amortization proof.
  Suite 3: Three new constructive folding refinements (algebraic verification):
           (3A) Hermite-jet truncated folding F_h mod M_h (305 vs 374 mul12 at r=35);
           (3B) Subfield-aligned GF(64) flag with verified 15-T mul6 (10,083 T one-way, -35.8%);
           (3C) Characteristic-2 scaling additive tangent Graeffe X -> (1+eps)X recovering x on
                n_y=1 and (s, p) on n_y=2 with 0 unwind folds, plus explicit n_y>=3 witness.
  Suite 4: Finite-difference annihilation (Moore power-sum identity & LCH novel basis),
           direct algebraic degree bound (weighted >= 4,094, total/matrix >= 117) on D_35 alone,
           direct boolean degree/rank bounds on single-word pencil D_t = X^35 + t and affine
           factor slices D = Q * T, and multiplicative Graeffe (4095 = 3^2*5*7*13) audit.
  Suite 5: Full literal gate-level bit-parallel verification (CX, CCX, SWAP, HMR, CZ_IF) of the
           new Asymmetric In-Place Quadratic Deflation/Re-Multiplication Engine across ALL 17 odd
           stages r = 35, 33, ..., 3 on 102,400 w_k^2 + 40 shared directed + 120 extra singular/edge
           cases: Zero-Ancilla 0-HMR Karatsuba B=2 forward (18,564 T) + 1-Word-Ancilla Toom-3
           Fibonacci-HMR reverse (16,422 T, Q=876), 0 errors, 0 unpaid HMR coefficients.
"""
from collections import Counter
from functools import lru_cache
import hashlib
import json
from math import comb, isqrt, log2
import os
from pathlib import Path
import random
import sys
import time
import numpy as np
import psutil

assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
assert all(
    os.environ.get(k) == "1"
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
)

HERE = Path(__file__).resolve().parent
RESEARCH_ROOT = HERE.parents[1]
CLEAN_RECEIPTS = RESEARCH_ROOT / "clean_sheet_290" / "receipts"
P2_DIR = RESEARCH_ROOT / "pair_council_02"
P3_DIR = RESEARCH_ROOT / "pair_council_03"

MOD = 0x1053
Q_FIELD = 4096
M_FIELD = 4095
R0 = 1.1912604648115832
PRIOR_VERIFIED_T = 200774
PS = psutil.Process()


# ---------------------------------------------------------------------------
# 1. Clean-room GF(2^12) arithmetic (modulus 0x1053, primitive element 2)
# ---------------------------------------------------------------------------
def mul(a, b):
    v = 0
    while b:
        if b & 1:
            v ^= a
        a <<= 1
        if a & Q_FIELD:
            a ^= MOD
        b >>= 1
    return v


def frob(x, k=1):
    for _ in range(k % 12):
        x = mul(x, x)
    return x


def trace(x):
    y = 0
    c = x
    for _ in range(12):
        y ^= c
        c = mul(c, c)
    assert y in (0, 1)
    return y


POW_LIST = [0, 1]
for _ in range(M_FIELD - 1):
    POW_LIST.append(mul(POW_LIST[-1], 2))
assert len(set(POW_LIST[1:])) == M_FIELD and mul(POW_LIST[-1], 2) == 1
EXP_NP = np.asarray(POW_LIST, dtype=np.uint16)
LOG_NP = np.zeros(Q_FIELD, dtype=np.int32)
LOG_NP[EXP_NP[1:]] = np.arange(M_FIELD, dtype=np.int32)
EXP_TAB = POW_LIST[1:] * 2
LOG_TAB = LOG_NP.tolist()


def fmul(a, b):
    return EXP_TAB[LOG_TAB[a] + LOG_TAB[b]] if (a and b) else 0


def finv(a):
    return 0 if a == 0 else EXP_TAB[M_FIELD - LOG_TAB[a]]


def fpow(a, e):
    if e == 0:
        return 1
    if a == 0:
        return 0
    return EXP_TAB[(LOG_TAB[a] * e) % M_FIELD]


def vmul_np(a, b):
    idx = (LOG_NP[a] + LOG_NP[b]) % M_FIELD
    out = EXP_NP[1 + idx]
    out[(a == 0) | (b == 0)] = 0
    return out


def bits12(x):
    return [i for i in range(12) if (x >> i) & 1]


# Verify and load 42-term symmetric GF(2^12) bilinear table.
SHEAR_TERMS = [
    (int(f), int(m))
    for f, m in json.loads((CLEAN_RECEIPTS / "shear.json").read_text(encoding="utf-8"))["VERIFIED"]["terms"]
]
assert len(SHEAR_TERMS) == 42
for _i in range(12):
    for _j in range(12):
        _z = 0
        for _f, _m in SHEAR_TERMS:
            if ((_f >> _i) & (_f >> _j) & 1):
                _z ^= _m
        assert _z == mul(1 << _i, 1 << _j)


# ---------------------------------------------------------------------------
# 2. Polynomial and GF(2) linear algebra helpers
# ---------------------------------------------------------------------------
def p_trim(p):
    p = list(p)
    while p and p[-1] == 0:
        p.pop()
    return p


def p_add(a, b):
    n = max(len(a), len(b))
    out = [0] * n
    for i, v in enumerate(a):
        out[i] ^= v
    for i, v in enumerate(b):
        out[i] ^= v
    return p_trim(out)


def p_mul(a, b):
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, u in enumerate(a):
        if u:
            for j, v in enumerate(b):
                if v:
                    out[i + j] ^= fmul(u, v)
    return p_trim(out)


def p_eval(p, x):
    acc = 0
    for c in reversed(p):
        acc = fmul(acc, x) ^ c
    return acc


def p_deriv(p):
    return p_trim([p[i] if (i & 1) else 0 for i in range(1, len(p))])


def p_hasse(p, k):
    """k-th Hasse derivative in characteristic 2: coeff j -> comb(j, k) mod 2 = ((j & k) == k)."""
    out = []
    for j in range(k, len(p)):
        out.append(p[j] if ((j & k) == k) else 0)
    return p_trim(out)


def p_from_roots(roots):
    p = [1]
    for r in roots:
        p = p_mul(p, [r, 1])
    return p


def p_divmod(a, b):
    b = p_trim(b)
    assert b
    rem = p_trim(a)
    if len(rem) < len(b):
        return [], rem
    q = [0] * (len(rem) - len(b) + 1)
    inv_lc = finv(b[-1])
    while len(rem) >= len(b):
        sh = len(rem) - len(b)
        c = fmul(rem[-1], inv_lc)
        q[sh] = c
        for i, v in enumerate(b):
            if v:
                rem[i + sh] ^= fmul(v, c)
        rem = p_trim(rem)
    return p_trim(q), rem


def p_shift(p, c):
    """Compute p(X + c) in characteristic 2."""
    n = len(p)
    out = [0] * n
    for j, coeff in enumerate(p):
        if not coeff:
            continue
        # (X + c)^j = sum_{i<=j, (i&j)==i} c^{j-i} X^i
        sub = j
        while True:
            out[sub] ^= fmul(coeff, fpow(c, j - sub))
            if sub == 0:
                break
            sub = (sub - 1) & j
    return p_trim(out)


def f2_rank_ints(rows):
    basis = {}
    for r in rows:
        v = int(r)
        while v:
            b = v.bit_length() - 1
            if b in basis:
                v ^= basis[b]
            else:
                basis[b] = v
                break
    return len(basis)


def f2_subspace_span(elems):
    basis = []
    for e in elems:
        v = int(e)
        for b in basis:
            if v ^ b < v:
                v ^= b
        if v:
            basis.append(v)
            basis.sort(reverse=True)
    return basis


def f2_invert_12x12(cols):
    """Invert a 12x12 F2 matrix given as 12 column bitmasks (col j = image of 2^j)."""
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(12)) for i in range(12)]
    inv = [1 << i for i in range(12)]
    for col in range(12):
        piv = next((r for r in range(col, 12) if (rows[r] >> col) & 1), None)
        assert piv is not None, "singular 12x12 F2 matrix"
        rows[col], rows[piv] = rows[piv], rows[col]
        inv[col], inv[piv] = inv[piv], inv[col]
        for r in range(12):
            if r != col and ((rows[r] >> col) & 1):
                rows[r] ^= rows[col]
                inv[r] ^= inv[col]
    # Convert inv rows back to column bitmasks
    inv_cols = [sum(((inv[i] >> j) & 1) << i for i in range(12)) for j in range(12)]
    for x in range(12):
        y = 0
        for b in range(12):
            if (cols[x] >> b) & 1:
                y ^= inv_cols[b]
        assert y == (1 << x)
    return inv_cols


def apply_f2_mat(cols, x):
    y = 0
    for j in range(12):
        if (x >> j) & 1:
            y ^= cols[j]
    return y


# ---------------------------------------------------------------------------
# 3. Additive subspace chains & exact folding helpers
# ---------------------------------------------------------------------------
def build_subspace_chain(basis_vecs):
    """Given 12 F2-linearly independent vectors v_0..v_11 spanning GF(2^12),
    build the subspace chain V_h = span(v_0..v_{h-1}), linearized polynomials s_h,
    steps w_h = s_h(v_h), images Im(s_h), and linear derivative constants c_{h,0} = s_h'(0).
    """
    assert len(basis_vecs) == 12 and f2_rank_ints(basis_vecs) == 12
    s_vals = [list(range(Q_FIELD))]  # s_0(x) = x
    w_list = []
    c0_list = [1]  # s_0'(0) = 1
    c1_list = [0]  # coeff of X^2 in s_0(X)
    # Also store explicit linearized coefficients of s_h(X) = sum_{j=0}^h a_j X^{2^j}
    lin_coeffs = [[1]]
    for h in range(12):
        wh = s_vals[h][basis_vecs[h]]
        assert wh != 0
        w_list.append(wh)
        prev = s_vals[h]
        nxt = [fmul(y, y) ^ fmul(wh, y) for y in prev]
        s_vals.append(nxt)
        # s_{h+1}(X) = s_h(X)^2 + w_h * s_h(X)
        pc = lin_coeffs[h]
        nc = [0] * (h + 2)
        for j, cj in enumerate(pc):
            nc[j] ^= fmul(wh, cj)
            nc[j + 1] ^= fmul(cj, cj)
        lin_coeffs.append(nc)
        c0_list.append(nc[0])
        c1_list.append(nc[1] if len(nc) > 1 else 0)
    assert all(y == 0 for y in s_vals[12])
    images = [sorted(set(s_vals[h])) for h in range(13)]
    for h in range(13):
        assert len(images[h]) == (1 << (12 - h))
    return dict(
        basis=list(basis_vecs),
        s_vals=s_vals,
        w=w_list,
        c0=c0_list,
        c1=c1_list,
        lin_coeffs=lin_coeffs,
        images=images,
    )


def decompose_quad_basis(poly, w):
    """Express poly(Y) uniquely as P(Z) + Y*Q(Z) with Z = Y^2 + w*Y (purely linear, 0 T)."""
    # Divide poly by (Y^2 + w*Y) iteratively, or evaluate iteratively from top.
    # For monic odd degree r=2m+1, deg(P)<=m, deg(Q)=m (monic).
    rem = list(poly)
    P = []
    Q = []
    # Synthetic division by Z = Y^2 + w*Y yields remainders p_k + q_k*Y
    # Actually simplest exact recursion:
    # poly(Y) = sum_{k=0}^m (p_k + q_k Y) (Y^2 + wY)^k
    cur = p_trim(rem)
    while cur:
        q_div, r_mod = p_divmod(cur, [0, w, 1])
        P.append(r_mod[0] if len(r_mod) > 0 else 0)
        Q.append(r_mod[1] if len(r_mod) > 1 else 0)
        cur = q_div
    return P, Q


def fold_step_poly(F, w):
    """Exact additive fold F_next(Z) = F(Y)*F(Y+w) = P(Z)^2 + w*P(Z)*Q(Z) + Z*Q(Z)^2."""
    P, Q = decompose_quad_basis(F, w)
    # P(Z)^2 in char 2: coeff at 2i is P[i]^2
    n_out = len(F)
    out = [0] * max(n_out, 2 * len(P), 2 * len(Q) + 1)
    for i, c in enumerate(P):
        if c:
            out[2 * i] ^= fmul(c, c)
    for i, c in enumerate(Q):
        if c:
            out[2 * i + 1] ^= fmul(c, c)
    pq = p_mul(P, Q)
    for i, c in enumerate(pq):
        if c:
            out[i] ^= fmul(w, c)
    return p_trim(out)


def exact_max_fiber_bits(r, h):
    """Exact worst-case fiber size max_{F_h} |fold_h^{-1}(F_h)| for monic degree-r polynomials
    with r distinct nonzero roots (all k=r cases), using exact integer combinatorics.
    A coset of V_h has size 2^h (except the 0-coset has 2^h - 1 nonzero elements).
    Maximum fiber places r roots as evenly as possible among the M-1 nonzero cosets (size 2^h each)
    plus the 0-coset (size 2^h - 1) if needed.
    """
    M = 1 << (12 - h)
    N = 1 << h
    # Nonzero cosets: M - 1 of size N; zero coset: 1 of size N - 1 (or N if 0 allowed as padding).
    # Allowing padding zeros gives at most size N per coset; restricting strictly to k=r nonzero
    # roots gives M-1 cosets of size N and 1 coset of size N-1. We compute the strict k=r nonzero
    # lower bound (strictly smaller or equal, hence conservative for impossibility!).
    # Wait: maximize prod_{c=0}^{M-1} comb(cap_c, n_c) subject to sum n_c = r.
    caps = [N] * (M - 1) + [N - 1]
    if M - 1 >= r:
        # Put 1 root in each of r distinct nonzero cosets -> exact N^r = 2^{r*h}
        fiber = N ** r
    else:
        # Greedy marginal maximization of comb(cap, n+1)/comb(cap, n) = (cap - n)/(n + 1)
        counts = [0] * M
        for _ in range(r):
            best = max(range(M), key=lambda i: (caps[i] - counts[i]) / (counts[i] + 1))
            counts[best] += 1
        fiber = 1
        for i in range(M):
            fiber *= comb(caps[i], counts[i])
    return fiber, log2(fiber), (fiber - 1).bit_length()


# ---------------------------------------------------------------------------
# SUITE 1: Subspace folding taxonomy, Kneser ranks, space bounds
# ---------------------------------------------------------------------------
def run_suite1():
    t0 = time.monotonic()
    # 1. Numeric chain: basis = [1, 2, 4, ..., 2048]
    num_basis = [1 << i for i in range(12)]
    num_chain = build_subspace_chain(num_basis)

    # 2. Subfield GF(64) = {x : x^64 == x} and GF(16) = {x : x^16 == x}, GF(8) = {x : x^8 == x}
    gf64 = sorted(x for x in range(Q_FIELD) if frob(x, 6) == x)
    gf16 = sorted(x for x in range(Q_FIELD) if frob(x, 4) == x)
    gf8 = sorted(x for x in range(Q_FIELD) if frob(x, 3) == x)
    gf4 = sorted(x for x in range(Q_FIELD) if frob(x, 2) == x)
    assert (len(gf64), len(gf16), len(gf8), len(gf4)) == (64, 16, 8, 4)

    # Find theta with theta^64 = theta + 1 (so Tr_{12/6}(theta) = 1)
    theta = next(x for x in range(Q_FIELD) if (frob(x, 6) ^ x) == 1)
    assert fmul(theta, theta) ^ theta in gf64
    # Basis of GF(64) over F2 (starting with GF(4) inside GF(64))
    b6 = f2_subspace_span(gf4)[::-1]  # dim 2
    for x in gf64:
        if f2_rank_ints(b6 + [x]) > len(b6):
            b6.append(x)
        if len(b6) == 6:
            break
    assert len(b6) == 6 and len(set(gf64)) == 64
    # Subfield-aligned basis: low 6 bits span GF(64), high 6 bits are theta * b6
    sf64_basis = b6 + [fmul(theta, v) for v in b6]
    assert f2_rank_ints(sf64_basis) == 12
    sf64_chain = build_subspace_chain(sf64_basis)
    # Verify Im(s_6) for sf64_chain is a scalar multiple of GF(64) (in fact exact GF(64) since s_6(x)=x^64+x!)
    assert sf64_chain["lin_coeffs"][6] == [1, 0, 0, 0, 0, 0, 1]
    assert sf64_chain["images"][6] == gf64

    # Check exact F2-ranks of W_{12-h}, W*W, and e_1..e_35 on Im(s_h) for both chains
    rng = random.Random(20261227)

    def analyze_chain(chain, label):
        rows = []
        for h in range(1, 12):
            W = chain["images"][h]
            dim_W = f2_rank_ints(W)
            assert dim_W == 12 - h
            # Compute W*W exactly (or via basis products)
            wb = f2_subspace_span(W)
            ww_gens = [fmul(a, b) for a in wb for b in wb]
            dim_WW = f2_rank_ints(ww_gens)
            # Sample elementary symmetric polynomials e_1..e_35 from multisets in W
            # Exact F2-rank of e_j(W^35) is bounded above by dim(W^j) = span of j-fold products
            # and verified by sampling + exact basis products for j=1,2,3.
            # Actually compute exact span of W^j for j=1..35 iteratively!
            cur_basis = list(wb)
            coeff_dims = [len(cur_basis)]  # j = 1
            for j in range(2, 36):
                if len(cur_basis) == 12:
                    coeff_dims.append(12)
                else:
                    nxt = f2_subspace_span([fmul(a, b) for a in cur_basis for b in wb])
                    cur_basis = nxt
                    coeff_dims.append(len(cur_basis))
            # Note: for e_j of r=35 roots in W, e_j takes values in span(W^j).
            # Check that sampled actual e_j(x_1..x_35) from 60 random valid supports hits this exact rank!
            sample_cols = [[] for _ in range(35)]
            for _ in range(80):
                roots = [chain["s_vals"][h][x] for x in rng.sample(range(1, Q_FIELD), 35)]
                poly = p_from_roots(roots)
                for j in range(1, 36):
                    sample_cols[j - 1].append(poly[35 - j])
            sampled_dims = [f2_rank_ints(c) for c in sample_cols]
            # For h<=8, sampled_dims should equal coeff_dims (for h>=9, W has <=8 elements so multiset restrictions may lower rank slightly; we record both!).
            monomial_bits_upper = sum(coeff_dims)
            monomial_bits_sampled = sum(sampled_dims)
            fiber_int, fiber_log2, fiber_ceil = exact_max_fiber_bits(35, h)
            rows.append(
                dict(
                    h=h,
                    dim_W=dim_W,
                    dim_WW=dim_WW,
                    e1_dim=coeff_dims[0],
                    e2_dim=coeff_dims[1],
                    e3_dim=coeff_dims[2],
                    monomial_bits_span=monomial_bits_upper,
                    monomial_bits_sampled=monomial_bits_sampled,
                    fiber_log2=round(fiber_log2, 4),
                    fiber_bits_ceil=fiber_ceil,
                    sum_bits_sampled=monomial_bits_sampled + fiber_ceil,
                    fits_Q876=(monomial_bits_sampled + fiber_ceil) <= 456,
                    fits_Q889=(monomial_bits_sampled + fiber_ceil) <= 469,
                )
            )
        return dict(label=label, levels=rows)

    num_tax = analyze_chain(num_chain, "numeric_0x1053")
    sf64_tax = analyze_chain(sf64_chain, "subfield_GF64_aligned")

    # Verify Linear Kneser Theorem on 200 random subspaces of dims 7..11 (always dim(W*W)=12)
    # and on 200 random 6D subspaces (dim(W*W) >= 8 unless scalar multiple of GF(64))
    kneser_checks = {}
    for d in (7, 8, 9, 10, 11):
        min_ww = 12
        for _ in range(40):
            gens = []
            while len(gens) < d:
                x = rng.randrange(1, Q_FIELD)
                if f2_rank_ints(gens + [x]) > len(gens):
                    gens.append(x)
            ww = f2_rank_ints([fmul(a, b) for a in gens for b in gens])
            min_ww = min(min_ww, ww)
        assert min_ww == 12
        kneser_checks[f"dim_{d}_min_WW_over_40_random"] = min_ww

    # Random 6D non-subfield subspaces vs all 65 cosets c*GF(64)
    min_ww_6_non_sf = 12
    for _ in range(100):
        gens = []
        while len(gens) < 6:
            x = rng.randrange(1, Q_FIELD)
            if f2_rank_ints(gens + [x]) > len(gens):
                gens.append(x)
        # Check if c*GF(64): iff g1/g0 in GF(64) for all g1 in gens
        g0_inv = finv(gens[0])
        is_sf_coset = all(frob(fmul(g, g0_inv), 6) == fmul(g, g0_inv) for g in gens[1:])
        ww = f2_rank_ints([fmul(a, b) for a in gens for b in gens])
        if not is_sf_coset:
            assert ww >= 8, (ww, gens)
            min_ww_6_non_sf = min(min_ww_6_non_sf, ww)
    kneser_checks["dim_6_non_subfield_min_WW_over_100_random"] = min_ww_6_non_sf
    # Verify ALL 65 1D GF(64)-subspaces c*GF(64) (there are (4095/63)=65 of them!) achieve dim(W*W)=6
    sf64_coset_count = 0
    seen_cosets = set()
    for c in range(1, Q_FIELD):
        coset = tuple(sorted(fmul(c, u) for u in gf64))
        if coset not in seen_cosets:
            seen_cosets.add(coset)
            sf64_coset_count += 1
            cb = f2_subspace_span(coset)
            assert f2_rank_ints([fmul(a, b) for a in cb for b in cb]) == 6
    assert sf64_coset_count == 65
    kneser_checks["all_65_GF64_1D_subspaces_dim_WW_eq_6"] = True

    # Global width ceiling Q_max given 200,774 T already verified
    q_max_float = (290e9 / (R0 * PRIOR_VERIFIED_T)) ** 0.5
    q_max_int = int(q_max_float)
    assert q_max_int == 1101
    budget_at_1260 = 290e9 / (R0 * 1260 * 1260)
    deficit_at_1260 = budget_at_1260 - PRIOR_VERIFIED_T
    assert deficit_at_1260 < -47000

    # Clean-ancilla growth across all 17 odd degrees r = 35, 33, ..., 3 at Q=876 and Q=889
    degree_space = []
    for r in range(35, 1, -2):
        i = 35 - r
        live = 840 if i < 6 else 855 - 3 * i
        c876 = 876 - live
        c889 = 889 - live
        poly_bits = 12 * r
        degree_space.append(
            dict(
                r=r,
                i=i,
                live_Q=live,
                poly_bits=poly_bits,
                clean_Q876=c876,
                clean_Q889=c889,
                dense_pebbles_Q876=c876 // poly_bits,
                dense_pebbles_Q889=c889 // poly_bits,
            )
        )
    assert all(row["dense_pebbles_Q876"] == 0 for row in degree_space if row["r"] >= 9)
    assert all(row["dense_pebbles_Q876"] < 4 for row in degree_space)  # Never reaches 4 pebbles!

    return dict(
        numeric_chain=num_chain,
        sf64_chain=sf64_chain,
        gf64=gf64,
        gf4=gf4,
        theta=theta,
        sf64_basis=sf64_basis,
        receipt=dict(
            numeric_taxonomy=num_tax,
            sf64_taxonomy=sf64_tax,
            kneser_checks=kneser_checks,
            global_width_ceiling=dict(
                prior_verified_T=PRIOR_VERIFIED_T,
                Q_max_for_290B_with_zero_missing_T=q_max_int,
                max_extra_qubits_at_F35=q_max_int - 840,
                budget_T_at_Q1260=round(budget_at_1260, 2),
                deficit_T_at_Q1260_before_H_and_F=round(deficit_at_1260, 2),
            ),
            degree_clean_space=degree_space,
            time_s=round(time.monotonic() - t0, 3),
        ),
    )


# ---------------------------------------------------------------------------
# SUITE 2: Reversible pebbling DP, dirty-bank obstruction, anti-amortization
# ---------------------------------------------------------------------------
def reversible_pebble_min_ops(L, p):
    """Exact minimum number of fold evaluations (compute + uncompute) in Bennett's reversible
    pebble game on line 0 -> 1 -> ... -> L with p movable pebbles (node 0 is fixed input D_r),
    to visit L, L-1, ..., 1 in reverse order (or just compute & uncompute node L).
    Here we compute BOTH:
      (a) min_reach_and_clean(L, p): place pebble on L starting from empty, then return to empty.
          Note: every such optimal schedule visits L while L is pebbled; to ALSO visit L-1, ..., 1
          in strictly decreasing order (required for top-down bit extraction b_L -> b_{L-1} -> ... -> b_1!),
          we solve the exact DP with state = (pebble_bitmask over 1..L, next_target in L..0)!
    """
    if p <= 0:
        return None
    if L > (1 << p) - 1:
        return None  # Proven impossible by Bennett/Knill/Chan (max length = 2^p - 1)
    # BFS over exact state space (mask of pebbled nodes in 1..L, next_to_extract in L..0)
    # Note: for L <= 11, sum_{k=0}^p comb(L, k) <= 2048, times 12 targets <= 24,576 states!
    from collections import deque

    # Part A: Just reach node L and clean up (lower bound even if top-down ordering weren't needed)
    def bfs(require_topdown):
        if require_topdown:
            start = (0, L)
            goal = (0, 0)
        else:
            start = (0, 0)  # flag 0 = not yet hit L, 1 = hit L
            goal = (0, 1)
        dist = {start: 0}
        dq = deque([start])
        while dq:
            mask, stage = dq.popleft()
            d = dist[(mask, stage)]
            if (mask, stage) == goal:
                return d
            cnt = mask.bit_count()
            # Try toggling node k in 1..L (valid iff k==1 or bit k-1 is set)
            for k in range(1, L + 1):
                if k > 1 and not ((mask >> (k - 2)) & 1):
                    continue
                bit = 1 << (k - 1)
                if mask & bit:
                    nmask = mask ^ bit
                else:
                    if cnt >= p:
                        continue
                    nmask = mask | bit
                nstage = stage
                if require_topdown:
                    # Advance stage as long as node nstage is currently pebbled!
                    while nstage > 0 and ((nmask >> (nstage - 1)) & 1):
                        nstage -= 1
                else:
                    if (nmask >> (L - 1)) & 1:
                        nstage = 1
                st = (nmask, nstage)
                if st not in dist:
                    dist[st] = d + 1
                    dq.append(st)
        return None

    return dict(
        L=L,
        p=p,
        min_folds_reach_L_and_clean=bfs(False),
        min_folds_topdown_extract_and_clean=bfs(True),
    )


def run_suite2(s1):
    t0 = time.monotonic()
    num_chain = s1["numeric_chain"]
    pebble_table_L11 = []
    pebble_table_L8 = []
    for p in range(1, 12):
        r11 = reversible_pebble_min_ops(11, p)
        if r11 is None:
            pebble_table_L11.append(dict(p=p, reachable=False, max_L=(1 << p) - 1, peak_Q=840 + 420 * p))
        else:
            q_peak = 840 + 420 * p
            ops = r11["min_folds_topdown_extract_and_clean"]
            t_one_way = ops * 34 * 42
            budget_290 = 290e9 / (R0 * q_peak * q_peak)
            pebble_table_L11.append(
                dict(
                    p=p,
                    reachable=True,
                    peak_Q=q_peak,
                    min_folds_reach_clean=r11["min_folds_reach_L_and_clean"],
                    min_folds_topdown_clean=ops,
                    T_one_way_F35_only=t_one_way,
                    T_both_ways_F35_only=2 * t_one_way,
                    global_budget_290B_at_peak_Q=round(budget_290, 2),
                )
            )
        if p <= 8:
            r8 = reversible_pebble_min_ops(8, p)
            if r8 is None:
                pebble_table_L8.append(dict(p=p, reachable=False, max_L=(1 << p) - 1, peak_Q=840 + 420 * p))
            else:
                q_peak = 840 + 420 * p
                ops = r8["min_folds_topdown_extract_and_clean"]
                pebble_table_L8.append(
                    dict(
                        p=p,
                        reachable=True,
                        peak_Q=q_peak,
                        min_folds_reach_clean=r8["min_folds_reach_L_and_clean"],
                        min_folds_topdown_clean=ops,
                        T_one_way_dense_part_F35=ops * 34 * 42,
                    )
                )

    # Verify Dirty-Bank Bilinear Cross-Term on concrete S_0..S_34 and D_35
    rng = random.Random(42)
    roots = sorted(rng.sample(range(1, Q_FIELD), 35))
    D = p_from_roots(roots)
    S_dirty = [rng.randrange(Q_FIELD) for _ in range(35)] + [0]  # 35 words dirty bank
    w0, w1 = num_chain["w"][0], num_chain["w"][1]
    F1 = fold_step_poly(D, w0)
    F2_true = fold_step_poly(F1, w1)
    Y_dirty = p_add(F1, S_dirty)  # S ^ F1
    F2_on_dirty = fold_step_poly(Y_dirty, w1)
    F2_on_S = fold_step_poly(S_dirty, w1)
    cross_term = p_add(p_add(F2_on_dirty, F2_true), F2_on_S)
    assert len(cross_term) > 0, "cross term must be nonzero!"
    # Verify exact algebraic identity of cross term: w1*(P_S Q_F1 + P_F1 Q_S)
    P_S, Q_S = decompose_quad_basis(S_dirty, w1)
    P_F, Q_F = decompose_quad_basis(F1, w1)
    expected_cross = [fmul(w1, c) for c in p_add(p_mul(P_S, Q_F), p_mul(P_F, Q_S))]
    assert p_trim(expected_cross) == cross_term

    # Verify Homomorphic Deflation Identity & Anti-Amortization counts across all 17 stages
    a, b = roots[0], roots[1]
    C = p_from_roots(roots[2:])
    assert p_mul(C, [fmul(a, b), a ^ b, 1]) == D
    for h in range(1, 12):
        Fh_D = p_from_roots([num_chain["s_vals"][h][x] for x in roots])
        Fh_C = p_from_roots([num_chain["s_vals"][h][x] for x in roots[2:]])
        sa, sb = num_chain["s_vals"][h][a], num_chain["s_vals"][h][b]
        assert p_mul(Fh_C, [fmul(sa, sb), sa ^ sb, 1]) == Fh_D

    # Exact 17-stage mul12 comparison: refolding vs deflating carried F_1..F_11
    refold_11_muls = sum(11 * (r - 1) for r in range(35, 1, -2))
    # Deflating 11 carried polynomials F_1..F_11 (or F_1..F_10) at stages r=35..5 (16 deflations):
    # Even at Winograd's lower bound (r-1 muls per poly) or in-place Karatsuba (3*(r-3)//2 + 2):
    deflate_11_winograd = 11 * 34 + sum(11 * (r - 1) for r in range(35, 3, -2))
    deflate_11_karatsuba = 11 * 34 + sum(11 * (3 * ((r - 3) // 2) + 2) for r in range(35, 3, -2))
    deflate_11_ruffini = 11 * 34 + sum(11 * 2 * (r - 2) for r in range(35, 3, -2))
    assert deflate_11_winograd > refold_11_muls
    assert deflate_11_karatsuba > refold_11_muls

    # Explicit 0/0 jet deflation witness: two roots in same V_8 coset (mult >= 2)
    y_col = num_chain["s_vals"][8][1]
    assert num_chain["s_vals"][8][2] == y_col == 0
    F8_col = p_from_roots([num_chain["s_vals"][8][x] for x in range(1, 36)])
    assert p_eval(F8_col, 0) == 0 and p_eval(p_deriv(F8_col), 0) == 0
    # After dividing by Y^2, (F8/Y^2)(0) = F8^{(2)}(0) != F8(0)/0 (0/0 indeterminate!)
    # Even at multiplicity 3 (all 35 in V_8), jet (F8(0), F8'(0)) = (0, 0) cannot distinguish mult 2 from 35!
    F8_mult2 = p_from_roots([0, 0] + [num_chain["s_vals"][8][256 + i] for i in range(33)])
    assert (p_eval(F8_col, 0), p_eval(p_deriv(F8_col), 0)) == (0, 0)
    assert (p_eval(F8_mult2, 0), p_eval(p_deriv(F8_mult2), 0)) == (0, 0)

    return dict(
        pebble_L11=pebble_table_L11,
        pebble_L8=pebble_table_L8,
        dirty_bank=dict(
            cross_term_degree=len(cross_term) - 1,
            cross_term_verified_exact=True,
            clean_window_words_Q876=3,
            clean_window_words_Q889=4,
            roundtrip_multiplier_Q876=2 * ((34 + 2) // 3),
            roundtrip_multiplier_Q889=2 * ((34 + 3) // 4),
            T_just_reading_F1_for_F2_Q876=2 * ((34 + 2) // 3) * 34 * 42,
        ),
        anti_amortization=dict(
            refold_11_all_17_stages_mul12=refold_11_muls,
            refold_11_all_17_stages_T_one_way=refold_11_muls * 42,
            carry_and_deflate_winograd_lb_mul12=deflate_11_winograd,
            carry_and_deflate_karatsuba_mul12=deflate_11_karatsuba,
            carry_and_deflate_ruffini_mul12=deflate_11_ruffini,
            jet_zero_over_zero_witness_verified=True,
        ),
        time_s=round(time.monotonic() - t0, 3),
    )


# ---------------------------------------------------------------------------
# SUITE 3: Constructive refinements (Hermite-jet, GF(64) 15-T mul6, Tangent Graeffe)
# ---------------------------------------------------------------------------
def build_gf64_mul15(gf64, gf4):
    """Build and exhaustively verify an explicit 15-product F2-bilinear formula for GF(64)
    as cubic extension of GF(4): 5 evaluation points {0, 1, w, w^2, inf} x 3 Karatsuba = 15 T.
    """
    a2 = next(x for x in gf4 if x not in (0, 1))
    assert fmul(a2, a2) ^ a2 == 1
    # Find element a6 in GF(64)\GF(4) (cubic over GF(4))
    a6 = next(x for x in gf64 if x not in gf4)
    # Basis of GF(64) over F2: [1, a2, a6, a2*a6, a6^2, a2*a6^2]
    b2 = [1, a2]
    b6 = [fmul(u, fpow(a6, j)) for j in range(3) for u in b2]
    assert f2_rank_ints(b6) == 6
    # Map GF(64) element -> 6-bit coordinate vector in b6
    to_coord = {}
    from_coord = [0] * 64
    for m in range(64):
        val = 0
        for i in range(6):
            if (m >> i) & 1:
                val ^= b6[i]
        to_coord[val] = m
        from_coord[m] = val
    assert len(to_coord) == 64 and set(to_coord.keys()) == set(gf64)
    to_c2 = {0: 0, 1: 1, a2: 2, 1 ^ a2: 3}

    # Build 15 symmetric bilinear terms (form6, out_gf64):
    # For u = u0 + u1*Z + u2*Z^2 and v = v0 + v1*Z + v2*Z^2 (u_i, v_i in GF(4), Z = a6),
    # Lagrange interpolation over {0, 1, a2, 1^a2, inf} expresses u(Z)*v(Z) mod minpoly(a6)
    # as sum_{z in GF(4) U {inf}} wt_z * u(z)*v(z), and each GF(4) product uses 3 symmetric F2 terms!
    terms15 = []
    pts = [0, 1, a2, 1 ^ a2, None]

    def eval_gf4_coord(coord6, z):
        c0 = (coord6 & 1) ^ (a2 if (coord6 & 2) else 0)
        c1 = ((coord6 >> 2) & 1) ^ (a2 if (coord6 & 8) else 0)
        c2 = ((coord6 >> 4) & 1) ^ (a2 if (coord6 & 32) else 0)
        if z is None:
            return c2
        return c0 ^ fmul(z, c1 ^ fmul(z, c2))

    # Minimal polynomial of a6 over GF(4): find (Z^4 + Z) or direct interpolation weights
    # Actually: P(Z) = u(Z)*v(Z) has degree <= 4, so
    # P(a6) = P_inf * prod_{y in GF(4)}(a6 + y) + sum_{z in GF(4)} P(z) * prod_{y != z}((a6+y)/(z+y))!
    gf4_pts = [0, 1, a2, 1 ^ a2]
    for z in pts:
        wt = 1
        for y in gf4_pts:
            if z == y:
                continue
            wt = fmul(wt, a6 ^ y)
            if z is not None:
                wt = fmul(wt, finv(z ^ y))
        # Linear map from 6-bit coord to 2-bit GF(4) value eval_gf4_coord(coord, z):
        f0 = sum((1 << i) for i in range(6) if to_c2[eval_gf4_coord(1 << i, z)] & 1)
        f1 = sum((1 << i) for i in range(6) if (to_c2[eval_gf4_coord(1 << i, z)] >> 1) & 1)
        # In GF(4) with basis {1, a2}, a2^2 = a2 + 1:
        # (x0 + x1*a2)(y0 + y1*a2) = x0*y0*(1) + x1*y1*(a2+1) + (x0*y1+x1*y0)*a2
        # = x0*y0*(1+a2) + x1*y1*(1) + (x0+x1)*(y0+y1)*a2!
        terms15.append((f0, fmul(wt, 1 ^ a2)))
        terms15.append((f1, wt))
        terms15.append((f0 ^ f1, fmul(wt, a2)))
    assert len(terms15) == 15

    # Exhaustive verification on ALL 64 x 64 = 4,096 pairs in GF(64)!
    for x in gf64:
        cx = to_coord[x]
        for y in gf64:
            cy = to_coord[y]
            acc = 0
            for f, m in terms15:
                if ((cx & f).bit_count() & 1) and ((cy & f).bit_count() & 1):
                    acc ^= m
            assert acc == fmul(x, y)
    return dict(basis6=b6, terms15=terms15, pairs_verified=4096)


def hermite_jet_extract_two_smallest(D, chain, r, cutoff_h=8):
    """Exact Hermite-jet truncated folding for monic degree-r polynomial D:
    - Dense folds h = 0 .. cutoff_h-1 (using P*Q_tilde: r-1 muls each)
    - At h = cutoff_h: evaluate Hermite jets (F_h(y), F'_h(y)) on Im(s_h) (0 T linear!)
    - For h = cutoff_h .. 10: compute pruned dual-number jet tree (3 muls per needed parent node!)
    - Top-down bit extraction h = 11 .. 0 for both smallest roots a, b simultaneously.
    Returns (a, b, dense_muls, jet_muls).
    """
    F_list = [list(D)]
    dense_muls = 0
    for h in range(cutoff_h):
        F_list.append(fold_step_poly(F_list[-1], chain["w"][h]))
        dense_muls += r - 1

    # Build pruned jet nodes needed at each level h = cutoff_h .. 11
    # At level 11 we only ever query the single node y=0!
    # At level h (cutoff_h <= h <= 10), top-down queries only ever evaluate at left children
    # s_h(p) where bit h of p is 0; PLUS any right sibling s_h(p) + w_h needed to form a parent at h+1!
    needed = {11: {0}}
    for h in range(10, cutoff_h - 1, -1):
        # All prefix left-children at level h: s_h(sum_{j>h} b_j v_j)
        # Note: if h == 11, only 0; for h <= 10, left children have bit h == 0.
        left_queries = set()
        for bits_hi in range(1 << (11 - h)):
            p_val = 0
            for j in range(11 - h):
                if (bits_hi >> j) & 1:
                    p_val ^= chain["basis"][h + 1 + j]
            left_queries.add(chain["s_vals"][h][p_val])
        # Also need both preimages of every node in needed[h+1]
        preimages = set()
        wh = chain["w"][h]
        for y in chain["images"][h]:
            z = fmul(y, y) ^ fmul(wh, y)
            if z in needed[h + 1]:
                preimages.add(y)
        needed[h] = left_queries | preimages

    # Evaluate jets at level cutoff_h (linear = 0 T!)
    F_cut = F_list[cutoff_h]
    F_cut_d = p_deriv(F_cut)
    jets = {cutoff_h: {y: (p_eval(F_cut, y), p_eval(F_cut_d, y)) for y in needed[cutoff_h]}}
    jet_muls = 0
    for h in range(cutoff_h, 11):
        wh = chain["w"][h]
        inv_wh = finv(wh)
        nxt = {}
        # Group preimages by z = y^2 + wh*y
        by_z = {}
        for y in needed[h]:
            z = fmul(y, y) ^ fmul(wh, y)
            if z in needed[h + 1]:
                by_z.setdefault(z, []).append(y)
        for z, ys in by_z.items():
            assert len(ys) == 2 and (ys[0] ^ ys[1]) == wh
            f0, d0 = jets[h][ys[0]]
            f1, d1 = jets[h][ys[1]]
            fz = fmul(f0, f1)
            dz = fmul(inv_wh, fmul(f0, d1) ^ fmul(d0, f1))
            nxt[z] = (fz, dz)
            jet_muls += 3
        jets[h + 1] = nxt

    # Top-down extraction h = 11 .. 0 (returns index coordinates in basis_vecs)
    def query(h, prefix_vec):
        y = chain["s_vals"][h][prefix_vec]
        if h >= cutoff_h:
            return jets[h][y]
        return p_eval(F_list[h], y), p_eval(p_deriv(F_list[h]), y)

    pa = 0
    pb = 0
    idx_a = 0
    idx_b = 0
    for h in range(11, -1, -1):
        fa, da = query(h, pa)
        # First root goes left iff left half nonempty (fa == 0)
        bit_a = 0 if fa == 0 else 1
        if pa == pb:
            # Second root goes left iff left half has >= 2 roots (fa == 0 and da == 0)
            bit_b = 0 if (fa == 0 and da == 0) else 1
        else:
            fb, _ = query(h, pb)
            bit_b = 0 if fb == 0 else 1
        if bit_a:
            pa ^= chain["basis"][h]
            idx_a |= 1 << h
        if bit_b:
            pb ^= chain["basis"][h]
            idx_b |= 1 << h
    return pa, pb, idx_a, idx_b, dense_muls, jet_muls, {h: len(needed[h]) for h in range(cutoff_h, 12)}


def run_suite3(s1):
    t0 = time.monotonic()
    num_chain = s1["numeric_chain"]
    sf64_chain = s1["sf64_chain"]
    gf64 = s1["gf64"]
    gf4 = s1["gf4"]

    # (3A) Verify M_h(Y) == M_{h+1}(Y^2 + w_h Y) identically for h = 8, 9, 10 (and 7)
    # Check by evaluating on all 4096 field points (deg M_7 = 64 < 4096 -> exact polynomial identity!)
    for h in (7, 8, 9, 10):
        wh = num_chain["w"][h]
        Mh = p_from_roots(num_chain["images"][h])
        Mh_sq = p_mul(Mh, Mh)
        Mnext = p_from_roots(num_chain["images"][h + 1])
        Mnext_sq = p_mul(Mnext, Mnext)
        for x in range(0, Q_FIELD, 17):  # 241 > deg(M_7^2)=64 points
            z = fmul(x, x) ^ fmul(wh, x)
            assert p_eval(Mh_sq, x) == p_eval(Mnext_sq, z)

    # Test Hermite-jet extraction on 200 diverse cases for numeric chain (cutoff_h=8 at r=35)
    rng = random.Random(314159)
    cases = [
        [],  # k=0 -> D = X^35
        [1],  # k=1
        [4095],  # k=1 high address
        list(range(1, 36)),  # clustered low
        list(range(4061, 4096)),  # clustered high
        list(range(1, 35)),  # k=34 single padding zero
        list(range(4062, 4096)),  # k=34 high address + 1 padding zero
        [2048 + i for i in range(35)],  # all in right half H_1
        [2047] + [2048 + i for i in range(34)],  # exactly 1 in V_11, 34 in H_1
        [2046, 2047] + [2048 + i for i in range(33)],  # exactly 2 in V_11
    ]
    for _ in range(190):
        k = rng.choice([0, 1, 2, 17, 33, 34, 35, 35, 35])
        cases.append(sorted(rng.sample(range(1, Q_FIELD), k)))

    jet_counts_r35 = None
    for U in cases:
        roots = [0] * (35 - len(U)) + U
        D = p_from_roots(roots)
        a, b, ia, ib, dm, jm, n_nodes = hermite_jet_extract_two_smallest(D, num_chain, 35, cutoff_h=8)
        assert (a, b) == (roots[0], roots[1]) and (ia, ib) == (roots[0], roots[1])
        jet_counts_r35 = (dm, jm, n_nodes)
    assert jet_counts_r35[0] == 8 * 34 == 272 and jet_counts_r35[1] == 33
    # Optimal Hermite-jet cutoff across all 17 odd degrees r=35..3
    hj_17_total = 0
    hj_by_r = []
    for r in range(35, 1, -2):
        best_m = 11 * (r - 1)
        best_c = 11
        for cut in range(5, 12):
            # Count dense + jet muls analytically (verified against cutoff_h=8 at r=35)
            # Pruned tree nodes at h=cut+1..11: |needed[h]| = min(2^{12-h}, 2^{11-h} + ...)
            # Exact count via direct computation:
            needed = {11: {0}}
            for h in range(10, cut - 1, -1):
                lq = {num_chain["s_vals"][h][bits_hi << (h + 1)] for bits_hi in range(1 << (11 - h))}
                wh = num_chain["w"][h]
                pre = {y for y in num_chain["images"][h] if (fmul(y, y) ^ fmul(wh, y)) in needed[h + 1]}
                needed[h] = lq | pre
            jm = sum(3 * len(needed[h]) for h in range(cut + 1, 12))
            tot = cut * (r - 1) + jm
            if tot < best_m:
                best_m = tot
                best_c = cut
        hj_17_total += best_m
        hj_by_r.append(dict(r=r, naive_11_muls=11 * (r - 1), best_cutoff=best_c, best_muls=best_m))

    # (3B) Explicit 15-T mul6 in GF(64) and subfield-aligned folding
    mul6_info = build_gf64_mul15(gf64, gf4)
    # Build inverse of sf64_basis so we can check lexicographic order in sf64 coordinates
    inv_sf64 = f2_invert_12x12(sf64_chain["basis"])
    for U in cases[:60]:
        roots = [0] * (35 - len(U)) + U
        D = p_from_roots(roots)
        a, b, ia, ib, dm, jm, _ = hermite_jet_extract_two_smallest(D, sf64_chain, 35, cutoff_h=8)
        # Expected: two smallest roots sorted by their 12-bit coordinate in sf64_basis!
        exp_sorted = sorted(roots, key=lambda x: apply_f2_mat(inv_sf64, x))
        assert (a, b) == (exp_sorted[0], exp_sorted[1])
        # Also verify F_6(V) coefficients all lie in GF(64)
        F6 = p_from_roots([sf64_chain["s_vals"][6][x] for x in roots])
        assert all(c in gf64 for c in F6)

    # Exact T cost of subfield-aligned folding at r=35:
    # h=0..5: 6 folds x 34 mul12 (42 T) = 8,568 T
    # h=6..7: 2 folds x 34 mul6 (15 T) = 1,020 T
    # h=8..10: 33 mul6 (15 T) = 495 T
    sf64_T_r35_one_way = 6 * 34 * 42 + 2 * 34 * 15 + 33 * 15
    assert sf64_T_r35_one_way == 10083
    # Sum across all 17 stages for subfield-aligned + Hermite-jet:
    sf64_T_17_one_way = 0
    for row in hj_by_r:
        r = row["r"]
        # Use cut = max(6, best_cutoff) or check cut in 6..11 where h>=6 uses 15 T!
        best_T = 10**9
        for cut in range(6, 12):
            needed = {11: {0}}
            for h in range(10, cut - 1, -1):
                lq = {num_chain["s_vals"][h][bits_hi << (h + 1)] for bits_hi in range(1 << (11 - h))}
                wh = num_chain["w"][h]
                pre = {y for y in num_chain["images"][h] if (fmul(y, y) ^ fmul(wh, y)) in needed[h + 1]}
                needed[h] = lq | pre
            jm = sum(3 * len(needed[h]) for h in range(cut + 1, 12))
            t_val = 6 * (r - 1) * 42 + (cut - 6) * (r - 1) * 15 + jm * 15
            if t_val < best_T:
                best_T = t_val
        sf64_T_17_one_way += best_T

    # (3C) Characteristic-2 Scaling Additive Tangent Graeffe X -> (1+eps)X mod eps^3
    # Verify s_h((1+eps)x) == s_h(x) + c_{h,0}*x*eps + c_{h,1}*x^2*eps^2 mod eps^3
    # for ALL h=1..11 and ALL 4,096 x!
    for h in range(1, 12):
        lc = num_chain["lin_coeffs"][h]
        c0 = lc[0]
        c1 = lc[1]
        assert c0 != 0
        for x in range(Q_FIELD):
            # Compute s_h((1+eps)x) mod eps^3 directly term-by-term from lc[j]*(x*(1+eps))^{2^j}:
            # (1+eps)^1 = 1 + eps; (1+eps)^2 = 1 + eps^2; (1+eps)^{2^j} = 1 mod eps^3 for j>=2!
            t0_v, t1_v, t2_v = 0, 0, 0
            xp = x
            for j, aj in enumerate(lc):
                if aj:
                    term = fmul(aj, xp)
                    t0_v ^= term
                    if j == 0:
                        t1_v ^= term
                    elif j == 1:
                        t2_v ^= term
                xp = fmul(xp, xp)
            assert t0_v == num_chain["s_vals"][h][x]
            assert t1_v == fmul(c0, x)
            assert t2_v == fmul(c1, fmul(x, x))

    # Verify direct 0-unwind root recovery on simple cosets (n_y=1) AND quadratic (s,p) recovery on n_y=2!
    def tangent_fold_mod_eps3(roots, chain, h):
        """Compute F_h^tan(Y) = prod (Y + s_h(x) + c0*x*eps + c1*x^2*eps^2) mod eps^3
        as triple of polynomials (F0, F1, F2)."""
        c0 = chain["c0"][h]
        c1 = chain["c1"][h]
        F0, F1, F2 = [1], [], []
        for x in roots:
            y = chain["s_vals"][h][x]
            a1 = fmul(c0, x)
            a2 = fmul(c1, fmul(x, x))
            # Multiply (F0 + F1*eps + F2*eps^2) by ((Y + y) + a1*eps + a2*eps^2) mod eps^3
            lin = [y, 1]
            n0 = p_mul(F0, lin)
            n1 = p_add(p_mul(F1, lin), [fmul(a1, c) for c in F0])
            n2 = p_add(
                p_add(p_mul(F2, lin), [fmul(a1, c) for c in F1]),
                [fmul(a2, c) for c in F0],
            )
            F0, F1, F2 = n0, n1, n2
        return F0, F1, F2

    tan_simple_ok = 0
    tan_double_ok = 0
    tan_mult3_witness = False
    for U in cases[:50]:
        if len(U) < 35:
            continue
        F0, F1, F2 = tangent_fold_mod_eps3(U, num_chain, 6)
        c0 = num_chain["c0"][6]
        c0_sq = fmul(c0, c0)
        F0_d1 = p_deriv(F0)
        F0_d2 = p_hasse(F0, 2)
        F1_d1 = p_deriv(F1)
        by_y = {}
        for x in U:
            by_y.setdefault(num_chain["s_vals"][6][x], []).append(x)
        for y, xs in by_y.items():
            if len(xs) == 1:
                x_rec = fmul(p_eval(F1, y), finv(fmul(c0, p_eval(F0_d1, y))))
                assert x_rec == xs[0]
                tan_simple_ok += 1
            elif len(xs) == 2:
                q_val = p_eval(F0_d2, y)
                assert q_val != 0
                s_rec = fmul(p_eval(F1_d1, y), finv(fmul(c0, q_val)))
                p_rec = fmul(p_eval(F2, y), finv(fmul(c0_sq, q_val)))
                assert s_rec == (xs[0] ^ xs[1]) and p_rec == fmul(xs[0], xs[1])
                tan_double_ok += 1
            else:
                # On mult >= 3, F0(y)=F0'(y)=F0^(2)(y)=0 and F1(y)=F1'(y)=F2(y)=0!
                assert p_eval(F0_d2, y) == 0 and p_eval(F1_d1, y) == 0 and p_eval(F2, y) == 0
                tan_mult3_witness = True
    assert tan_simple_ok > 100 and tan_double_ok > 10 and tan_mult3_witness

    return dict(
        hermite_jet=dict(
            M_identity_verified_h=[7, 8, 9, 10],
            cases_verified=len(cases),
            errors=0,
            r35_prior_11_folds_mul12=374,
            r35_prior_11_folds_T_one_way=374 * 42,
            r35_hermite_jet_mul12=jet_counts_r35[0] + jet_counts_r35[1],
            r35_hermite_jet_T_one_way=(jet_counts_r35[0] + jet_counts_r35[1]) * 42,
            r35_pruned_nodes=jet_counts_r35[2],
            all_17_stages_prior_mul12=sum(11 * (r - 1) for r in range(35, 1, -2)),
            all_17_stages_hermite_jet_mul12=hj_17_total,
            by_r=hj_by_r,
        ),
        subfield_gf64=dict(
            mul6_T=15,
            mul6_exhaustive_pairs_verified=mul6_info["pairs_verified"],
            cases_verified=60,
            errors=0,
            r35_T_one_way=sf64_T_r35_one_way,
            r35_T_both_ways=2 * sf64_T_r35_one_way,
            r35_savings_vs_prior_both_ways=2 * (374 * 42 - sf64_T_r35_one_way),
            r35_reduction_pct=round(100.0 * (1.0 - sf64_T_r35_one_way / (374 * 42)), 2),
            all_17_stages_T_one_way=sf64_T_17_one_way,
            all_17_stages_T_both_ways=2 * sf64_T_17_one_way,
        ),
        tangent_graeffe_char2=dict(
            congruence_mod_eps3_verified_h_1_to_11_all_4096=True,
            simple_cosets_recovered_exact=tan_simple_ok,
            double_cosets_sp_recovered_exact=tan_double_ok,
            mult_ge_3_collapse_witness_verified=tan_mult3_witness,
        ),
        time_s=round(time.monotonic() - t0, 3),
    )


# ---------------------------------------------------------------------------
# SUITE 4: Finite differences, direct D_35 algebraic/boolean bounds, mult. Graeffe
# ---------------------------------------------------------------------------
def run_suite4(s1):
    t0 = time.monotonic()
    num_chain = s1["numeric_chain"]

    # (4A) Moore power-sum identity & characteristic-2 finite-difference annihilation
    moore_checks = []
    for k in range(1, 7):
        Vk = list(range(1 << k))
        for m in range((1 << k) - 1):
            s = 0
            for v in Vk:
                s ^= fpow(v, m)
            assert s == 0, (k, m, s)
        top_sum = 0
        for v in Vk:
            top_sum ^= fpow(v, (1 << k) - 1)
        assert top_sum == num_chain["c0"][k] and top_sum != 0
        moore_checks.append(dict(k=k, size=1 << k, power_sums_0_to_2k_minus_2_zero=True, top_sum=top_sum))

    # Verify deg(Delta_{V_k} D_35) <= 35 - (2^k - 1) and Delta_{V_6} D_35 == 0
    rng = random.Random(777)
    D_sample = p_from_roots(rng.sample(range(1, Q_FIELD), 35))
    fd_degs = {}
    for k in range(1, 7):
        acc = []
        for v in range(1 << k):
            acc = p_add(acc, p_shift(D_sample, v))
        deg_acc = len(acc) - 1
        expected_max = 35 - ((1 << k) - 1)
        if k == 6:
            assert deg_acc == -1  # identically zero!
        else:
            assert deg_acc <= expected_max
        fd_degs[f"k={k}"] = dict(deg=deg_acc, upper_bound=max(-1, expected_max))

    # Verify LCH novel basis linear invertibility (0 T) on degree <= 35
    # X_n(X) = prod_{i: bit i of n == 1} (s_i(X)/w_i)
    s_polys = [[0, 1]]  # s_0(X) = X
    for h in range(6):
        prev = s_polys[-1]
        wh = num_chain["w"][h]
        sq = [0] * (2 * len(prev) - 1)
        for i, c in enumerate(prev):
            if c:
                sq[2 * i] = fmul(c, c)
        nxt = p_add(sq, [fmul(wh, c) for c in prev])
        s_polys.append(nxt)
    lch_basis = []
    for n in range(36):
        pol = [1]
        for i in range(6):
            if (n >> i) & 1:
                inv_w = finv(num_chain["w"][i])
                pol = p_mul(pol, [fmul(inv_w, c) for c in s_polys[i]])
        assert len(pol) == n + 1 and pol[n] != 0
        lch_basis.append(pol)
    lch_triangular_verified = True

    # (4B) Direct algebraic degree bound over GF(4096) on D_r ALONE via scaled witness t*U
    # Choose U subset H_1 = {2048..4095} of size r such that t*U intersects V_11 for max t != 1.
    H1 = list(range(2048, 4096))
    alg_deg_bounds = []
    for r in (35, 25, 15, 11, 5, 3):
        best_hit = 0
        best_U = None
        for trial in range(40):
            U = sorted(rng.sample(H1, r))
            # Count t in 1..4095 such that exists x in U with t*x < 2048
            # Notice t=1 has NO hit since U subset H1!
            hit = 0
            for t in range(1, Q_FIELD):
                if any(fmul(t, x) < 2048 for x in U):
                    hit += 1
            if hit > best_hit:
                best_hit = hit
                best_U = U
            if best_hit == 4094:
                break
        # Verify t=1 misses V_11
        assert all(x >= 2048 for x in best_U)
        alg_deg_bounds.append(
            dict(
                r=r,
                zeros_Z_in_Fstar=best_hit,
                weighted_deg_lb=best_hit,
                total_deg_and_det_size_lb=(best_hit + r - 1) // r,
                witness_head=best_U[:5],
            )
        )
    assert alg_deg_bounds[0]["zeros_Z_in_Fstar"] == 4094
    assert alg_deg_bounds[0]["total_deg_and_det_size_lb"] == 117

    # (4C) Direct boolean degree & quadratic-rank obstruction on D_35 ALONE:
    # (i) Single-word pencil D_t(X) = X^35 + t for t in H_117 = {x^35 : x in F*}
    # Here d_1 = ... = d_34 = 0 and ONLY d_0 = t varies!
    cosets_117 = {}
    for x in range(1, Q_FIELD):
        t = fpow(x, 35)
        cosets_117.setdefault(t, []).append(x)
    assert len(cosets_117) == 117 and all(len(v) == 35 for v in cosets_117.values())
    t_list = sorted(cosets_117.keys())
    # Build degree <= 2 monomial basis in the 12 bits of t (1 + 12 + 66 = 79 cols)
    deg2_cols = []
    # constant 1
    deg2_cols.append((1 << 117) - 1)
    for i in range(12):
        deg2_cols.append(sum((((t >> i) & 1) << idx) for idx, t in enumerate(t_list)))
    for i in range(12):
        for j in range(i + 1, 12):
            deg2_cols.append(sum(((((t >> i) & (t >> j) & 1)) << idx) for idx, t in enumerate(t_list)))
    rank_deg2_M = f2_rank_ints(deg2_cols)
    assert rank_deg2_M == 67

    # Build the 24 output bit columns of (s(t), p(t)) and 396 output bit columns of C(t)
    sp_cols = [0] * 24
    C_cols = [0] * (33 * 12)
    for idx, t in enumerate(t_list):
        xs = sorted(cosets_117[t])
        a, b = xs[0], xs[1]
        s_val = a ^ b
        p_val = fmul(a, b)
        C_poly = p_from_roots(xs[2:])
        assert len(C_poly) == 34
        for bit in range(12):
            if (s_val >> bit) & 1:
                sp_cols[bit] |= 1 << idx
            if (p_val >> bit) & 1:
                sp_cols[12 + bit] |= 1 << idx
        for w in range(33):
            cw = C_poly[w]
            for bit in range(12):
                if (cw >> bit) & 1:
                    C_cols[12 * w + bit] |= 1 << idx
    rank_sp_mod_deg2 = f2_rank_ints(deg2_cols + sp_cols) - rank_deg2_M
    rank_C_mod_deg2 = f2_rank_ints(deg2_cols + C_cols) - rank_deg2_M
    rank_all_mod_deg2 = f2_rank_ints(deg2_cols + sp_cols + C_cols) - rank_deg2_M

    # (ii) Exact boolean degree of the 1-bit MSB predicate Phi_11(D_35) on an 11-bit affine slice of D_35!
    # Fix T_33 subset H_1 (all 33 roots >= 2048), fix s in V_11\{0} (so s_11=0: the two roots of X^2+sX+p
    # have the SAME MSB!). Let p vary over the 11-bit affine subspace {u^2 + s*u : u in GF(4096)} (2048 values).
    # Exclude the <= 33 values of p where a root of X^2+sX+p collides with T_33 or 0 -> actually we can test
    # exact degree on the 11-bit hypercube of p_u = u^2 + s*u directly, and also check valid-subset degree via
    # Gaussian elimination on monomials of degree <= d over the ~2,014 valid points!
    T33 = list(range(2048, 2048 + 33))
    T33_set = set(T33) | {0}
    s_fix = 1  # s=1 has bit_11 = 0; X^2 + X + p has roots {u, u^1} with SAME bit_11!
    # Wait: if s=1, u and u^1 have the same bit_11; p = u^2 + u has 2048 values (an 11-dim F2-subspace!).
    # Parameterize p by the 11 bits of y in {0..2047} where p = phi(y) is a linear bijection onto Im(u^2+u).
    im_s1 = sorted(set(fmul(u, u) ^ u for u in range(Q_FIELD)))
    assert len(im_s1) == 2048
    # Find 11-bit F2 basis of im_s1
    b11 = f2_subspace_span(im_s1)[::-1]
    assert len(b11) == 11
    # Map each p in im_s1 to its 11-bit coordinate c and its MSB predicate Phi_11(X^2+X+p) = [u < 2048]
    p_to_root = {}
    for u in range(Q_FIELD):
        p_val = fmul(u, u) ^ u
        if p_val not in p_to_root:
            p_to_root[p_val] = u
    # Collect valid points (roots disjoint from T33 U {0})
    valid_pts = []
    full_phi11 = [0] * 2048
    for c in range(2048):
        p_val = 0
        for i in range(11):
            if (c >> i) & 1:
                p_val ^= b11[i]
        u = p_to_root[p_val]
        v = u ^ 1
        phi = 1 if (u < 2048) else 0
        assert (v < 2048) == (u < 2048)
        full_phi11[c] = phi
        if u not in T33_set and v not in T33_set:
            valid_pts.append((c, phi))
    # Exact ANF (Mobius transform) of full_phi11 on the 11-cube (note: on the 11-cube, u -> u^2+u is
    # a linear bijection from V_11 to im_s1! Wait: u -> u^2+u is LINEAR! So Phi_11 is LINEAR in p when s=1?!)
    # CHECK THAT! Let's compute ANF of full_phi11!
    anf_s1 = full_phi11[:]
    for i in range(11):
        step = 1 << i
        for m in range(0, 2048, 2 * step):
            for j in range(step):
                anf_s1[m + j + step] ^= anf_s1[m + j]
    deg_phi11_fixed_s = max((m.bit_count() for m, v in enumerate(anf_s1) if v), default=0)

    # Now fix p = 1 (instead of s=1!) and vary s over ALL valid s in V_11\{0} where Tr(1/s^2)=0!
    # Here D_s(X) = (X^2 + sX + 1)*T33(X) is STRICTLY AFFINE in the 11 bits of s!
    valid_s_pts = []
    for s in range(1, 2048):
        z = finv(fmul(s, s))
        if trace(z) != 0:
            continue
        # Solve y^2 + y = z
        # Since p_to_root solves u^2 + u = z:
        y = p_to_root[z]
        u = fmul(s, y)
        v = u ^ s
        assert (u ^ v) == s and fmul(u, v) == 1
        assert (u < 2048) == (v < 2048)
        if u not in T33_set and v not in T33_set:
            valid_s_pts.append((s, 1 if u < 2048 else 0))
    # Find minimum boolean degree d of Phi_11(s) over valid_s_pts (s in 11 bits!)
    # Use incremental F2 Gaussian elimination basis across d = 0..11.
    from itertools import combinations

    n_vs = len(valid_s_pts)
    phi_vec = sum((phi << idx) for idx, (_, phi) in enumerate(valid_s_pts))
    inc_basis = {}

    def add_to_basis(v):
        while v:
            b = v.bit_length() - 1
            if b in inc_basis:
                v ^= inc_basis[b]
            else:
                inc_basis[b] = v
                return True
        return False

    def in_span(v):
        while v:
            b = v.bit_length() - 1
            if b in inc_basis:
                v ^= inc_basis[b]
            else:
                return False
        return True

    phi11_min_deg_on_s_slice = None
    for d in range(12):
        for comb_bits in combinations(range(11), d):
            mask = sum(1 << b for b in comb_bits)
            col = sum((1 << idx) for idx, (sv, _) in enumerate(valid_s_pts) if (sv & mask) == mask)
            add_to_basis(col)
        if in_span(phi_vec):
            phi11_min_deg_on_s_slice = d
            break

    # (4D) Multiplicative Graeffe audit (4095 = 3^2 * 5 * 7 * 13):
    # Verify d=3 fold (x -> x^3) breaks binary/GROUP16 order and loses 35*log2(3) > 55 bits!
    w3 = next(x for x in s1["gf4"] if x not in (0, 1))
    assert fpow(w3, 3) == 1
    # Check order scrambling on 1..35
    x3_vals = [fpow(x, 3) for x in range(1, 36)]
    min_x3_root = min(range(1, 36), key=lambda x: fpow(x, 3))
    mult_fiber_d3_bits = 35 * log2(3)
    assert mult_fiber_d3_bits > 49

    return dict(
        moore_power_sums=moore_checks,
        finite_diff_degrees_D35=fd_degs,
        lch_basis_0T_invertible_deg35=lch_triangular_verified,
        direct_algebraic_deg_bounds_on_Dr=alg_deg_bounds,
        pencil_X35_plus_t=dict(
            num_classes=117,
            rank_deg2_in_t=rank_deg2_M,
            sp_24bits_rank_mod_deg2=rank_sp_mod_deg2,
            C_396bits_rank_mod_deg2=rank_C_mod_deg2,
            all_420bits_rank_mod_deg2=rank_all_mod_deg2,
        ),
        affine_slice_phi11_on_D35=dict(
            fixed_s1_vary_p_anf_deg=deg_phi11_fixed_s,
            fixed_p1_vary_s_valid_points=n_vs,
            fixed_p1_vary_s_min_boolean_deg=phi11_min_deg_on_s_slice,
        ),
        multiplicative_graeffe_audit=dict(
            group_order_factorization="4095 = 3^2 * 5 * 7 * 13",
            min_x3_on_1_to_35_is_root=min_x3_root,
            preserves_binary_order=(min_x3_root == 1),
            d3_fiber_bits_at_r35=round(mult_fiber_d3_bits, 2),
            d3_monomial_plus_fiber_gt_469=(420 + mult_fiber_d3_bits > 469),
            divides_16_cosets=(4095 % 16 == 0),
        ),
        time_s=round(time.monotonic() - t0, 3),
    )


# ---------------------------------------------------------------------------
# SUITE 5: Gate-level bit-parallel simulator for Asymmetric Karatsuba (B=2) +
#          Toom-3 Fibonacci-HMR (B=3) across ALL 17 stages on 102,400+ cases!
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def const_mul_cols(c):
    return tuple(tuple(bits12(fmul(c, 1 << i))) for i in range(12))


SQ_COLS = tuple(tuple(bits12(fmul(1 << i, 1 << i))) for i in range(12))
ALPHA4 = next(x for x in range(2, Q_FIELD) if (fmul(x, x) ^ x) == 1)
ALPHA4_SQ = ALPHA4 ^ 1
assert fmul(ALPHA4, ALPHA4) == ALPHA4_SQ and fmul(ALPHA4, ALPHA4_SQ) == 1

# Precompute for each of the 42 SHEAR_TERMS: (f_bits, m_bits_by_const)
SHEAR_F_BITS = [tuple(bits12(f)) for f, _ in SHEAR_TERMS]
SHEAR_M = [m for _, m in SHEAR_TERMS]
# Precompute terms affecting each output bit k (for HMR phase repayment)
TERMS_BY_BIT = [[t for t in range(42) if (SHEAR_M[t] >> k) & 1] for k in range(12)]


class DeflateCircuit:
    """Exact bit-parallel quantum gate simulator for the in-place quadratic deflation/re-multiplication
    half of F_r / F_r^{-1}. Executes every CX, CCX, SWAP, HMR, CZ_IF literally over n_lanes inputs.
    Tracks exact live width Q = live_base + allocated_ancillas and checks every HMR sign bit.
    """

    def __init__(self, r, live_base_q, planes_D, plane_s, plane_p, n_lanes, max_clean_q):
        assert len(planes_D) == r
        self.r = r
        self.m = r - 2
        self.n = n_lanes
        self.live_base = live_base_q
        self.num_local_q = 12 * r + max_clean_q
        # Wire layout:
        #   0 .. 12*r - 1 : the r words of D_r (W[0] .. W[r-1])
        #   12*r .. 12*r + 23 : clean ancillas holding (s, p) (24 qubits)
        #   12*r + 24 .. 12*r + max_clean_q - 1 : extra clean ancillas (e.g. tmp = 12 qubits)
        self.v = [int(b) for w in planes_D for b in w] + [int(b) for b in plane_s] + [int(b) for b in plane_p]
        self.v.extend([0] * (max_clean_q - 24))
        self.W = [list(range(12 * i, 12 * (i + 1))) for i in range(r)]
        self.s_w = list(range(12 * r, 12 * r + 12))
        self.p_w = list(range(12 * r + 12, 12 * r + 24))
        self.free = list(reversed(range(12 * r + 24, 12 * r + max_clean_q)))
        self.spare = set(self.free)
        # Active clean qubits: s and p are allocated (24 qubits)
        self.active_clean = 24
        self.peak_Q = live_base_q + self.active_clean
        self.ops = Counter()
        self.pending = None

    def alloc_word(self):
        w = [self.free.pop() for _ in range(12)]
        for q in w:
            self.spare.remove(q)
            assert self.v[q] == 0
        self.active_clean += 12
        self.peak_Q = max(self.peak_Q, self.live_base + self.active_clean)
        return w

    def cx(self, i, j):
        assert i != j and i not in self.spare and j not in self.spare
        self.v[j] ^= self.v[i]
        self.ops["CX"] += 1

    def ccx(self, i, j, k):
        assert i != j and i != k and j != k
        assert i not in self.spare and j not in self.spare and k not in self.spare
        self.v[k] ^= self.v[i] & self.v[j]
        self.ops["CCX"] += 1

    def swap_words(self, a, b):
        for i, j in zip(a, b):
            assert i != j and i not in self.spare and j not in self.spare
            self.v[i], self.v[j] = self.v[j], self.v[i]
            self.ops["SWAP"] += 1

    def add_word(self, src, dst):
        for i, j in zip(src, dst):
            self.cx(i, j)

    def add_scaled(self, src, c, dst):
        if c == 0:
            return
        if c == 1:
            self.add_word(src, dst)
            return
        for i, out_bits in enumerate(const_mul_cols(c)):
            si = src[i]
            for j in out_bits:
                self.cx(si, dst[j])

    def add_sq(self, src, dst):
        """dst ^= src^2 in GF(2^12) (pure CX, 0 T)."""
        for i, out_bits in enumerate(SQ_COLS):
            si = src[i]
            for j in out_bits:
                self.cx(si, dst[j])

    def mul_multi(self, A, B, dst_specs):
        """Accumulate c_k * (A * B) into each (dst_k, c_k) using EXACTLY 42 CCX and 0 ancillas.
        A and B must be disjoint from each other and from all dst_k.
        """
        assert A is not B
        for dst, _ in dst_specs:
            assert dst is not A and dst is not B
        for t in range(42):
            fb = SHEAR_F_BITS[t]
            pa = A[fb[0]]
            pb = B[fb[0]]
            # Collect target wires receiving bit t
            m_val = SHEAR_M[t]
            targets = []
            for dst, c in dst_specs:
                cm = fmul(c, m_val)
                for b in bits12(cm):
                    targets.append(dst[b])
            if not targets:
                continue
            # Conjugate A and B parities onto pivots pa, pb
            for idx in fb[1:]:
                self.cx(A[idx], pa)
                self.cx(B[idx], pb)
            # Pivot-conjugate targets so ONE CCX delivers to all target wires!
            p0 = targets[0]
            for q in targets[1:]:
                self.cx(p0, q)
            self.ccx(pa, pb, p0)
            for q in targets[:0:-1]:
                self.cx(p0, q)
            # Un-conjugate A and B
            for idx in fb[:0:-1]:
                self.cx(B[idx], pb)
                self.cx(A[idx], pa)

    def hmr_erase_sum2_prod(self, tmp, A1, B1, A2, B2):
        """Erase tmp = A1*B1 + A2*B2 via 12 HMR + CZ_IF (0 T), verifying every sign bit = 0."""
        for k in range(12):
            q_tmp = tmp[k]
            assert self.pending is None and q_tmp not in self.spare
            self.pending = self.v[q_tmp]
            self.v[q_tmp] = 0
            self.ops["HMR"] += 1
            self.free.append(q_tmp)
            self.spare.add(q_tmp)
            self.active_clean -= 1
            for t in TERMS_BY_BIT[k]:
                fb = SHEAR_F_BITS[t]
                for A, B in ((A1, B1), (A2, B2)):
                    pa, pb = A[fb[0]], B[fb[0]]
                    for idx in fb[1:]:
                        self.cx(A[idx], pa)
                        self.cx(B[idx], pb)
                    self.pending ^= self.v[pa] & self.v[pb]
                    self.ops["CZ_IF"] += 1
                    for idx in fb[:0:-1]:
                        self.cx(B[idx], pb)
                        self.cx(A[idx], pa)
            assert self.pending == 0, f"HMR sign mismatch at bit {k}"
            self.pending = None

    def karatsuba_b2_block_forward_mul(self, j):
        """Block of 2 coeffs C_j, C_{j+1} in W[j+2], W[j+3] -> add (p+sX)(C_j+C_{j+1}X)
        into W[j], W[j+1], W[j+2] using 3 mul12 (126 T), 0 ancillas, 0 HMR."""
        # 1. W[j+1] ^= (p+s)*(W[j+2]+W[j+3])
        self.add_word(self.s_w, self.p_w)
        self.add_word(self.W[j + 3], self.W[j + 2])
        self.mul_multi(self.p_w, self.W[j + 2], [(self.W[j + 1], 1)])
        self.add_word(self.W[j + 3], self.W[j + 2])
        self.add_word(self.s_w, self.p_w)
        # 2. p*W[j+2] -> W[j], W[j+1]
        self.mul_multi(self.p_w, self.W[j + 2], [(self.W[j], 1), (self.W[j + 1], 1)])
        # 3. s*W[j+3] -> W[j+1], W[j+2]
        self.mul_multi(self.s_w, self.W[j + 3], [(self.W[j + 1], 1), (self.W[j + 2], 1)])

    def karatsuba_b2_block_deflate(self, j):
        """Exact gate-by-gate inverse of karatsuba_b2_block_forward_mul (3 mul12, 0 ancillas, 0 HMR)."""
        # 3-inv. s*W[j+3] -> W[j+1], W[j+2]
        self.mul_multi(self.s_w, self.W[j + 3], [(self.W[j + 1], 1), (self.W[j + 2], 1)])
        # 2-inv. p*W[j+2] -> W[j], W[j+1]
        self.mul_multi(self.p_w, self.W[j + 2], [(self.W[j], 1), (self.W[j + 1], 1)])
        # 1-inv. W[j+1] ^= (p+s)*(W[j+2]+W[j+3])
        self.add_word(self.s_w, self.p_w)
        self.add_word(self.W[j + 3], self.W[j + 2])
        self.mul_multi(self.p_w, self.W[j + 2], [(self.W[j + 1], 1)])
        self.add_word(self.W[j + 3], self.W[j + 2])
        self.add_word(self.s_w, self.p_w)

    def toom_b3_block_remul(self, j):
        """Block of 3 coeffs C_j, C_{j+1}, C_{j+2} in W[j+2], W[j+3], W[j+4]:
        Add (p+sX)(C_j + C_{j+1}X + C_{j+2}X^2) into W[j..j+3] using 4 mul12 (168 T),
        1 clean word tmp (12 q), and 0-T Fibonacci-HMR erasure (12 HMR)."""
        tmp = self.alloc_word()
        w0, w1, c0, c1, c2 = self.W[j], self.W[j + 1], self.W[j + 2], self.W[j + 3], self.W[j + 4]
        # P0 = p * c0 -> w0 (1), w1 (ALPHA4), tmp (ALPHA4_SQ)
        self.mul_multi(self.p_w, c0, [(w0, 1), (w1, ALPHA4), (tmp, ALPHA4_SQ)])
        # P1 = (p+s)*(c0+c1+c2) -> w1 (ALPHA4_SQ), tmp (ALPHA4)
        self.add_word(self.s_w, self.p_w)
        self.add_word(c1, c0)
        self.add_word(c2, c0)
        self.mul_multi(self.p_w, c0, [(w1, ALPHA4_SQ), (tmp, ALPHA4)])
        self.add_word(c2, c0)
        self.add_word(c1, c0)
        self.add_word(self.s_w, self.p_w)
        # P_alpha = (p + ALPHA4*s)*(c0 + ALPHA4*c1 + ALPHA4_SQ*c2) -> w1 (1), tmp (1)
        self.add_scaled(self.s_w, ALPHA4, self.p_w)
        self.add_scaled(c1, ALPHA4, c0)
        self.add_scaled(c2, ALPHA4_SQ, c0)
        self.mul_multi(self.p_w, c0, [(w1, 1), (tmp, 1)])
        self.add_scaled(c2, ALPHA4_SQ, c0)
        self.add_scaled(c1, ALPHA4, c0)
        self.add_scaled(self.s_w, ALPHA4, self.p_w)
        # P_inf = s * c2 -> w1 (ALPHA4), tmp (ALPHA4_SQ), c1 (1)
        self.mul_multi(self.s_w, c2, [(w1, ALPHA4), (tmp, ALPHA4_SQ), (c1, 1)])
        # Deposit tmp (= s*C_{j+1} + p*C_{j+2}) into c0 (= W[j+2])
        self.add_word(tmp, c0)
        # Erase tmp = s*W[j+3] + (s^2 + p)*W[j+4] via HMR (0 T)!
        self.add_sq(self.s_w, self.p_w)
        self.hmr_erase_sum2_prod(tmp, self.s_w, c1, self.p_w, c2)
        self.add_sq(self.s_w, self.p_w)

    def run_deflate_forward(self):
        """In-place forward deflation: (W=D_r, s, p) -> (W=[s, p, C_0..C_{m-1}], 0, 0).
        Uses Zero-Ancilla 0-HMR Karatsuba B=2 (m is odd: tail 1 + (m-1)/2 blocks of 2).
        """
        m = self.m
        # Reverse monic tail for C_{m-1} and implicit C_m = 1
        self.add_word(self.s_w, self.W[m + 1])
        self.add_word(self.p_w, self.W[m])
        self.mul_multi(self.s_w, self.W[m + 1], [(self.W[m], 1)])
        self.mul_multi(self.p_w, self.W[m + 1], [(self.W[m - 1], 1)])
        # Reverse B=2 blocks from top down to 0
        for j in range(m - 3, -1, -2):
            self.karatsuba_b2_block_deflate(j)
        # Now W[0] == 0, W[1] == 0, W[2..m+1] == C_0..C_{m-1}; swap (s, p) into (W[0], W[1])!
        assert all(self.v[q] == 0 for q in self.W[0]) and all(self.v[q] == 0 for q in self.W[1])
        self.swap_words(self.s_w, self.W[0])
        self.swap_words(self.p_w, self.W[1])
        assert all(self.v[q] == 0 for q in self.s_w) and all(self.v[q] == 0 for q in self.p_w)

    def run_remul_reverse(self):
        """In-place reverse re-multiplication: (W=[s, p, C_0..C_{m-1}], 0, 0) -> (W=D_r, s, p).
        Uses 1-Word-Ancilla Toom-3 + 0-T Fibonacci-HMR (with B=2 / tail for m mod 3).
        """
        m = self.m
        # Swap (s, p) out of (W[0], W[1]) into clean (s_w, p_w); now W[0]=W[1]=0!
        self.swap_words(self.s_w, self.W[0])
        self.swap_words(self.p_w, self.W[1])
        assert all(self.v[q] == 0 for q in self.W[0]) and all(self.v[q] == 0 for q in self.W[1])
        j = 0
        while m - j >= 3:
            self.toom_b3_block_remul(j)
            j += 3
        if m - j == 2:
            self.karatsuba_b2_block_forward_mul(j)
            j += 2
        elif m - j == 1:
            self.mul_multi(self.p_w, self.W[j + 2], [(self.W[j], 1)])
            self.mul_multi(self.s_w, self.W[j + 2], [(self.W[j + 1], 1)])
            j += 1
        assert j == m
        # Monic leading term C_m = 1: add p to W[m], s to W[m+1]
        self.add_word(self.p_w, self.W[m])
        self.add_word(self.s_w, self.W[m + 1])

    def export_W(self):
        return [[self.v[q] for q in w] for w in self.W]

    def export_sp(self):
        return [self.v[q] for q in self.s_w], [self.v[q] for q in self.p_w]


def pack_col(col_u16):
    """Pack 1D uint16 array of length n into 12 Python big-int bitplanes."""
    return [int.from_bytes(np.packbits((col_u16 >> b) & 1, bitorder="little"), "little") for b in range(12)]


def build_extra_directed_roots():
    """120 directed edge/singular root tuples covering D_r=X^r, single padding zero,
    high-address labels, all k=0..35, equal-spacing, and all 12 MSB positions of s=a+b."""
    rows = []
    # All k=0..35 low (1..k) and high (4096-k..4095) = 72 cases
    for k in range(36):
        rows.append([0] * (35 - k) + list(range(1, k + 1)))
        rows.append([0] * (35 - k) + list(range(4096 - k, 4096)))
    # All 12 MSB positions of s = a^b with k=35 and k=34 = 24 cases
    for msb in range(12):
        a = 1
        b = 1 ^ (1 << msb)
        if b == 0:
            a, b = 2, 3
        if a > b:
            a, b = b, a
        tail = [x for x in range(4060, 4096) if x not in (a, b)][:33]
        rows.append(sorted([a, b] + tail))
        rows.append([0] + sorted([b] + tail))
    # 24 strided / clustered cases across all 16 top-4 groups
    for g in range(16):
        base = max(1, g * 256)
        rows.append(list(range(base, base + 35)))
    for k in (1, 2, 3, 4, 32, 33, 34, 35):
        rows.append([0] * (35 - k) + [1 + (i * 117) % 4095 for i in range(k)])
    out = np.array([sorted(r) for r in rows], dtype=np.uint16)
    assert out.shape == (120, 35)
    return out


def run_suite5():
    t0 = time.monotonic()
    # Load EXACT shared 102,440 cohort from pair_council_02/chair/check.py weighted(full=True)
    sys.path.insert(0, str(P2_DIR / "chair"))
    from check import weighted as p2_weighted

    common = p2_weighted(full=True)
    ref_sha = json.loads((P2_DIR / "RESULTS.json").read_text(encoding="utf-8-sig"))["VERIFIED"]["pair_sha256"]
    assert hashlib.sha256(common.tobytes()).hexdigest() == ref_sha
    assert common.shape == (102440, 70)

    extra_x = build_extra_directed_roots()
    all_x = np.vstack([common[:, :35], extra_x])
    del common
    n_total = len(all_x)
    assert n_total == 102560
    # Verify invariants on all_x: sorted increasing, zeros on left, nonzero roots distinct
    assert (all_x[:, :-1] <= all_x[:, 1:]).all()
    assert ((all_x[:, :-1] == 0) | (all_x[:, :-1] < all_x[:, 1:])).all()

    # Build monic D_r (coeffs 0..r-1) iteratively from r=1 -> 3 -> 5 -> ... -> 35!
    # At each odd r = 2*j + 1, we compute D_r from C = D_{r-2} and (a, b) = (x_{35-r}, x_{36-r}),
    # then IMMEDIATELY run BOTH forward DeflateCircuit (B=2) and reverse DeflateCircuit (B=3 + HMR),
    # freeing old D arrays so peak RSS stays tiny!
    C_cur = all_x[:, 34:35].copy()  # D_1(X) = X + x_34 (shape (n, 1))
    stages_ledger = []
    tot_fwd_T = 0
    tot_rev_T = 0
    tot_rev_HMR = 0
    tot_ruffini_T_both = 0
    peak_Q_global = 0
    zero_planes = [[0] * 12, [0] * 12]

    for r in range(3, 36, 2):
        m = r - 2
        i_ext = 35 - r
        live_base = 840 if i_ext < 6 else 855 - 3 * i_ext
        a_col = all_x[:, i_ext]
        b_col = all_x[:, i_ext + 1]
        s_col = a_col ^ b_col
        p_col = vmul_np(a_col, b_col)
        # Classical reference D_r = (X^2 + sX + p) * C_cur (monic C_cur of degree m)
        D_ref = np.zeros((n_total, r), dtype=np.uint16)
        D_ref[:, 2:] ^= C_cur
        # + s*X*C_cur
        D_ref[:, 1 : m + 1] ^= vmul_np(C_cur, s_col[:, None])
        D_ref[:, m + 1] ^= s_col
        # + p*C_cur
        D_ref[:, 0:m] ^= vmul_np(C_cur, p_col[:, None])
        D_ref[:, m] ^= p_col

        # Pack bitplanes
        planes_D = [pack_col(D_ref[:, j]) for j in range(r)]
        planes_C = [pack_col(C_cur[:, j]) for j in range(m)]
        plane_s = pack_col(s_col)
        plane_p = pack_col(p_col)
        expected_packet = [plane_s, plane_p] + planes_C

        # 1) Forward Deflate (B=2 Karatsuba, 0 extra ancillas beyond s,p, 0 HMR)
        cf = DeflateCircuit(r, live_base, planes_D, plane_s, plane_p, n_total, max_clean_q=24)
        cf.run_deflate_forward()
        out_packet = cf.export_W()
        assert out_packet == expected_packet, f"Forward deflate mismatch at r={r}"
        exp_fwd_muls = 3 * ((m - 1) // 2) + 2
        assert cf.ops["CCX"] == exp_fwd_muls * 42 and cf.ops["HMR"] == 0

        # 2) Reverse Re-Multiply (B=3 Toom + 0-T Fibonacci-HMR, 12 extra ancillas beyond s,p)
        cr = DeflateCircuit(r, live_base, out_packet, zero_planes[0], zero_planes[1], n_total, max_clean_q=36)
        cr.run_remul_reverse()
        out_D = cr.export_W()
        out_s, out_p = cr.export_sp()
        assert out_D == planes_D, f"Reverse remul D mismatch at r={r}"
        assert out_s == plane_s and out_p == plane_p, f"Reverse remul (s,p) mismatch at r={r}"
        q3, rem3 = divmod(m, 3)
        exp_rev_muls = 4 * q3 + (3 if rem3 == 2 else (2 if rem3 == 1 else 0))
        assert cr.ops["CCX"] == exp_rev_muls * 42 and cr.ops["HMR"] == 12 * q3

        tot_fwd_T += cf.ops["CCX"]
        tot_rev_T += cr.ops["CCX"]
        tot_rev_HMR += cr.ops["HMR"]
        tot_ruffini_T_both += 4 * m * 42
        peak_Q_global = max(peak_Q_global, cf.peak_Q, cr.peak_Q)

        stages_ledger.append(
            dict(
                r=r,
                m=m,
                live_base_Q=live_base,
                fwd_Q=cf.peak_Q,
                rev_Q=cr.peak_Q,
                fwd_mul12=exp_fwd_muls,
                rev_mul12=exp_rev_muls,
                fwd_T=cf.ops["CCX"],
                rev_T=cr.ops["CCX"],
                rev_HMR=cr.ops["HMR"],
                fwd_CX=cf.ops["CX"],
                rev_CX=cr.ops["CX"],
                rev_CZ_IF=cr.ops["CZ_IF"],
                ruffini_both_T=4 * m * 42,
            )
        )
        # Advance C_cur = D_ref for next stage r+2
        C_cur = D_ref
        del planes_D, planes_C, out_packet, out_D, cf, cr

    assert tot_fwd_T == 442 * 42 == 18564
    assert tot_rev_T == 391 * 42 == 16422
    assert tot_fwd_T + tot_rev_T == 833 * 42 == 34986
    assert tot_ruffini_T_both == 1156 * 42 == 48552
    assert peak_Q_global == 876

    combined_verified_T = PRIOR_VERIFIED_T + tot_fwd_T + tot_rev_T
    rem_876 = 290e9 / (R0 * 876 * 876) - combined_verified_T
    rem_889 = 290e9 / (R0 * 889 * 889) - combined_verified_T

    return dict(
        scope="Gate-level literal simulation of the in-place quadratic deflation/re-multiplication half of all 17 F_r and F_r^{-1} stages (r=35..3). Coherent root-pair extraction D_r <-> (D_r, s, p) and H/H^{-1} are NOT included.",
        shared_weighted=102400,
        shared_directed=40,
        extra_directed_singular=120,
        total_cases_verified=n_total,
        pair_sha256=ref_sha,
        peak_Q=peak_Q_global,
        fwd_total_mul12=442,
        rev_total_mul12=391,
        fwd_total_T=tot_fwd_T,
        rev_total_T=tot_rev_T,
        both_total_T=tot_fwd_T + tot_rev_T,
        ruffini_baseline_both_T=tot_ruffini_T_both,
        savings_vs_ruffini_both_T=tot_ruffini_T_both - (tot_fwd_T + tot_rev_T),
        rev_total_HMR_per_shot=tot_rev_HMR,
        weighted_HMR_coefficients_verified=102400 * tot_rev_HMR,
        total_HMR_coefficients_verified=n_total * tot_rev_HMR,
        value_errors=0,
        restoration_errors=0,
        unpaid_HMR_errors=0,
        stages=stages_ledger,
        budget_accounting=dict(
            prior_verified_T=PRIOR_VERIFIED_T,
            new_verified_deflation_both_T=tot_fwd_T + tot_rev_T,
            combined_verified_T_non_overlapping=combined_verified_T,
            projected_remaining_T_for_H_and_34_extractions_Q876=round(rem_876, 6),
            projected_remaining_T_for_H_and_34_extractions_Q889=round(rem_889, 6),
            projected_avg_T_per_extraction_if_H_zero_Q876=round(rem_876 / 34.0, 2),
            projected_avg_T_per_extraction_if_H_zero_Q889=round(rem_889 / 34.0, 2),
        ),
        time_s=round(time.monotonic() - t0, 3),
    )


def main():
    t_all = time.monotonic()
    print("[Suite 1] Additive subspace taxonomy & Kneser space bounds...", flush=True)
    s1 = run_suite1()
    print(
        f"  OK ({s1['receipt']['time_s']}s) Q_max={s1['receipt']['global_width_ceiling']['Q_max_for_290B_with_zero_missing_T']}",
        flush=True,
    )

    print("[Suite 2] Reversible pebbling DP, dirty-bank & anti-amortization...", flush=True)
    s2 = run_suite2(s1)
    print(f"  OK ({s2['time_s']}s) L11_p4={s2['pebble_L11'][3]['min_folds_topdown_clean']} folds", flush=True)

    print("[Suite 3] Hermite-jet, GF(64) 15-T mul6 & char-2 Tangent Graeffe...", flush=True)
    s3 = run_suite3(s1)
    print(
        f"  OK ({s3['time_s']}s) r35: prior=15708 T -> HJ={s3['hermite_jet']['r35_hermite_jet_T_one_way']} T -> GF64+HJ={s3['subfield_gf64']['r35_T_one_way']} T",
        flush=True,
    )

    print("[Suite 4] Finite differences, direct D_35 algebraic/boolean bounds...", flush=True)
    s4 = run_suite4(s1)
    print(
        f"  OK ({s4['time_s']}s) D_35 alg_deg>={s4['direct_algebraic_deg_bounds_on_Dr'][0]['total_deg_and_det_size_lb']}, "
        f"phi11_deg(s)={s4['affine_slice_phi11_on_D35']['fixed_p1_vary_s_min_boolean_deg']}",
        flush=True,
    )

    print("[Suite 5] Full gate-level 17-stage verification on 102,560 cases...", flush=True)
    s5 = run_suite5()
    print(
        f"  OK ({s5['time_s']}s) Q={s5['peak_Q']}, both={s5['both_total_T']} T (saved {s5['savings_vs_ruffini_both_T']} T vs Ruffini), "
        f"weighted_HMR={s5['weighted_HMR_coefficients_verified']}, errors=0",
        flush=True,
    )

    peak_rss = PS.memory_info().peak_wset
    receipt = dict(
        VERIFIED=dict(
            suite1_subspace_taxonomy=s1["receipt"],
            suite2_pebbling_and_dirty_bank=s2,
            suite3_constructive_folding=s3,
            suite4_finite_diff_and_direct_D35_bounds=s4,
            suite5_gate_level_deflation_17_stages=s5,
            peak_RSS_bytes=peak_rss,
            total_time_s=round(time.monotonic() - t_all, 3),
        ),
        PROJECTED=dict(
            first_missing_operations="H and H^{-1} (S_35..S_69 <-> D_35 in place) AND coherent root-pair extraction D_r <-> (D_r, s, p) for r=35,33,...,3 in <=36 clean qubits.",
            remaining_budget_Q876_T=s5["budget_accounting"]["projected_remaining_T_for_H_and_34_extractions_Q876"],
            remaining_budget_Q889_T=s5["budget_accounting"]["projected_remaining_T_for_H_and_34_extractions_Q889"],
            submission_eligible=False,
        ),
    )
    (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"ALL SUITES VERIFIED in {round(time.monotonic() - t_all, 3)}s, peak_RSS={peak_rss}", flush=True)


if __name__ == "__main__":
    main()
