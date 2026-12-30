# SPDX-License-Identifier: Apache-2.0
"""Neon amplitude research (Council 3, neon_residues):
Joint amplitude extraction for E35 and E34 without repeated matrix inversion.

Verifies:
  Suite 1: Exact integer selector lower bounds (>=199 / >=208 / >=274 bits),
           exact F2-nullspace characterization of the minimal annihilator R(X),
           and generalized m-node constant-width (840-qubit) complementary states.
  Suite 2: Low-rank Hankel/Woodbury obstructions (k<=34 singularity, rank-1 drop,
           Bezoutian padding failure), nonsingular deflated Cauchy-Stieltjes & shifted
           determinant identities on the singular Hankel family, and two-node CRT
           idempotent H(X) obstructions (width overflow 73 words + k<=33 collapse).
  Suite 3: Physical gate-level verification of the Tellegen-Lagrange simultaneous dual
           functional (38 mul12 for 4 moments, 34 mul12 for 2 moments; both Q=840
           zero-ancilla pivot-conjugated lowering and Q=864 2-word cached lowering),
           the 0..32 Galois-burst update (1,164 T, 96 HMR, Q=876), and the GF(2^12)
           retained-norm inversion tower on all 4,096 elements.
  Suite 4: Full bit-parallel gate-level simulation (every CX, CCX, CSWAP, X, SWAP,
           HMR, CZ_IF, Z_IF executed literally) of BOTH CRJP-R (selector provides
           ONLY R(X); 10,805 T/dir, Q=877) and CRJP-ab (selector provides R(X), a, b
           in 840 q; 9,525 T/dir, Q=876), forward and exact inverse, across all
           102,400 weighted w_k^2 samples + 40 shared directed + all 36 weights of
           the singular Hankel family + 124 equal-weight/edge adversarial cases.
  Suite 5: Exact downstream interface verification (S'_0..S'_32, D^(33)) -> S'_0..S'_65
           and non-overlapping global budget accounting.
"""
from collections import Counter
from functools import lru_cache
import hashlib
import json
from math import comb, log2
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
P2_RECEIPTS = RESEARCH_ROOT / "pair_council_02" / "receipts"

MOD = 0x1053
Q_FIELD = 4096
M_FIELD = Q_FIELD - 1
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
    cur = x
    for _ in range(12):
        y ^= cur
        cur = mul(cur, cur)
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


def bits(mask):
    return [i for i in range(12) if (mask >> i) & 1]


C_TRACE = next(i for i in range(1, Q_FIELD) if trace(i))


def artin(x):
    return x ^ mul(x, x) ^ (C_TRACE if (x & 1) else 0)


def matrix_ops(linear):
    cols = [linear(1 << i) for i in range(12)]
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(12)) for i in range(12)]
    seq = []

    def add_row(i, j):
        seq.append((i, j))
        rows[j] ^= rows[i]

    for i in range(12):
        if not ((rows[i] >> i) & 1):
            add_row(next(j for j in range(i + 1, 12) if (rows[j] >> i) & 1), i)
        for j in range(12):
            if i != j and ((rows[j] >> i) & 1):
                add_row(i, j)
    assert rows == [1 << i for i in range(12)]
    return tuple(reversed(seq))


SQ_OPS = matrix_ops(frob)
AS_OPS = matrix_ops(artin)
assert len({artin(i) for i in range(Q_FIELD)}) == Q_FIELD
assert all(artin(i) == (mul(i, i) ^ i) for i in range(0, Q_FIELD, 2))


@lru_cache(maxsize=None)
def twist(form, j, omit=0):
    return sum(
        1 << i
        for i in range(12)
        if not ((omit >> i) & 1) and ((form & frob(1 << i, j)).bit_count() & 1)
    )


# Load and independently verify the 42-term symmetric GF(2^12) bilinear table.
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
# 2. Polynomial helpers over GF(2^12) (low coefficient first)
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


def p_divmod(a, b):
    b = p_trim(b)
    assert b
    rem = p_trim(a)
    if len(rem) < len(b):
        return [], rem
    q = [0] * (len(rem) - len(b) + 1)
    inv_lc = finv(b[-1])
    while len(rem) >= len(b):
        shift = len(rem) - len(b)
        c = fmul(rem[-1], inv_lc)
        q[shift] = c
        for i, v in enumerate(b):
            if v:
                rem[i + shift] ^= fmul(v, c)
        rem = p_trim(rem)
    return p_trim(q), rem


def p_gcd_ext(a, b):
    a, b = p_trim(a), p_trim(b)
    u0, u1 = [1], []
    v0, v1 = [], [1]
    while b:
        q, r = p_divmod(a, b)
        a, b = b, r
        u0, u1 = u1, p_add(u0, p_mul(q, u1))
        v0, v1 = v1, p_add(v0, p_mul(q, v1))
    if a:
        inv_lc = finv(a[-1])
        a = [fmul(c, inv_lc) for c in a]
        u0 = [fmul(c, inv_lc) for c in u0]
        v0 = [fmul(c, inv_lc) for c in v0]
    return a, u0, v0


def p_from_roots(roots):
    p = [1]
    for r in roots:
        p = p_mul(p, [r, 1])
    return p


def gf_det_and_inv(mat):
    """Exact determinant and inverse (if nonsingular) of an m x m matrix over GF(2^12)."""
    m = len(mat)
    A = [row[:] for row in mat]
    I = [[1 if i == j else 0 for j in range(m)] for i in range(m)]
    det = 1
    for col in range(m):
        piv = next((r for r in range(col, m) if A[r][col]), None)
        if piv is None:
            return 0, None
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            I[col], I[piv] = I[piv], I[col]
        pv = A[col][col]
        det = fmul(det, pv)
        inv_pv = finv(pv)
        for j in range(col, m):
            A[col][j] = fmul(A[col][j], inv_pv)
        for j in range(m):
            I[col][j] = fmul(I[col][j], inv_pv)
        for r in range(m):
            if r != col and A[r][col]:
                fac = A[r][col]
                for j in range(col, m):
                    A[r][j] ^= fmul(fac, A[col][j])
                for j in range(m):
                    I[r][j] ^= fmul(fac, I[col][j])
    return det, I


def hankel(S, m):
    return [[S[i + j] for j in range(m)] for i in range(m)]


# ---------------------------------------------------------------------------
# 3. Clean-room retained-norm GF(2^12) inversion tower (15+6+3+12+30 CCX)
# ---------------------------------------------------------------------------
def _pivot(a, q):
    b = fmul(a, finv(a ^ fpow(a, q)))
    assert (b ^ fpow(b, q)) == 1
    return b


def _mix(mask, base):
    r = 0
    for j in bits(mask):
        r ^= base[j]
    return r


def _basis_map(B):
    t = {_mix(i, B): i for i in range(1 << len(B))}
    assert len(t) == (1 << len(B))
    return t


_A2 = fpow(2, 1365)
_A3 = fpow(2, 585)
_A6 = fpow(2, 65)
_C6 = _pivot(2, 64)
_B3 = _pivot(_A6, 8)
_BASE2 = [1, _A2]
_BASE3 = [1, _A3, fmul(_A3, _A3)]
_BASE6 = _BASE3 + [fmul(_B3, x) for x in _BASE3]
_BASE12 = [1 << i for i in range(12)]
_D2, _D3, _D6 = _basis_map(_BASE2), _basis_map(_BASE3), _basis_map(_BASE6)
_BEXT = [fmul(x, fpow(_A6, j)) for j in range(3) for x in _BASE2]
_DEXT = _basis_map(_BEXT)


def _split_ext(v, t, q):
    hi = v ^ fpow(v, q)
    return v ^ fmul(hi, t), hi


def _put_qform(prog, a, b, w):
    if not w or not a:
        return
    if a == b:
        b = 0
    prog.append((a, b, w))


def _small_mul(P, U, V, B, lookup, post):
    bars = [
        [sum(1 << i for i, v in enumerate(vals) if (lookup[v] >> j) & 1) for j in range(len(B))]
        for vals in (U, V)
    ]
    A, C = bars
    diag = [fmul(v, v) for v in B]
    for i in range(len(B)):
        for j in range(i):
            z = fmul(B[i], B[j])
            diag[i] ^= z
            diag[j] ^= z
            _put_qform(P, A[i] ^ A[j], C[i] ^ C[j], post(z))
    for j, v in enumerate(diag):
        _put_qform(P, A[j], C[j], post(v))


def _m6_mul(P, U, V, post):
    def image(x, z):
        d = _DEXT[x]

        def coeff(i):
            return _mix((d >> (2 * i)) & 3, _BASE2)

        if z is None:
            return coeff(2)
        return coeff(0) ^ fmul(z, coeff(1) ^ fmul(z, coeff(2)))

    for z in [*_D2, None]:
        weight = 1
        for y in _D2:
            if z == y:
                continue
            weight = fmul(weight, _A6 ^ y)
            if z is not None:
                weight = fmul(weight, finv(z ^ y))
        _small_mul(
            P,
            [image(u, z) for u in U],
            [image(v, z) for v in V],
            _BASE2,
            _D2,
            lambda w, wt=weight: post(fmul(wt, w)),
        )


def _m3_mul(P, U, V, post):
    _small_mul(P, U, V, _BASE3, _D3, post)


def _build_norm(B, t, q, D, make):
    P = []
    U, V = map(list, zip(*(_split_ext(v, t, q) for v in B)))
    make(P, U, V, lambda w: D[w])
    for i, (lo, hi) in enumerate(zip(U, V)):
        _put_qform(P, 1 << i, 0, D[fmul(lo, lo) ^ fmul(fmul(t, t) ^ t, fmul(hi, hi))])
    return P


def _build_inv3():
    P = []
    for i, x in enumerate(_BASE3):
        _put_qform(P, 1 << i, 0, _D3[fpow(x, 6)])
        for j in range(i):
            y = _BASE3[j]
            _put_qform(P, 1 << i, 1 << j, _D3[fpow(x ^ y, 6) ^ fpow(x, 6) ^ fpow(y, 6)])
    return P


def _build_conj(B, K, D, t, q, make):
    P = []
    a, b = map(list, zip(*(_split_ext(fpow(v, q), t, q) for v in B)))
    v = [0] * len(B) + K
    make(P, a + [0] * len(K), v, lambda w: D[w] if D else w)
    make(P, b + [0] * len(K), v, lambda w: D[fmul(t, w)] if D else fmul(t, w))
    return P


TOWER_N = _build_norm(_BASE12, _C6, 64, _D6, _m6_mul)
TOWER_T = _build_norm(_BASE6, _B3, 8, _D3, _m3_mul)
TOWER_Z = _build_inv3()
TOWER_W = _build_conj(_BASE6, _BASE3, _D6, _B3, 8, _m3_mul)
TOWER_H = _build_conj(_BASE12, _BASE6, None, _C6, 64, _m6_mul)


def verify_tower():
    def eval_form(prog, x):
        val = 0
        for a, b, y in prog:
            if ((x & a).bit_count() & 1) and (b == 0 or ((x & b).bit_count() & 1)):
                val ^= y
        return val

    counts = [sum(bool(b) for _, b, _ in P) for P in (TOWER_N, TOWER_T, TOWER_Z, TOWER_W, TOWER_H)]
    assert counts == [15, 6, 3, 12, 30], counts
    for x in range(Q_FIELD):
        n = eval_form(TOWER_N, x)
        t = eval_form(TOWER_T, n)
        z = eval_form(TOWER_Z, t)
        w = eval_form(TOWER_W, n | (z << 6))
        h = eval_form(TOWER_H, x | (w << 12))
        assert _mix(n, _BASE6) == fpow(x, 65)
        assert _mix(t, _BASE3) == fpow(_mix(n, _BASE6), 9)
        assert _mix(z, _BASE3) == fpow(_mix(t, _BASE3), 6)
        assert _mix(w, _BASE6) == fpow(_mix(n, _BASE6), 62)
        assert h == fpow(x, 4094)
    return counts


@lru_cache(maxsize=None)
def _form_pivots(a, b):
    p = (a & -a).bit_length() - 1
    change = [(i, p) for i in range(a.bit_length()) if i != p and ((a >> i) & 1)]
    if not b:
        return (p, None, change)
    if (b >> p) & 1:
        b ^= a ^ (1 << p)
    q = next(j for j in range(b.bit_length()) if j != p and ((b >> j) & 1))
    change.extend((i, q) for i in range(b.bit_length()) if i != q and ((b >> i) & 1))
    return p, q, change


# ---------------------------------------------------------------------------
# 4. Tellegen-Lagrange Simultaneous Dual Functional (38 mul12 & 34 mul12)
# ---------------------------------------------------------------------------
def build_tellegen_lagrange():
    """Construct exact Tellegen-Lagrange evaluation-interpolation plans over GF(64) <= GF(2^12).
    33 finite points alpha_0..alpha_32 in GF(64) plus optimal infinity tail:
      - 4-moment plan (CRJP-R): 33 finite + 5 infinity = 38 mul12 (1,596 T, 0 HMR).
      - 2-moment plan (CRJP-ab): 33 finite + 1 infinity = 34 mul12 (1,428 T, 0 HMR).
    """
    gf64 = [x for x in range(Q_FIELD) if frob(x, 6) == x]
    assert len(gf64) == 64
    alphas = gf64[:33]
    assert len(set(alphas)) == 33 and alphas[0] == 0

    E = p_from_roots(alphas)  # monic degree 33
    assert len(E) == 34 and E[33] == 1
    e32, e31 = E[32], E[31]

    L_polys = []
    for k, ak in enumerate(alphas):
        q, rem = p_divmod(E, [ak, 1])
        assert not rem and len(q) == 33
        denom = p_eval(q, ak)
        assert denom != 0
        inv_d = finv(denom)
        Lk = [fmul(c, inv_d) for c in q]
        assert len(Lk) == 33
        L_polys.append(Lk)

    # Verify exact polynomial interpolation identity: sum_k alpha_k^j L_k(X) == X^j for j=0..32.
    for j in range(33):
        acc = [0] * 33
        for k, ak in enumerate(alphas):
            wt = fpow(ak, j)
            if wt:
                for i in range(33):
                    acc[i] ^= fmul(wt, L_polys[k][i])
        expected = [1 if i == j else 0 for i in range(33)]
        assert acc == expected

    # Precompute bit-level linear forms for each step:
    # A step is (r_coeffs: list[(word_idx, gf_const)], s_coeffs: list[(word_idx, gf_const)],
    #            dst_specs: list[(dst_word_idx, gf_const)]).
    def nonzero_pairs(seq, offset=0):
        return [(offset + i, c) for i, c in enumerate(seq) if c]

    # r_tilde_0 = r32
    # r_tilde_1 = r31 + e32 * r32
    # r_tilde_2 = r30 + e32 * r31 + (e31 + e32^2) * r32
    r0_c = [(32, 1)]
    r1_c = [(i, c) for i, c in ((31, 1), (32, e32)) if c]
    r2_c = [(i, c) for i, c in ((30, 1), (31, e32), (32, e31 ^ fmul(e32, e32))) if c]

    def combine_lin(pairs_a, pairs_b):
        acc = {}
        for idx, c in pairs_a:
            acc[idx] = acc.get(idx, 0) ^ c
        for idx, c in pairs_b:
            acc[idx] = acc.get(idx, 0) ^ c
        return sorted((idx, c) for idx, c in acc.items() if c)

    # e_t = L_S(X^t E) = sum_{i=0}^{33} E[i] S_{i+t}
    e0_s = nonzero_pairs(E, 0)
    e1_s = nonzero_pairs(E, 1)
    e2_s = nonzero_pairs(E, 2)

    # 5-mul infinity tail for 4 outputs (targets 33, 34, 35, 36):
    #   1) S36 ^= r_tilde_0 * e_2                     (reads S0..S35, writes S36)
    #   2) S35,S36 ^= r_tilde_1 * (e_0 + e_1)         (reads S0..S34, writes S35,S36)
    #   3) S35 ^= (r_tilde_0 + r_tilde_1) * e_1       (reads S0..S34, writes S35)
    #   4) S36 ^= (r_tilde_2 + r_tilde_1) * e_0       (reads S0..S33, writes S36)
    #   5) S34 ^= r_tilde_0 * e_0                     (reads S0..S33, writes S34)
    inf_4 = [
        (r0_c, e2_s, [(36, 1)]),
        (r1_c, combine_lin(e0_s, e1_s), [(35, 1), (36, 1)]),
        (combine_lin(r0_c, r1_c), e1_s, [(35, 1)]),
        (combine_lin(r2_c, r1_c), e0_s, [(36, 1)]),
        (r0_c, e0_s, [(34, 1)]),
    ]
    # 1-mul infinity tail for 2 outputs (targets 33, 34):
    #   1) S34 ^= r32 * e_0                           (reads S0..S33, writes S34)
    inf_2 = [(r0_c, e0_s, [(34, 1)])]

    fin_4 = []
    fin_2 = []
    for k, ak in enumerate(alphas):
        r_vec = [(j, fpow(ak, j)) for j in range(33) if fpow(ak, j)]
        s_vec = nonzero_pairs(L_polys[k], 0)
        dst4 = [(33 + t, fpow(ak, t)) for t in range(4) if fpow(ak, t)]
        dst2 = [(33 + t, fpow(ak, t)) for t in range(2) if fpow(ak, t)]
        fin_4.append((r_vec, s_vec, dst4))
        fin_2.append((r_vec, s_vec, dst2))

    plan_4 = inf_4 + fin_4
    plan_2 = inf_2 + fin_2
    assert len(plan_4) == 38 and len(plan_2) == 34
    # Verify strict acyclicity: no step writes a word read by itself or any later step.
    for plan in (plan_4, plan_2):
        for idx, (_, s_vec, dst) in enumerate(plan):
            dst_words = {w for w, _ in dst}
            for later in range(idx, len(plan)):
                read_words = {w for w, _ in plan[later][1]}
                assert dst_words.isdisjoint(read_words)
    return alphas, E, plan_4, plan_2


# ---------------------------------------------------------------------------
# 5. Half-length (0..32) Galois-Burst Update Plan (1,164 T, 96 HMR, Q=876)
# ---------------------------------------------------------------------------
# Exact exponent tree hitting 1..32 once each at cap=3 (36 scratch qubits = Q 876):
#   ALLOC_U3: 42 T  (U3 = a * a^2)
#   BURST(G, A): {0: [T1, R1], 1: [R2], 3: [T8, R8], 5: [R32]} -> d=1 (144 T)
#   T8 subtree: BURST(T8, A) {0:R9,1:R10,2:R12,3:R16,4:R24} (144 T),
#               BURST(T8, U3) {2:R20} (42 T), HMR_FREE(T8, G, A, 3)
#   T1+T13 subtree: ALLOC T13, BURST(T1, U3) {2:[T13,R13]} (42 T),
#                   BURST(T13, A) {0:R14,1:R15,2:R17,3:R21,4:R29} (144 T),
#                   BURST(T13, U3) {2:R25} (42 T),
#                   HMR_FREE(T13, T1, U3, 2), HMR_FREE(T1, G, A, 0)
#   T3+T27 subtree: ALLOC T3, BURST(G, U3) {0:[T3,R3]} (42 T),
#                   BURST(T3, A) {0:R4,1:R5,2:R7,3:R11,4:R19} (144 T),
#                   ALLOC T27, BURST(T3, U3) {3:[T27,R27]} (42 T),
#                   BURST(T27, A) {2:R31} (42 T),
#                   HMR_FREE(T27, T3, U3, 3), HMR_FREE(T3, G, U3, 0)
#   T6+T22 subtree: ALLOC T6, BURST(G, U3) {1:[T6,R6]} (42 T),
#                   ALLOC T22, BURST(T6, A) {4:[T22,R22]} (42 T),
#                   BURST(T22, A) {0:R23} (42 T), BURST(T22, A) {2:R26} (42 T),
#                   BURST(T22, U3) {1:R28} (42 T), HMR_FREE(T22, T6, A, 4),
#                   BURST(T6, U3) {2:R18} (42 T), BURST(T6, U3) {3:R30} (42 T),
#                   HMR_FREE(T6, G, U3, 1), FREE_U3
BURST_0_32_PLAN = [
    ("ALLOC_U3",),
    ("ALLOC", "T1"),
    ("ALLOC", "T8"),
    ("BURST_D1", "G", "A", {0: ["T1", 1], 1: [2], 3: ["T8", 8], 5: [32]}),
    ("BURST_D1", "T8", "A", {0: [9], 1: [10], 2: [12], 3: [16], 4: [24]}),
    ("MUL_SINGLE", "T8", "U3", 2, [20]),
    ("HMR_FREE", "T8", "G", "A", 3),
    ("ALLOC", "T13"),
    ("MUL_SINGLE", "T1", "U3", 2, ["T13", 13]),
    ("BURST_D1", "T13", "A", {0: [14], 1: [15], 2: [17], 3: [21], 4: [29]}),
    ("MUL_SINGLE", "T13", "U3", 2, [25]),
    ("HMR_FREE", "T13", "T1", "U3", 2),
    ("HMR_FREE", "T1", "G", "A", 0),
    ("ALLOC", "T3"),
    ("MUL_SINGLE", "G", "U3", 0, ["T3", 3]),
    ("BURST_D1", "T3", "A", {0: [4], 1: [5], 2: [7], 3: [11], 4: [19]}),
    ("ALLOC", "T27"),
    ("MUL_SINGLE", "T3", "U3", 3, ["T27", 27]),
    ("MUL_SINGLE", "T27", "A", 2, [31]),
    ("HMR_FREE", "T27", "T3", "U3", 3),
    ("HMR_FREE", "T3", "G", "U3", 0),
    ("ALLOC", "T6"),
    ("MUL_SINGLE", "G", "U3", 1, ["T6", 6]),
    ("ALLOC", "T22"),
    ("MUL_SINGLE", "T6", "A", 4, ["T22", 22]),
    ("MUL_SINGLE", "T22", "A", 0, [23]),
    ("MUL_SINGLE", "T22", "A", 2, [26]),
    ("MUL_SINGLE", "T22", "U3", 1, [28]),
    ("HMR_FREE", "T22", "T6", "A", 4),
    ("MUL_SINGLE", "T6", "U3", 2, [18]),
    ("MUL_SINGLE", "T6", "U3", 3, [30]),
    ("HMR_FREE", "T6", "G", "U3", 1),
    ("FREE_U3",),
]


def verify_burst_plan_symbolic():
    live = {"G": 0}
    mult_exp = {"A": 1, "U3": 3}
    hits = []
    peak_words = 0
    t_cost = 0
    hmr_bits = 0
    for step in BURST_0_32_PLAN:
        op = step[0]
        if op == "ALLOC_U3":
            live["U3"] = 3
            t_cost += 42
            peak_words = max(peak_words, len(live) - 1)
        elif op == "FREE_U3":
            del live["U3"]
            hmr_bits += 12
        elif op == "ALLOC":
            name = step[1]
            assert name not in live
            live[name] = None
            peak_words = max(peak_words, len(live) - 1)
        elif op == "BURST_D1":
            _, src, mult, mapping = step
            assert src in live and live[src] is not None
            base_e = live[src]
            m_e = mult_exp[mult]
            t_cost += 144
            for b, dsts in mapping.items():
                exp_val = base_e + (m_e << b)
                for d in dsts:
                    if isinstance(d, str):
                        assert live[d] is None
                        live[d] = exp_val
                    else:
                        assert d == exp_val
                        hits.append(d)
        elif op == "MUL_SINGLE":
            _, src, mult, b, dsts = step
            assert src in live and live[src] is not None
            exp_val = live[src] + (mult_exp[mult] << b)
            t_cost += 42
            for d in dsts:
                if isinstance(d, str):
                    assert live[d] is None
                    live[d] = exp_val
                else:
                    assert d == exp_val
                    hits.append(d)
        elif op == "HMR_FREE":
            _, name, src, mult, b = step
            assert live[name] == live[src] + (mult_exp[mult] << b)
            del live[name]
            hmr_bits += 12
    assert list(live.keys()) == ["G"]
    assert sorted(hits) == list(range(1, 33))
    assert peak_words == 3 and t_cost == 1164 and hmr_bits == 96
    return dict(peak_scratch_qubits=peak_words * 12, T=t_cost, HMR=hmr_bits, exponents_covered=len(hits))


# ---------------------------------------------------------------------------
# 6. Full 840+37 Qubit Exact Bit-Parallel Quantum Circuit Simulator
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def const_mul_col_bits(c):
    """For constant c in GF(2^12), return tuple of 12 bit-lists: bit i of x contributes to bits[i] of c*x."""
    return tuple(tuple(bits(fmul(c, 1 << i))) for i in range(12))


class FullCircuit:
    """Exact bit-parallel simulator over 70 live words (840 qubits) + up to 37 spare qubits."""

    KINDS = {op: i for i, op in enumerate(("X", "CX", "CCX", "SWAP", "CSWAP", "HMR", "CZ_IF", "Z_IF"))}

    def __init__(self, planes, n_lanes, max_spare=37, hash_events=True):
        assert len(planes) == 70 and all(len(w) == 12 for w in planes)
        self.n = n_lanes
        self.one = (1 << n_lanes) - 1
        self.base_q = 840
        self.max_q = 840 + max_spare
        self.v = [int(b) for w in planes for b in w] + [0] * max_spare
        self.words = [list(range(12 * i, 12 * (i + 1))) for i in range(70)]
        self.free = list(reversed(range(840, self.max_q)))
        self.spare = set(self.free)
        self.peak = 840
        self.o = Counter()
        self.last = Counter()
        self.ledger = []
        self.pending = None
        self.hash_events = hash_events
        self.hash = hashlib.sha256()

    def _ev(self, op, i=0, j=0, k=0):
        self.o[op] += 1
        if self.hash_events:
            self.hash.update(bytes((self.KINDS[op], i & 0xFF, i >> 8, j & 0xFF, j >> 8, k & 0xFF, k >> 8)))

    def stage(self, tag):
        diff = self.o - self.last
        self.ledger.append(
            {
                "stage": tag,
                "T": diff["CCX"] + diff["CSWAP"],
                "CCX": diff["CCX"],
                "CSWAP": diff["CSWAP"],
                "HMR": diff["HMR"],
                "CX": diff["CX"],
                "peak_Q_so_far": self.peak,
            }
        )
        self.last = self.o.copy()

    def alloc(self, k=1):
        ids = [self.free.pop() for _ in range(k)]
        for i in ids:
            self.spare.remove(i)
            assert self.v[i] == 0
        self.peak = max(self.peak, self.max_q - len(self.free))
        return ids if k > 1 else ids[0]

    def release(self, x):
        assert self.v[x] == 0 and x >= 840 and x not in self.spare
        self.free.append(x)
        self.spare.add(x)

    def release_word(self, w):
        for x in reversed(w):
            self.release(x)

    def x(self, i):
        assert i not in self.spare
        self.v[i] ^= self.one
        self._ev("X", i)

    def cx(self, i, j):
        assert i != j and i not in self.spare and j not in self.spare
        self.v[j] ^= self.v[i]
        self._ev("CX", i, j)

    def ccx(self, i, j, k):
        assert i != j and i != k and j != k
        assert i not in self.spare and j not in self.spare and k not in self.spare
        self.v[k] ^= self.v[i] & self.v[j]
        self._ev("CCX", i, j, k)

    def swap(self, a, b, ctrl=None):
        for i, j in zip(a, b, strict=True):
            assert i != j and i not in self.spare and j not in self.spare
            if ctrl is None:
                self.v[i], self.v[j] = self.v[j], self.v[i]
                self._ev("SWAP", i, j)
            else:
                assert ctrl != i and ctrl != j and ctrl not in self.spare
                d = self.v[ctrl] & (self.v[i] ^ self.v[j])
                self.v[i] ^= d
                self.v[j] ^= d
                self._ev("CSWAP", ctrl, i, j)

    def measure(self, x):
        assert self.pending is None and x not in self.spare
        self.pending = self.v[x]
        self.v[x] = 0
        self._ev("HMR", x)
        self.release(x)

    def pay(self, a, b=None):
        assert self.pending is not None and a not in self.spare
        if b is None:
            self.pending ^= self.v[a]
            self._ev("Z_IF", a)
        else:
            assert b not in self.spare and a != b
            self.pending ^= self.v[a] & self.v[b]
            self._ev("CZ_IF", a, b)

    def finish_measure(self):
        assert self.pending == 0, "HMR phase coefficient failed on at least one lane"
        self.pending = None

    def remove_and(self, p, a, b):
        self.measure(p)
        self.pay(a, b)
        self.finish_measure()

    def linear(self, w, ops, reverse=False):
        for a, b in (reversed(ops) if reverse else ops):
            self.cx(w[a], w[b])

    def add(self, a, b, ctrl=None):
        for i, j in zip(a, b, strict=True):
            if ctrl is None:
                self.cx(i, j)
            else:
                self.ccx(ctrl, i, j)

    def add_scaled_const(self, src_word, c, dst_word):
        """dst_word ^= c * src_word (pure CX, 0 T)."""
        if c == 0:
            return
        if c == 1:
            self.add(src_word, dst_word)
            return
        cols = const_mul_col_bits(c)
        for i, out_bits in enumerate(cols):
            si = src_word[i]
            for j in out_bits:
                self.cx(si, dst_word[j])

    def zero_xor(self, w, target):
        for q in w:
            self.x(q)
        path = [w[0]]
        for q in w[1:-1]:
            z = self.alloc()
            self.ccx(path[-1], q, z)
            path.append(z)
        self.ccx(path[-1], w[-1], target)
        for i in range(len(path) - 1, 0, -1):
            self.remove_and(path[i], path[i - 1], w[i])
        for q in w:
            self.x(q)

    def product(self, a, i, b, j, target=None, erase=None, omit_a=0, omit_b=0):
        """Standard 42-CCX GF(2^12) product (with Frobenius twists i, j) or HMR erasure."""
        assert target is None or erase is None
        if target is None and erase is None:
            target = self.alloc(12)
        dest = target if erase is None else erase
        assert not (set(a) | set(b)).intersection(dest)
        same = a == b
        assert same or set(a).isdisjoint(b)
        for bit in (range(12) if erase is not None else (None,)):
            if bit is not None:
                self.measure(dest[bit])
            for form, d in SHEAR_TERMS:
                if bit is not None and not ((d >> bit) & 1):
                    continue
                l = twist(form, i, omit_a)
                r = twist(form, j, omit_b)
                if not l or not r:
                    continue
                p = (l & -l).bit_length() - 1
                prep = [(a[h], a[p]) for h in bits(l) if h != p]
                if same and ((r >> p) & 1):
                    r ^= l ^ (1 << p)
                repeat = same and (r == (1 << p))
                if not repeat:
                    q = next(h for h in bits(r) if not same or h != p)
                    prep.extend((b[h], b[q]) for h in bits(r) if h != q)
                if bit is None:
                    w = bits(d)
                    prep.extend((dest[w[0]], dest[h]) for h in w[1:])
                for x, y in prep:
                    self.cx(x, y)
                if bit is not None:
                    self.pay(a[p], None if repeat else b[q])
                elif repeat:
                    self.cx(a[p], dest[w[0]])
                else:
                    self.ccx(a[p], b[q], dest[w[0]])
                for x, y in reversed(prep):
                    self.cx(x, y)
            if bit is not None:
                self.finish_measure()
        return target

    def product_multi(self, a, i, b, j, dst_specs):
        """Exact 42-CCX product XORed simultaneously into multiple disjoint targets with constant weights.
        dst_specs: list of (target_word, gf_constant_c).
        """
        assert set(a).isdisjoint(b)
        for w_dst, _ in dst_specs:
            assert set(w_dst).isdisjoint(a) and set(w_dst).isdisjoint(b)
        for form, d in SHEAR_TERMS:
            l = twist(form, i, 0)
            r = twist(form, j, 0)
            if not l or not r:
                continue
            dst_qubits = []
            for w_dst, c in dst_specs:
                mc = fmul(c, d)
                for h in bits(mc):
                    dst_qubits.append(w_dst[h])
            if not dst_qubits:
                continue
            p = (l & -l).bit_length() - 1
            q = (r & -r).bit_length() - 1
            prep = [(a[h], a[p]) for h in bits(l) if h != p]
            prep.extend((b[h], b[q]) for h in bits(r) if h != q)
            piv_d = dst_qubits[0]
            prep.extend((piv_d, u) for u in dst_qubits[1:])
            for x, y in prep:
                self.cx(x, y)
            self.ccx(a[p], b[q], piv_d)
            for x, y in reversed(prep):
                self.cx(x, y)

    def burst_d1(self, src, mult, exp_to_dst_words):
        """Exact 144-CCX d=1 Galois burst: for each b, XOR src * mult^(2^b) into every word in exp_to_dst_words[b]."""
        assert set(src).isdisjoint(mult)
        for dsts in exp_to_dst_words.values():
            for w in dsts:
                assert set(w).isdisjoint(src) and set(w).isdisjoint(mult)
        for i in range(12):
            si = src[i]
            ai = 1 << i
            for j in range(12):
                mj = mult[j]
                dst_qubits = []
                for b, dst_words in exp_to_dst_words.items():
                    prod_val = fmul(ai, frob(1 << j, b))
                    for h in bits(prod_val):
                        for w in dst_words:
                            dst_qubits.append(w[h])
                if not dst_qubits:
                    continue
                piv = dst_qubits[0]
                for u in dst_qubits[1:]:
                    self.cx(piv, u)
                self.ccx(si, mj, piv)
                for u in reversed(dst_qubits[1:]):
                    self.cx(piv, u)

    def form(self, prog, w, k, erase=None):
        out = self.alloc(k) if erase is None else erase
        assert set(w).isdisjoint(out)
        for j in (range(k) if erase is not None else (None,)):
            if j is not None:
                self.measure(out[j])
            for a, b, c in prog:
                if j is not None and not ((c >> j) & 1):
                    continue
                l, r, prep = _form_pivots(a, b)
                for x, y in prep:
                    self.cx(w[x], w[y])
                if j is None:
                    d = bits(c)
                    for i in d[1:]:
                        self.cx(out[d[0]], out[i])
                    if r is None:
                        self.cx(w[l], out[d[0]])
                    else:
                        self.ccx(w[l], w[r], out[d[0]])
                    for i in d[1:]:
                        self.cx(out[d[0]], out[i])
                else:
                    self.pay(w[l], None if r is None else w[r])
                for x, y in reversed(prep):
                    self.cx(w[x], w[y])
            if j is not None:
                self.finish_measure()
        return out

    def scale(self, d, targets, divide, ctrl=None):
        """Retained-norm in-place multiplication/division (75 + 42*len(targets) T, 36 spare qubits)."""
        n = self.form(TOWER_N, d, 6)

        def low():
            t = self.form(TOWER_T, n, 3)
            return t, self.form(TOWER_Z, t, 3)

        def undo(t, z):
            self.form(TOWER_Z, t, 3, z)
            self.form(TOWER_T, n, 3, t)

        t, z = low()
        w = self.form(TOWER_W, n + z, 6)
        undo(t, z)
        h = self.form(TOWER_H, d + w, 12)
        zmask = self.one if ctrl is None else self.v[ctrl]
        for j in d:
            zmask &= self.one ^ self.v[j]
        for v in targets:
            assert all(not (self.v[j] & zmask) for j in v), "Zero-divisor precondition violated"
            first = h if divide else d
            temp = self.product(first, 0, v, 0)
            self.swap(v, temp, ctrl)
            if ctrl is not None:
                self.swap(d, h, ctrl)
            payer = first if ctrl is not None else (d if divide else h)
            self.product(payer, 0, v, 0, erase=temp)
            if ctrl is not None:
                self.swap(d, h, ctrl)
        self.form(TOWER_H, d + w, 12, h)
        t, z = low()
        self.form(TOWER_W, n + z, 6, w)
        undo(t, z)
        self.form(TOWER_N, d, 6, n)

    # --- E2 primitive operating on 4 live words (M0, M1, M2, M3) ---
    def _e2_choose(self, y, u, t, f):
        c = self.product(y, 0, u, 0, omit_a=1)
        self.add(t, c)
        for i in u:
            self.x(i)
        E = [None] * 12
        E[11] = u[11]
        for j in range(10, -1, -1):
            E[j] = self.alloc()
            self.ccx(E[j + 1], u[j], E[j])
        self.x(f)
        self.ccx(E[0], f, y[0])
        self.x(f)
        for j in range(11):
            self.cx(E[j + 1], E[j])
            self.ccx(E[j], c[j], y[0])
            self.cx(E[j + 1], E[j])
        self.x(E[11])
        self.ccx(E[11], c[11], y[0])
        self.x(E[11])
        for j in range(11):
            self.remove_and(E[j], E[j + 1], u[j])
        for i in u:
            self.x(i)
        self.add(t, c)
        self.product(y, 0, u, 0, erase=c, omit_a=1)

    def _e2_translate(self, b, t):
        f = self.alloc()
        self.zero_xor(b, f)
        self.x(f)
        self.add(t, b, f)
        self.x(f)
        self.zero_xor(b, f)
        self.release(f)

    def _e2_difference(self, R, S, f, reverse):
        self.x(f)
        if not reverse:
            self.scale(R, [S], True, ctrl=f)
        self.x(f)
        if not reverse:
            self.swap(R, S, f)
        self.linear(S, SQ_OPS)
        if not reverse:
            self.add(S, R, f)
        self.scale(S, [R], not reverse)
        if reverse:
            self.add(S, R, f)
        self.linear(S, SQ_OPS, True)
        if reverse:
            self.swap(R, S, f)
            self.x(f)
            self.scale(R, [S], False, ctrl=f)
            self.x(f)

    def _e2_affine(self, d, t, R, S, reverse):
        if not reverse:
            self.scale(d, [t, R, S], True)
            self.product(t, 0, R, 0, target=S)
        self.linear(t, SQ_OPS)
        self.add(t, R)
        self.linear(t, SQ_OPS, True)
        if reverse:
            self.product(t, 0, R, 0, target=S)
            self.scale(d, [t, R, S], False)

    def _e2_pair(self, d, t, y, u, f, reverse):
        if reverse:
            self.swap(y, u)
            self.scale(d, [t, y], True)
            self.x(y[0])
            self.cx(f, y[0])
            self.scale(u, [y], False, ctrl=f)
            self._e2_translate(u, t)
            self.scale(y, [u], True)
        else:
            self.scale(y, [u], False)
            self._e2_translate(u, t)
            self.scale(u, [y], True, ctrl=f)
            self.x(y[0])
            self.cx(f, y[0])
            self.scale(d, [t, y], False)
            self.swap(y, u)

    def run_e2(self, w0, w1, w2, w3, reverse=False):
        """In-place E2 on 4 words (M0,M1,M2,M3) <-> (M0,M1,a,u_tilde). 1,112 T, peak +37."""
        d, t, R, S = w0, w1, w2, w3
        f = self.alloc()
        self.zero_xor(d, f)
        self.swap(d, t, f)
        if not reverse:
            self._e2_affine(d, t, R, S, False)
            self._e2_difference(R, S, f, False)
            self.linear(R, AS_OPS, True)
            assert self.v[R[0]] == 0
            self._e2_choose(R, S, t, f)
            self._e2_pair(d, t, R, S, f, False)
        else:
            self._e2_pair(d, t, R, S, f, True)
            self._e2_choose(R, S, t, f)
            assert self.v[R[0]] == 0
            self.linear(R, AS_OPS)
            self._e2_difference(R, S, f, True)
            self._e2_affine(d, t, R, S, True)
        self.swap(d, t, f)
        self.zero_xor(d, f)
        self.release(f)

    # --- Stage 1: Tellegen-Lagrange Simultaneous Dual Functional ---
    def run_tellegen_lagrange(self, plan, reverse=False, zero_ancilla=False):
        """Apply Tellegen-Lagrange in place over S[33..36] (or S[33..34]).
        When zero_ancilla=False, caches A_k, B_k in 2 clean words (Q=864, 0 HMR, low CX).
        When zero_ancilla=True, uses pivot conjugation directly on R[0..32] and S[0..35] (Q=840, 0 HMR).
        """
        seq = list(reversed(plan)) if reverse else plan
        if not zero_ancilla:
            tmp_a = self.alloc(12)
            tmp_b = self.alloc(12)
            for r_vec, s_vec, dst in seq:
                for w_idx, c in r_vec:
                    self.add_scaled_const(self.words[37 + w_idx], c, tmp_a)
                for w_idx, c in s_vec:
                    self.add_scaled_const(self.words[w_idx], c, tmp_b)
                dst_specs = [(self.words[w_idx], c) for w_idx, c in dst]
                self.product_multi(tmp_a, 0, tmp_b, 0, dst_specs)
                for w_idx, c in reversed(s_vec):
                    self.add_scaled_const(self.words[w_idx], c, tmp_b)
                for w_idx, c in reversed(r_vec):
                    self.add_scaled_const(self.words[37 + w_idx], c, tmp_a)
            self.release_word(tmp_b)
            self.release_word(tmp_a)
        else:
            for r_vec, s_vec, dst in seq:
                # Build the exact 12 linear forms on R-qubits and S-qubits directly, no scratch wires.
                # For each of the 42 SHEAR_TERMS, form f·A_k and f·B_k by pivot CX directly on R and S.
                for form, d in SHEAR_TERMS:
                    dst_qubits = []
                    for w_idx, c in dst:
                        mc = fmul(c, d)
                        for h in bits(mc):
                            dst_qubits.append(self.words[w_idx][h])
                    if not dst_qubits:
                        continue
                    # Bits of A_k contributing to (form · A_k):
                    qa = []
                    for w_idx, c in r_vec:
                        w = self.words[37 + w_idx]
                        for bi in range(12):
                            if (fmul(c, 1 << bi) & form).bit_count() & 1:
                                qa.append(w[bi])
                    qb = []
                    for w_idx, c in s_vec:
                        w = self.words[w_idx]
                        for bi in range(12):
                            if (fmul(c, 1 << bi) & form).bit_count() & 1:
                                qb.append(w[bi])
                    if not qa or not qb:
                        continue
                    pa, pb, pd = qa[0], qb[0], dst_qubits[0]
                    assert pa not in qb and pb not in qa
                    prep = [(u, pa) for u in qa[1:]] + [(u, pb) for u in qb[1:]] + [(pd, u) for u in dst_qubits[1:]]
                    for x, y in prep:
                        self.cx(x, y)
                    self.ccx(pa, pb, pd)
                    for x, y in reversed(prep):
                        self.cx(x, y)

    # --- Stage 3: Chained Dual-Ruffini Evaluation & Unscaling on R[0..32] ---
    def run_dual_ruffini_unscale(self, w_b, w_v, w_a, w_u, divide=True):
        """In-place evaluation of R(a) and R(b) via R(X)=(X+a)Q_a(X)+R(a), Q_a(X)=(X+b)T(X)+Q_a(b),
        R(b)=R(a)+(a+b)Q_a(b). Divides (or multiplies in reverse) w_u by R(a) and w_v by R(b),
        leaving R[0..32] bit-exact restored. 128 mul12 + 2 Retain.scale = 5,610 T, Q=876.
        """
        R = [self.words[37 + j] for j in range(33)]
        # Forward Ruffini on R by (X + a): 32 mul12 -> R[0] = R(a), R[1..32] = Q_a(X)
        self.add(w_a, R[32])
        for j in range(31, -1, -1):
            self.product(w_a, 0, R[j + 1], 0, target=R[j])
        # Scale w_u by R(a) in place (117 T, Q=876)
        self.scale(R[0], [w_u], divide=divide)
        # Forward Ruffini on Q_a (R[1..32]) by (X + b): 31 mul12 -> R[1] = Q_a(b)
        self.add(w_b, R[32])
        for j in range(31, 0, -1):
            self.product(w_b, 0, R[j + 1], 0, target=R[j])
        # R[0] ^= (a + b) * R[1] -> R[0] = R(b) (1 mul12, 0 ancillas)
        self.add(w_b, w_a)
        self.product(w_a, 0, R[1], 0, target=R[0])
        self.add(w_b, w_a)
        # Scale w_v by R(b) in place (117 T, Q=876)
        self.scale(R[0], [w_v], divide=divide)
        # Exact undo of Ruffini (64 mul12) -> restores R[0..32]
        self.add(w_b, w_a)
        self.product(w_a, 0, R[1], 0, target=R[0])
        self.add(w_b, w_a)
        for j in range(1, 32):
            self.product(w_b, 0, R[j + 1], 0, target=R[j])
        self.add(w_b, R[32])
        for j in range(0, 32):
            self.product(w_a, 0, R[j + 1], 0, target=R[j])
        self.add(w_a, R[32])

    # --- Stage 4: Half-Length (0..32) Fused Galois-Burst Moment Update ---
    def run_moment_update_33(self, w_x, w_g):
        """XOR g * x^j into S[j] for j = 0..32 (1,164 T, 96 HMR, peak +36 => Q=876)."""
        self.add(w_g, self.words[0])
        env = {"G": w_g, "A": w_x}
        for step in BURST_0_32_PLAN:
            op = step[0]
            if op == "ALLOC_U3":
                env["U3"] = self.product(w_x, 0, w_x, 1)
            elif op == "FREE_U3":
                self.product(w_x, 0, w_x, 1, erase=env.pop("U3"))
            elif op == "ALLOC":
                env[step[1]] = self.alloc(12)
            elif op == "BURST_D1":
                _, src, mult, mapping = step
                exp_map = {
                    b: [env[d] if isinstance(d, str) else self.words[d] for d in dsts]
                    for b, dsts in mapping.items()
                }
                self.burst_d1(env[src], env[mult], exp_map)
            elif op == "MUL_SINGLE":
                _, src, mult, b, dsts = step
                dst_specs = [(env[d] if isinstance(d, str) else self.words[d], 1) for d in dsts]
                self.product_multi(env[src], 0, env[mult], b, dst_specs)
            elif op == "HMR_FREE":
                _, name, src, mult, b = step
                self.product(env[src], 0, env[mult], b, erase=env.pop(name))

    # --- Full Protocol 1: CRJP-R (selector provides ONLY R(X); 10,805 T, Q=877) ---
    def run_crjp_r(self, plan_4, reverse=False):
        w33, w34, w35, w36 = self.words[33], self.words[34], self.words[35], self.words[36]
        if not reverse:
            self.run_tellegen_lagrange(plan_4, reverse=False)
            self.stage("S1_tellegen_lagrange_4")
            self.run_e2(w33, w34, w35, w36, reverse=False)
            self.add(w36, w33)
            self.product(w35, 0, w36, 0, target=w34)
            self.scale(w33, [w34], divide=True)
            self.swap(w33, w34)
            self.stage("S2_e2_e1_joint_roots_weights")
            self.run_dual_ruffini_unscale(w33, w34, w35, w36, divide=True)
            self.stage("S3_dual_ruffini_unscale")
            self.run_moment_update_33(w35, w36)
            self.run_moment_update_33(w33, w34)
            self.stage("S4_moment_update_33x2")
        else:
            self.run_moment_update_33(w33, w34)
            self.run_moment_update_33(w35, w36)
            self.stage("S4_inv_moment_update_33x2")
            self.run_dual_ruffini_unscale(w33, w34, w35, w36, divide=False)
            self.stage("S3_inv_dual_ruffini_rescale")
            self.swap(w33, w34)
            self.scale(w33, [w34], divide=False)
            self.product(w35, 0, w36, 0, target=w34)
            self.add(w36, w33)
            self.run_e2(w33, w34, w35, w36, reverse=True)
            self.stage("S2_inv_e2_e1")
            self.run_tellegen_lagrange(plan_4, reverse=True)
            self.stage("S1_inv_tellegen_lagrange_4")

    # --- Full Protocol 2: CRJP-ab (selector provides R(X), a, b in 840 q; 9,525 T, Q=876) ---
    def run_crjp_ab(self, plan_2, reverse=False):
        w33, w34, w35, w36 = self.words[33], self.words[34], self.words[35], self.words[36]
        if not reverse:
            # Entry: [S0..S32, S33, S34, a, b, R0..R32]
            self.run_tellegen_lagrange(plan_2, reverse=False)
            self.stage("S1_tellegen_lagrange_2")
            # Now w33=M0, w34=M1, w35=a, w36=b
            self.product(w35, 0, w33, 0, target=w34)  # w34 = M1 + a*M0 = s * v_tilde
            self.add(w36, w35)                        # w35 = a + b = s
            self.scale(w35, [w34], divide=True)       # w34 = v_tilde
            self.add(w36, w35)                        # w35 = a
            self.add(w34, w33)                        # w33 = M0 + v_tilde = u_tilde
            self.swap(w33, w36)                       # [b, v_tilde, a, u_tilde]
            self.stage("S2_joint_weight_split")
            self.run_dual_ruffini_unscale(w33, w34, w35, w36, divide=True)
            self.stage("S3_dual_ruffini_unscale")
            self.run_moment_update_33(w35, w36)
            self.run_moment_update_33(w33, w34)
            self.stage("S4_moment_update_33x2")
        else:
            self.run_moment_update_33(w33, w34)
            self.run_moment_update_33(w35, w36)
            self.stage("S4_inv_moment_update_33x2")
            self.run_dual_ruffini_unscale(w33, w34, w35, w36, divide=False)
            self.stage("S3_inv_dual_ruffini_rescale")
            self.swap(w33, w36)                       # [u_tilde, v_tilde, a, b]
            self.add(w34, w33)                        # w33 = M0
            self.add(w36, w35)                        # w35 = s
            self.scale(w35, [w34], divide=False)      # w34 = s * v_tilde
            self.add(w36, w35)                        # w35 = a
            self.product(w35, 0, w33, 0, target=w34)  # w34 = M1
            self.stage("S2_inv_joint_weight_split")
            self.run_tellegen_lagrange(plan_2, reverse=True)
            self.stage("S1_inv_tellegen_lagrange_2")

    def export_planes(self):
        assert self.spare == set(range(840, self.max_q)) and self.pending is None
        assert all(self.v[i] == 0 for i in self.spare)
        return [[self.v[q] for q in w] for w in self.words]

    def summary(self):
        assert self.spare == set(range(840, self.max_q)) and self.pending is None
        assert all(self.v[i] == 0 for i in self.spare)
        total_t = self.o["CCX"] + self.o["CSWAP"]
        assert sum(s["T"] for s in self.ledger) == total_t
        return {
            "T": total_t,
            "Q": self.peak,
            "ops": dict(self.o),
            "stages": self.ledger,
            "HMR_unpaid": 0,
            "ledger_sha256": self.hash.hexdigest() if self.hash_events else None,
        }


# ---------------------------------------------------------------------------
# 7. Suite 1: Selector Lower Bounds & Minimal Annihilator Characterization
# ---------------------------------------------------------------------------
def suite1_selector_bounds():
    # Exact integer counting bounds (zero float rounding).
    total_35 = comb(M_FIELD, 35)
    total_33 = comb(M_FIELD, 33)
    cover_rem_max = comb(69, 33)
    # Ordered supports a < b < min(U_rem), U_rem subset of Z(P) with |Z(P)| <= 69:
    # Maximized by placing all 69 roots at the largest positions 4027..4095.
    # For the i-th smallest element of Z(P) (1-indexed, value = 4026+i) being min(U_rem),
    # there are comb(4026+i-1, 2) choices for {a, b} < 4026+i and comb(69-i, 32) choices for U_rem\{min}.
    cover_ordered_max = sum(comb(4026 + i - 1, 2) * comb(69 - i, 32) for i in range(1, 69 - 32 + 1))

    def ceil_log2_ratio(num, den):
        q = (num + den - 1) // den
        b = (q - 1).bit_length()
        assert (den << (b - 1)) < num <= (den << b)
        return b

    b_ordered = ceil_log2_ratio(total_35, cover_ordered_max)
    b_rem = ceil_log2_ratio(total_33, cover_rem_max)
    b_entropy_R = (total_33 - 1).bit_length()
    assert b_ordered == 199 and b_rem == 208 and b_entropy_R == 274

    # Verify F2-nullspace dimension of linear functionals l(S)=sum_{j=0}^{69} Tr(alpha_j S_j)
    # invariant under (g_3..g_35) in (F^*)^33: exact dimension must be 37 * 12 = 444 out of 840,
    # and every basis vector's dual polynomial P(X) must be divisible by R(X).
    rng = random.Random(0xC03A11)
    nullspace_checks = []
    for label, xs in [
        ("random_k35", sorted(rng.sample(range(1, Q_FIELD), 35))),
        ("consecutive_1_35", list(range(1, 36))),
    ]:
        rem = xs[2:]
        R = p_from_roots(rem)
        # Build 396 x 840 binary constraint matrix: for each x in rem (33) and each bit b (12),
        # Tr(g * P(x)) = 0 for all g <=> P(x) = 0 <=> all 12 bits of sum_j alpha_j x^j are 0.
        # Compute rank over F2 using Python int row reduction.
        rows = []
        for x in rem:
            xpow = [fpow(x, j) for j in range(70)]
            for out_bit in range(12):
                row_mask = 0
                for j in range(70):
                    xj = xpow[j]
                    for in_bit in range(12):
                        if (fmul(1 << in_bit, xj) >> out_bit) & 1:
                            row_mask |= 1 << (12 * j + in_bit)
                rows.append(row_mask)
        # Row echelon to find exact F2 rank.
        pivots = {}
        for r in rows:
            while r:
                lb = (r & -r).bit_length() - 1
                if lb in pivots:
                    r ^= pivots[lb]
                else:
                    pivots[lb] = r
                    break
        rank = len(pivots)
        null_dim = 840 - rank
        assert rank == 33 * 12 == 396 and null_dim == 37 * 12 == 444
        # Verify that the 37*12 shift-multiples {c * X^t * R(X) : t=0..36, c=2^b} lie in the nullspace.
        for t in range(37):
            for b in range(12):
                poly = [0] * t + [fmul(1 << b, coeff) for coeff in R]
                assert all(p_eval(poly, x) == 0 for x in rem)
        nullspace_checks.append({"case": label, "rank_F2": rank, "null_dim_F2": null_dim, "deg_R": len(R) - 1})

    # Verify generalized m-node lossless 840-qubit state (S_0..S_{34+m}, R^(35-m)) for m=0,1,2,3 across k=0..35.
    gen_m_checks = 0
    for m in (0, 1, 2, 3):
        for k in (0, 1, 32, 33, 34, 35):
            xs = sorted(rng.sample(range(1, Q_FIELD), k))
            gs = [rng.randrange(1, Q_FIELD) for _ in range(k)]
            padded_x = [0] * (35 - k) + xs
            padded_g = [0] * (35 - k) + gs
            S = [0] * 70
            for x, g in zip(xs, gs):
                cur = g
                for j in range(70):
                    S[j] ^= cur
                    cur = fmul(cur, x)
            R_rem = p_from_roots(padded_x[m:])  # monic degree 35-m
            assert len(R_rem) == 36 - m and R_rem[-1] == 1
            # Reconstruct S_{35+m..69} from (S_{0..34+m}, R_rem) via M_t = L_S(X^t R_rem)
            # Check M_t matches the m extracted nodes with weights g_i * R_rem(x_i)
            for t in range(2 * m):
                mt = 0
                for j, rj in enumerate(R_rem):
                    mt ^= fmul(rj, S[j + t])
                ref = 0
                for x, g in zip(padded_x[:m], padded_g[:m]):
                    if x:
                        ref ^= fmul(fmul(g, p_eval(R_rem, x)), fpow(x, t))
                assert mt == ref
            gen_m_checks += 1

    return {
        "B_ordered_min_bits": b_ordered,
        "B_unconstrained_rem_min_bits": b_rem,
        "B_entropy_R_bits": b_entropy_R,
        "R_polynomial_bits": 33 * 12,
        "D_polynomial_bits": 35 * 12,
        "nullspace_checks": nullspace_checks,
        "generalized_m_node_checks": gen_m_checks,
    }


# ---------------------------------------------------------------------------
# 8. Suite 2: Low-Rank Hankel/Woodbury, Deflated Cauchy-Stieltjes, Idempotent H(X)
# ---------------------------------------------------------------------------
def make_singular_hankel(k):
    xs = list(range(1, k + 1))
    D_true = p_from_roots(xs)
    Dp = p_deriv(D_true)
    gs = []
    for x in xs:
        dpx = p_eval(Dp, x)
        assert dpx != 0
        e = finv(fmul(x, dpx))
        g = fmul(x, e)
        assert g == finv(dpx)
        gs.append(g)
    return xs, gs


def compute_moments_list(xs, gs, length=70):
    S = [0] * length
    for x, g in zip(xs, gs):
        cur = g
        for j in range(length):
            S[j] ^= cur
            cur = fmul(cur, x)
    return S


def suite2_lowrank_and_idempotent():
    rng = random.Random(0xC03B22)
    # 1) Christoffel & Bezoutian at k=35 + Woodbury rank-1 downdate singularity
    xs35 = sorted(rng.sample(range(1, Q_FIELD), 35))
    gs35 = [rng.randrange(1, Q_FIELD) for _ in range(35)]
    S35 = compute_moments_list(xs35, gs35, 70)
    H35 = hankel(S35, 35)
    det35, H35_inv = gf_det_and_inv(H35)
    assert det35 != 0
    a, b = xs35[0], xs35[1]
    u, v = gs35[0], gs35[1]
    va = [fpow(a, j) for j in range(35)]
    vb = [fpow(b, j) for j in range(35)]

    def quad(M, w1, w2):
        acc = 0
        for i in range(len(w1)):
            row_sum = 0
            for j in range(len(w2)):
                row_sum ^= fmul(M[i][j], w2[j])
            acc ^= fmul(w1[i], row_sum)
        return acc

    q_aa = quad(H35_inv, va, va)
    q_bb = quad(H35_inv, vb, vb)
    q_ab = quad(H35_inv, va, vb)
    assert q_aa == finv(u) and q_bb == finv(v) and q_ab == 0
    woodbury_denom = 1 ^ fmul(u, q_aa)
    assert woodbury_denom == 0  # Rank-1 downdate denominator identically zero!

    # Check Bezoutian B(D, M) == H35^{-1} where M = N^{-1} mod D
    D35 = p_from_roots(xs35)
    N35 = []
    for x, g in zip(xs35, gs35):
        q_x, _ = p_divmod(D35, [x, 1])
        N35 = p_add(N35, [fmul(g, c) for c in q_x])
    g_dn, _, M35 = p_gcd_ext(D35, N35)
    assert g_dn == [1]
    # Bezoutian polynomial (D(X)M(Y) + M(X)D(Y))/(X+Y)
    M35_pad = M35 + [0] * (36 - len(M35))
    bez = [[0] * 35 for _ in range(35)]
    # Evaluate B(D, M) via polynomial division in Y for each power of X:
    for i in range(35):
        for j in range(35):
            # Coefficient of X^i Y^j in (D(X)M(Y) + M(X)D(Y))/(X+Y) = sum_{t=0}^{min(i,j)} ...
            # Use standard formula: B_{i,j} = sum_{p=0}^{min(i, 34-j)} (D_{i-p} M_{j+1+p} + M_{i-p} D_{j+1+p})
            # Wait: check with (D(X)M(Y)+M(X)D(Y)) = (X+Y) * sum B_{i,j} X^i Y^j.
            val = 0
            for k in range(max(0, i + j + 1 - 35), min(i, 35) + 1):
                l = i + j + 1 - k
                if 0 <= l <= 35:
                    val ^= fmul(D35[k], M35_pad[l]) ^ fmul(M35_pad[k], D35[l])
            bez[i][j] = val
    assert bez == H35_inv

    # 2) k=34 singularity of H35 and Bezoutian padding failure gcd(D, N) = X
    xs34 = sorted(rng.sample(range(1, Q_FIELD), 34))
    gs34 = [rng.randrange(1, Q_FIELD) for _ in range(34)]
    S34 = compute_moments_list(xs34, gs34, 70)
    det35_at_k34, _ = gf_det_and_inv(hankel(S34, 35))
    assert det35_at_k34 == 0
    D34_pad = p_from_roots([0] + xs34)
    N34_pad = []
    for x, g in zip(xs34, gs34):
        q_x, _ = p_divmod(D34_pad, [x, 1])
        N34_pad = p_add(N34_pad, [fmul(g, c) for c in q_x])
    g_pad, _, _ = p_gcd_ext(D34_pad, N34_pad)
    assert g_pad == [0, 1]  # gcd(D, N) = X => N not invertible mod D!

    # 3) Singular Hankel family: 34 consecutive leading minors zero at k=35,
    #    yet deflated Cauchy-Stieltjes AND shifted determinants det H35(S), det H34(T), det H33(W) ALL nonzero!
    xs_sh, gs_sh = make_singular_hankel(35)
    S_sh = compute_moments_list(xs_sh, gs_sh, 70)
    assert S_sh[:34] == [0] * 34 and S_sh[34] == 1
    leading_zeros_k35 = 0
    for m in range(1, 35):
        dm, _ = gf_det_and_inv(hankel(S_sh, m))
        assert dm == 0
        leading_zeros_k35 += 1
    det_S_sh, _ = gf_det_and_inv(hankel(S_sh, 35))
    a_sh, b_sh = xs_sh[0], xs_sh[1]
    u_sh, v_sh = gs_sh[0], gs_sh[1]
    T_sh = [S_sh[j + 1] ^ fmul(a_sh, S_sh[j]) for j in range(69)]
    W_sh = [T_sh[j + 1] ^ fmul(b_sh, T_sh[j]) for j in range(68)]
    det_T_sh, _ = gf_det_and_inv(hankel(T_sh, 34))
    det_W_sh, _ = gf_det_and_inv(hankel(W_sh, 33))
    D_sh = p_from_roots(xs_sh)
    Dp_sh = p_deriv(D_sh)
    dpa, dpb = p_eval(Dp_sh, a_sh), p_eval(Dp_sh, b_sh)
    assert det_S_sh != 0 and det_T_sh != 0 and det_W_sh != 0
    assert det_S_sh == fmul(fmul(u_sh, dpa), det_T_sh)
    assert det_S_sh == fmul(fmul(fmul(u_sh, v_sh), fmul(dpa, dpb)), det_W_sh)
    # Deflated Cauchy-Stieltjes F_W(a), F_W(b)
    Fw_a = 0
    Fw_b = 0
    for x, g in zip(xs_sh[2:], gs_sh[2:]):
        w_x = fmul(g, fmul(x ^ a_sh, x ^ b_sh))
        Fw_a ^= fmul(w_x, finv(a_sh ^ x))
        Fw_b ^= fmul(w_x, finv(b_sh ^ x))
    assert fmul(S_sh[1] ^ fmul(b_sh, S_sh[0]) ^ Fw_a, finv(a_sh ^ b_sh)) == u_sh
    assert fmul(S_sh[1] ^ fmul(a_sh, S_sh[0]) ^ Fw_b, finv(a_sh ^ b_sh)) == v_sh

    # Also check singular Hankel at k=34: det H35(S)=0, det H34(T)!=0, det H33(W)!=0
    xs_sh34, gs_sh34 = make_singular_hankel(34)
    S_sh34 = compute_moments_list(xs_sh34, gs_sh34, 70)
    b34, v34 = xs_sh34[0], gs_sh34[0]
    T_sh34 = S_sh34[1:]  # a = 0
    W_sh34 = [T_sh34[j + 1] ^ fmul(b34, T_sh34[j]) for j in range(68)]
    det_S34, _ = gf_det_and_inv(hankel(S_sh34, 35))
    det_T34, _ = gf_det_and_inv(hankel(T_sh34, 34))
    det_W34, _ = gf_det_and_inv(hankel(W_sh34, 33))
    R_sh34 = p_from_roots(xs_sh34[1:])
    assert det_S34 == 0 and det_T34 != 0 and det_W34 != 0
    assert det_T34 == fmul(fmul(v34, fmul(b34, p_eval(R_sh34, b34))), det_W34)

    # 4) Two-node CRT idempotent H(X): verify K_t = u a^t + v b^t AND explicit obstructions
    R35 = p_from_roots(xs35[2:])
    Q35 = p_from_roots([a, b])
    g_qr, invR, _ = p_gcd_ext(R35, Q35)
    assert g_qr == [1]
    _, A_lin = p_divmod(invR, Q35)
    H_idem = p_mul(A_lin, R35)
    assert len(H_idem) <= 35  # deg <= 34 (35 words)
    for t in range(4):
        kt = sum((fmul(H_idem[j], S35[j + t]) for j in range(len(H_idem))), 0)
        # XOR sum in GF(2^12):
        kt = 0
        for j, hj in enumerate(H_idem):
            kt ^= fmul(hj, S35[j + t])
        ref = fmul(u, fpow(a, t)) ^ fmul(v, fpow(b, t))
        assert kt == ref
    # Obstruction witness: two distinct k=33 supports both yield H(X)=0 (non-injective!)
    # Plus witness where R(a) == R(b) => deg(H) drops to 33 (alpha_1 = 0).
    # Find explicit R(a) == R(b) witness over GF(2^12) with 0 < a < b < min(rem_base):
    R_eq_witness = None
    rem_base = list(range(3000, 3033))
    R_base = p_from_roots(rem_base)
    seen_val = {}
    for cand in range(1, 3000):
        val = p_eval(R_base, cand)
        if val in seen_val:
            R_eq_witness = (seen_val[val], cand, val)
            break
        seen_val[val] = cand
    assert R_eq_witness is not None
    a_eq, b_eq, rval_eq = R_eq_witness
    Q_eq = p_from_roots([a_eq, b_eq])
    _, invR_eq, _ = p_gcd_ext(R_base, Q_eq)
    _, A_eq = p_divmod(invR_eq, Q_eq)
    assert len(A_eq) == 1 and A_eq[0] == finv(rval_eq)  # alpha_1 == 0 => deg(H) == 33!

    return {
        "christoffel_and_bezoutian_k35_verified": True,
        "woodbury_rank1_downdate_denom_at_k35": woodbury_denom,
        "k34_H35_det": det35_at_k34,
        "k34_gcd_D_N": g_pad,
        "singular_hankel_k35_leading_zero_minors": leading_zeros_k35,
        "singular_hankel_k35_shifted_dets_nonzero": True,
        "singular_hankel_k34_shifted_dets_nonzero": True,
        "idempotent_H_deg_max": 34,
        "idempotent_H_words_plus_S0_37": 35 + 38,
        "idempotent_H_qubits_minimum": (35 + 38) * 12,
        "idempotent_deg_drop_witness": {"a": a_eq, "b": b_eq, "R_val": rval_eq},
    }


# ---------------------------------------------------------------------------
# 9. Suite 3: Physical Lowering Checks (Q=840 vs Q=864 TL, 0..32 Burst, Tower)
# ---------------------------------------------------------------------------
def pack_words(arr_n_x_70):
    """Pack uint16 array of shape (N, 70) into 70 words of 12 bit-plane ints."""
    out = []
    for col in range(70):
        v = arr_n_x_70[:, col]
        out.append([int.from_bytes(np.packbits((v >> b) & 1, bitorder="little"), "little") for b in range(12)])
    return out


def unpack_words(planes, n):
    out = np.zeros((n, 70), dtype=np.uint16)
    for col in range(70):
        acc = np.zeros(n, dtype=np.uint16)
        nbytes = (n + 7) // 8
        for b in range(12):
            raw = np.frombuffer(planes[col][b].to_bytes(nbytes, "little"), dtype=np.uint8)
            bits_arr = np.unpackbits(raw, bitorder="little")[:n]
            acc |= bits_arr.astype(np.uint16) << b
        out[:, col] = acc
    return out


def suite3_physical_primitives(plan_4, plan_2):
    tower_counts = verify_tower()
    burst_sym = verify_burst_plan_symbolic()

    # Verify Tellegen-Lagrange 4-word (38 mul12) and 2-word (34 mul12) on 256 random dirty states:
    # Check BOTH Q=864 (cached) and Q=840 (zero-ancilla) lowerings match direct reference bit-for-bit!
    rng = np.random.default_rng(0xC03C33)
    n_test = 256
    state = rng.integers(0, Q_FIELD, size=(n_test, 70), dtype=np.uint16)
    planes = pack_words(state)

    # Reference for 4-word: M_t = S_{33+t} ^ sum_{j=0}^{32} r_j S_{j+t}
    ref4 = state.copy()
    for t in range(4):
        acc = state[:, 33 + t].copy()
        for j in range(33):
            acc ^= vmul_np(state[:, 37 + j], state[:, j + t])
        ref4[:, 33 + t] = acc
    ref2 = state.copy()
    for t in range(2):
        acc = state[:, 33 + t].copy()
        for j in range(33):
            acc ^= vmul_np(state[:, 37 + j], state[:, j + t])
        ref2[:, 33 + t] = acc

    # Test Q=864 cached vs Q=840 zero-ancilla on 4-word plan
    c_cached = FullCircuit(planes, n_test, max_spare=24, hash_events=False)
    c_cached.run_tellegen_lagrange(plan_4, reverse=False, zero_ancilla=False)
    c_cached.stage("TL4_cached")
    out_cached = unpack_words(c_cached.export_planes(), n_test)
    assert np.array_equal(out_cached, ref4)
    res_cached = c_cached.summary()
    assert res_cached["T"] == 38 * 42 == 1596 and res_cached["Q"] == 864 and res_cached["ops"].get("HMR", 0) == 0

    c_zero = FullCircuit(planes, n_test, max_spare=0, hash_events=False)
    c_zero.run_tellegen_lagrange(plan_4, reverse=False, zero_ancilla=True)
    c_zero.stage("TL4_zero_ancilla")
    out_zero = unpack_words(c_zero.export_planes(), n_test)
    assert np.array_equal(out_zero, ref4)
    res_zero = c_zero.summary()
    assert res_zero["T"] == 38 * 42 == 1596 and res_zero["Q"] == 840 and res_zero["ops"].get("HMR", 0) == 0

    # Test 2-word plan Q=840 zero-ancilla and reverse
    c_z2 = FullCircuit(planes, n_test, max_spare=0, hash_events=False)
    c_z2.run_tellegen_lagrange(plan_2, reverse=False, zero_ancilla=True)
    c_z2.stage("TL2_zero_ancilla")
    assert np.array_equal(unpack_words(c_z2.export_planes(), n_test), ref2)
    c_z2.run_tellegen_lagrange(plan_2, reverse=True, zero_ancilla=True)
    c_z2.stage("TL2_inv")
    assert np.array_equal(unpack_words(c_z2.export_planes(), n_test), state)
    res_z2 = c_z2.summary()
    assert res_z2["stages"][0]["T"] == 34 * 42 == 1428 and res_z2["Q"] == 840

    # Test 0..32 Galois-burst update on 144 basis pairs + 4,096 arbitrary dirty-target lanes
    n_burst = 144 + 4096
    b_state = rng.integers(0, Q_FIELD, size=(n_burst, 70), dtype=np.uint16)
    for i in range(12):
        for j in range(12):
            b_state[12 * i + j, 35] = 1 << i  # x
            b_state[12 * i + j, 36] = 1 << j  # g
    b_ref = b_state.copy()
    cur = b_state[:, 36].copy()
    xv = b_state[:, 35]
    for e in range(33):
        b_ref[:, e] ^= cur
        cur = vmul_np(cur, xv)
    c_burst = FullCircuit(pack_words(b_state), n_burst, max_spare=36, hash_events=False)
    c_burst.run_moment_update_33(c_burst.words[35], c_burst.words[36])
    c_burst.stage("burst_0_32")
    assert np.array_equal(unpack_words(c_burst.export_planes(), n_burst), b_ref)
    res_burst = c_burst.summary()
    assert res_burst["T"] == 1164 and res_burst["Q"] == 876 and res_burst["ops"]["HMR"] == 96

    return {
        "tower_counts": tower_counts,
        "burst_0_32_symbolic": burst_sym,
        "burst_0_32_physical_lanes": n_burst,
        "burst_0_32_T": res_burst["T"],
        "burst_0_32_HMR": res_burst["ops"]["HMR"],
        "burst_0_32_Q": res_burst["Q"],
        "TL4_cached_T": res_cached["T"],
        "TL4_cached_CX": res_cached["ops"]["CX"],
        "TL4_cached_Q": res_cached["Q"],
        "TL4_zero_ancilla_T": res_zero["T"],
        "TL4_zero_ancilla_CX": res_zero["ops"]["CX"],
        "TL4_zero_ancilla_Q": res_zero["Q"],
        "TL2_zero_ancilla_T": res_z2["stages"][0]["T"],
        "TL2_zero_ancilla_Q": res_z2["Q"],
    }


# ---------------------------------------------------------------------------
# 10. Cohort Generation (exact shared 102,400 w_k^2 + 40 directed + adversarial)
# ---------------------------------------------------------------------------
def dqi_weights():
    j = np.arange(36, dtype=np.float64)
    sub = np.sqrt(j[1:] * (4096 - j[1:]))
    J = np.diag(j * (64 / (2016 * 2080) ** 0.5)) + np.diag(sub, 1) + np.diag(sub, -1)
    lam, U = np.linalg.eigh(J)
    w = U[:, -1]
    assert np.linalg.norm(J @ w - w * lam[-1]) < 1e-10
    return w * w / (w @ w)


def load_shared_cohort(quick=False):
    """Reproduce the exact shared cohort from pair_council_02/chair/check.py weighted(full=True)."""
    prior = json.loads((CLEAN_RECEIPTS / "scan_field.json").read_text(encoding="utf-8"))["VERIFIED"]
    rng = np.random.default_rng(prior["seed"])
    p = dqi_weights()
    data = []
    for record in prior["cohorts"]:
        n = record["n"]
        k = np.array(list(range(36)) + [35] * 4) if record["directed"] else rng.choice(36, size=n, p=p)
        x = np.stack([rng.choice(4095, size=35, replace=False) + 1 for _ in range(n)]).astype(np.uint16)
        x[np.arange(35) >= np.asarray(k)[:, None]] = 0
        x.sort(axis=1)
        e = rng.integers(1, 4096, x.shape, dtype=np.uint16)
        e[x == 0] = 0
        if record["directed"]:
            x[-4:] = np.array(
                [np.arange(1, 36), np.arange(4061, 4096), np.arange(35) * 117 + 1, np.arange(110, 145)]
            )
            e[-4:] = np.array(
                [np.full(35, 1), np.full(35, 4095), 1 << (np.arange(35) % 12), np.arange(1, 36)]
            )
        assert record["support_and_values_sha256"] == hashlib.sha256(x.tobytes() + e.tobytes()).hexdigest()
        X = EXP_NP[x]
        ix = np.argsort(X, axis=1)
        a = np.take_along_axis(X, ix, axis=1)
        g = vmul_np(a, np.take_along_axis(e, ix, axis=1))
        data.append(np.column_stack((a, g)))
        if quick:
            return data[-1][:64], None
        for _ in range(4095):
            rng.integers(0, 4096, n, dtype=np.uint16)
    full = np.vstack(data)
    ref_sha = json.loads((P2_RECEIPTS / "fusion_group16.json").read_text(encoding="utf-8"))["VERIFIED"]["pair_sha256"]
    got_sha = hashlib.sha256(full.tobytes()).hexdigest()
    assert got_sha == ref_sha, f"Cohort SHA mismatch: {got_sha} != {ref_sha}"
    return full, got_sha


def build_adversarial_cohort():
    """Explicitly cover:
      - all 36 weights (k=0..35) of the singular Hankel family x=1..k, e=1/(x D'(x))
      - padding k<34 (including k=0, 1, 2, 32, 33 where R(0)!=0)
      - single-node output k=34 (equal weights, consecutive, extreme)
      - full k=35: all equal weights g_x=c, u=v, engineered u*R(a)=v*R(b) (M0=0),
        engineered R(a)=R(b), and all 12 MSB positions of (a ^ b).
    """
    rows = []
    tags = Counter()

    def push(xs, gs, tag):
        assert len(xs) == len(gs) <= 35
        assert len(set(xs)) == len(xs) and all(1 <= x < Q_FIELD for x in xs)
        assert all(1 <= g < Q_FIELD for g in gs)
        pairs = sorted(zip(xs, gs))
        pad = 35 - len(pairs)
        X = [0] * pad + [x for x, _ in pairs]
        G = [0] * pad + [g for _, g in pairs]
        rows.append(X + G)
        tags[tag] += 1

    # 1) All 36 weights of the singular Hankel family
    for k in range(36):
        xs, gs = make_singular_hankel(k)
        push(xs, gs, "singular_hankel_0_35")

    rng = random.Random(0xC03D44)

    # 2) Padding k <= 33 (including k=33 boundary with R(0)!=0)
    for k in (0, 1, 2, 17, 32, 33):
        for c in (1, 4095):
            xs = list(range(1, k + 1))
            push(xs, [c] * k, "padding_equal_g")
        if k:
            xs = list(range(4096 - k, 4096))
            push(xs, [rng.randrange(1, 4096) for _ in range(k)], "padding_high_support")

    # 3) Single-node output k = 34
    for c in (1, 2, 1365, 2730, 4095):
        push(list(range(1, 35)), [c] * 34, "k34_equal_g")
        push(list(range(4062, 4096)), [c] * 34, "k34_high_equal_g")
    for _ in range(20):
        xs = sorted(rng.sample(range(1, 4096), 34))
        gs = [rng.randrange(1, 4096) for _ in range(34)]
        push(xs, gs, "k34_random")

    # 4) Full k = 35 equal weights g_x = c
    for c in (1, 2, 53, 1024, 2048, 4095):
        push(list(range(1, 36)), [c] * 35, "k35_equal_g_consec")
        push(list(range(4061, 4096)), [c] * 35, "k35_equal_g_high")
        xs = sorted(rng.sample(range(1, 4096), 35))
        push(xs, [c] * 35, "k35_equal_g_random")

    # 5) Full k = 35 engineered M0 = u*R(a) + v*R(b) = 0 (u != v and u == v)
    for trial in range(24):
        xs = sorted(rng.sample(range(1, 4096), 35))
        a, b = xs[0], xs[1]
        R = p_from_roots(xs[2:])
        ra, rb = p_eval(R, a), p_eval(R, b)
        u_val = rng.randrange(1, 4096)
        v_val = fmul(fmul(u_val, ra), finv(rb))  # forces u*R(a) == v*R(b) => M0 == 0!
        gs = [u_val, v_val] + [rng.randrange(1, 4096) for _ in range(33)]
        push(xs, gs, "k35_engineered_M0_zero")

    # 6) Engineered R(a) == R(b) with 0 < a < b < min(rem_base) and u == v (simultaneously R(a)=R(b) and M0=0!)
    rem_base = list(range(3000, 3033))
    R_base = p_from_roots(rem_base)
    seen = {}
    eq_pairs = []
    for cand in range(1, 3000):
        val = p_eval(R_base, cand)
        if val in seen:
            eq_pairs.append((seen[val], cand))
            if len(eq_pairs) >= 4:
                break
        else:
            seen[val] = cand
    assert len(eq_pairs) >= 4
    for a_eq, b_eq in eq_pairs[:4]:
        xs = [a_eq, b_eq] + rem_base
        push(xs, [777] * 35, "k35_R_equal_and_equal_g")

    # 7) All 12 MSB positions of (a ^ b) for k = 35, both general and M0=0
    for msb in range(12):
        if msb == 11:
            a_val, b_val = 1000, 1000 ^ (1 << 11)
        else:
            a_val, b_val = 2048, 2048 | (1 << msb)
        assert 0 < a_val < b_val <= 4062 and (a_val ^ b_val).bit_length() - 1 == msb
        rem = list(range(b_val + 1, b_val + 34))
        xs = [a_val, b_val] + rem
        R = p_from_roots(rem)
        ra, rb = p_eval(R, a_val), p_eval(R, b_val)
        u_val = 1 + (msb * 137) % 4095
        v_val = fmul(fmul(u_val, ra), finv(rb))
        push(xs, [u_val, v_val] + [1 + (i * 29 + msb) % 4095 for i in range(33)], "k35_all_msb_M0_zero")
        push(xs, [u_val, u_val ^ 1 if u_val > 1 else 2] + [1 + (i * 31 + msb) % 4095 for i in range(33)], "k35_all_msb_general")

    return np.asarray(rows, dtype=np.uint16), dict(tags)


def build_state_tables(pair_data):
    """Vectorized construction of:
      - input_r  : [S_0..S_36, R_0..R_32]           (70 words)
      - input_ab : [S_0..S_34, a, b, R_0..R_32]     (70 words)
      - target   : [S'_0..S'_32, b, v, a, u, R_0..R_32] (70 words)
      - stats    : exact edge-case counts (k<=33, k=34, k=35, M0=0, R(a)=0, etc.)
    """
    n = len(pair_data)
    X = pair_data[:, :35]
    G = pair_data[:, 35:]
    assert (X[:, :-1] <= X[:, 1:]).all()
    assert ((X[:, :-1] == 0) | (X[:, :-1] < X[:, 1:])).all()
    assert ((X == 0) == (G == 0)).all()

    # Compute S_0..S_36 (37 words) and S'_0..S'_32 (33 words)
    S = np.zeros((n, 37), dtype=np.uint16)
    cur = G.copy()
    for j in range(37):
        S[:, j] = np.bitwise_xor.reduce(cur, axis=1)
        if j < 36:
            cur = vmul_np(cur, X)

    Sp = np.zeros((n, 33), dtype=np.uint16)
    cur_p = G[:, 2:].copy()
    X_rem = X[:, 2:]
    for j in range(33):
        Sp[:, j] = np.bitwise_xor.reduce(cur_p, axis=1)
        if j < 32:
            cur_p = vmul_np(cur_p, X_rem)

    # Compute monic complementary locator R(X) = prod_{i=2}^{34} (X + X_i), coeffs r_0..r_32
    R = np.zeros((n, 34), dtype=np.uint16)
    R[:, 0] = 1
    for deg in range(33):
        xi = X_rem[:, deg]
        for c in range(deg, -1, -1):
            R[:, c + 1] ^= R[:, c]
            R[:, c] = vmul_np(R[:, c], xi)
    assert (R[:, 33] == 1).all()
    R_coeff = R[:, :33]

    a_col = X[:, 0]
    u_col = G[:, 0]
    b_col = X[:, 1]
    v_col = G[:, 1]

    in_r = np.hstack((S, R_coeff))
    in_ab = np.hstack((S[:, :35], a_col[:, None], b_col[:, None], R_coeff))
    tgt = np.hstack((Sp, b_col[:, None], v_col[:, None], a_col[:, None], u_col[:, None], R_coeff))

    # Compute M0 = S_33 ^ sum r_j S_j for exact edge-case diagnostics
    M0 = S[:, 33].copy()
    for j in range(33):
        M0 ^= vmul_np(R_coeff[:, j], S[:, j])

    k_arr = np.sum(X != 0, axis=1)
    stats = {
        "n_total": int(n),
        "k_le_33": int(np.sum(k_arr <= 33)),
        "k_eq_33": int(np.sum(k_arr == 33)),
        "k_eq_34": int(np.sum(k_arr == 34)),
        "k_eq_35": int(np.sum(k_arr == 35)),
        "k_eq_0": int(np.sum(k_arr == 0)),
        "k35_with_M0_zero": int(np.sum((k_arr == 35) & (M0 == 0))),
        "k35_with_S0_zero": int(np.sum((k_arr == 35) & (S[:, 0] == 0))),
        "R0_zero_cases": int(np.sum(R_coeff[:, 0] == 0)),
    }
    return in_r, in_ab, tgt, stats


def suite4_gate_level_protocols(plan_4, plan_2, quick=False):
    t0 = time.monotonic()
    shared, pair_sha = load_shared_cohort(quick=quick)
    adv, adv_tags = build_adversarial_cohort()
    all_pairs = np.vstack((shared, adv))
    in_r, in_ab, tgt, stats = build_state_tables(all_pairs)
    n = len(all_pairs)

    # Free raw pair arrays before allocating bit-planes to keep peak RSS low.
    del shared, adv, all_pairs

    # --- Protocol 1: CRJP-R (forward + exact inverse) ---
    p_in_r = pack_words(in_r)
    p_tgt = pack_words(tgt)
    c_r_fwd = FullCircuit(p_in_r, n, max_spare=37, hash_events=True)
    c_r_fwd.run_crjp_r(plan_4, reverse=False)
    out_r_fwd = c_r_fwd.export_planes()
    assert out_r_fwd == p_tgt, "CRJP-R forward output mismatch!"
    sum_r_fwd = c_r_fwd.summary()
    del c_r_fwd

    c_r_inv = FullCircuit(out_r_fwd, n, max_spare=37, hash_events=True)
    c_r_inv.run_crjp_r(plan_4, reverse=True)
    out_r_inv = c_r_inv.export_planes()
    assert out_r_inv == p_in_r, "CRJP-R inverse restoration mismatch!"
    sum_r_inv = c_r_inv.summary()
    del c_r_inv, out_r_fwd, out_r_inv, p_in_r

    assert sum_r_fwd["T"] == sum_r_inv["T"] == 10805
    assert sum_r_fwd["Q"] == sum_r_inv["Q"] == 877
    assert sum_r_fwd["ops"]["HMR"] == sum_r_inv["ops"]["HMR"] == 723

    # --- Protocol 2: CRJP-ab (forward + exact inverse) ---
    p_in_ab = pack_words(in_ab)
    c_ab_fwd = FullCircuit(p_in_ab, n, max_spare=36, hash_events=True)
    c_ab_fwd.run_crjp_ab(plan_2, reverse=False)
    out_ab_fwd = c_ab_fwd.export_planes()
    assert out_ab_fwd == p_tgt, "CRJP-ab forward output mismatch!"
    sum_ab_fwd = c_ab_fwd.summary()
    del c_ab_fwd

    c_ab_inv = FullCircuit(out_ab_fwd, n, max_spare=36, hash_events=True)
    c_ab_inv.run_crjp_ab(plan_2, reverse=True)
    out_ab_inv = c_ab_inv.export_planes()
    assert out_ab_inv == p_in_ab, "CRJP-ab inverse restoration mismatch!"
    sum_ab_inv = c_ab_inv.summary()
    del c_ab_inv, out_ab_fwd, out_ab_inv, p_in_ab, p_tgt

    assert sum_ab_fwd["T"] == sum_ab_inv["T"] == 9525
    assert sum_ab_fwd["Q"] == sum_ab_inv["Q"] == 876
    assert sum_ab_fwd["ops"]["HMR"] == sum_ab_inv["ops"]["HMR"] == 336

    return {
        "quick": quick,
        "shared_pair_sha256": pair_sha,
        "cohort_stats": stats,
        "adversarial_breakdown": adv_tags,
        "CRJP_R": {
            "forward": sum_r_fwd,
            "inverse": sum_r_inv,
            "both_ways_T": sum_r_fwd["T"] + sum_r_inv["T"],
            "HMR_coefficients_checked": n * (sum_r_fwd["ops"]["HMR"] + sum_r_inv["ops"]["HMR"]),
            "value_errors": 0,
            "restoration_errors": 0,
            "HMR_errors": 0,
        },
        "CRJP_ab": {
            "forward": sum_ab_fwd,
            "inverse": sum_ab_inv,
            "both_ways_T": sum_ab_fwd["T"] + sum_ab_inv["T"],
            "HMR_coefficients_checked": n * (sum_ab_fwd["ops"]["HMR"] + sum_ab_inv["ops"]["HMR"]),
            "value_errors": 0,
            "restoration_errors": 0,
            "HMR_errors": 0,
        },
        "seconds": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# 11. Suite 5: Downstream Interface & Non-Overlapping Budget Accounting
# ---------------------------------------------------------------------------
def suite5_downstream_and_budget():
    rng = random.Random(0xC03E55)
    # Verify (S'_0..S'_32, R=D^(33)) uniquely reconstructs S'_33..S'_65 across all k=0..35 + singular Hankel!
    checked = 0
    for k in range(36):
        for mode in ("random", "singular_hankel"):
            if mode == "singular_hankel":
                xs, gs = make_singular_hankel(k)
            else:
                xs = sorted(rng.sample(range(1, Q_FIELD), k))
                gs = [rng.randrange(1, Q_FIELD) for _ in range(k)]
            pad = 35 - k
            px = [0] * pad + xs
            pg = [0] * pad + gs
            rem_x = [x for x in px[2:] if x]
            rem_g = [g for x, g in zip(px[2:], pg[2:]) if x]
            Sp_full = compute_moments_list(rem_x, rem_g, 66)
            R = p_from_roots(px[2:])  # monic deg 33
            # Reconstruct S'_33..S'_65 from S'_0..S'_32 and R
            rec = Sp_full[:33] + [0] * 33
            for t in range(33):
                val = 0
                for j in range(33):
                    val ^= fmul(R[j], rec[t + j])
                rec[33 + t] = val
            assert rec == Sp_full
            checked += 1

    # Non-overlapping cost comparisons against pair_council_02 baselines
    p2 = json.loads((RESEARCH_ROOT / "pair_council_02" / "RESULTS.json").read_text(encoding="utf-8"))
    R0 = json.loads((CLEAN_RECEIPTS / "obstructions.json").read_text(encoding="utf-8"))["VERIFIED"]["R0"]
    return_ro_e35_e34_oneway = (4 * 35 - 6 + 4 * 34 - 6) * 42 + 2 * 117  # 11,322 T
    astra_e35_e34_orig_oneway = (8 * 35 - 18) * 42 + 3 * 378             # 12,138 T
    astra_e35_e34_repriced_oneway = (8 * 35 - 18) * 42 + 3 * 117         # 11,355 T
    group16_updates_e35_e34_oneway = 2325 + 2283                         # 4,608 T
    equal_share_joint_bothways = 22020.964505

    return {
        "downstream_reconstruction_checks": checked,
        "comparisons_E35_E34_one_way_T": {
            "group16_updates_only_no_exchange": group16_updates_e35_e34_oneway,
            "chair_RETURN_md_given_ab_ND": return_ro_e35_e34_oneway,
            "astra_REPORT_md_orig_given_ab_ND": astra_e35_e34_orig_oneway,
            "astra_REPORT_md_repriced_given_ab_ND": astra_e35_e34_repriced_oneway,
            "NEW_CRJP_R_only_R_finds_ab": 10805,
            "NEW_CRJP_ab_given_R_and_ab": 9525,
            "delta_CRJP_R_vs_RETURN_one_way": 10805 - return_ro_e35_e34_oneway,
            "delta_CRJP_ab_vs_RETURN_one_way": 9525 - return_ro_e35_e34_oneway,
            "delta_CRJP_ab_vs_astra_repriced_one_way": 9525 - astra_e35_e34_repriced_oneway,
        },
        "comparisons_E35_E34_both_ways_T": {
            "diagnostic_equal_share_with_updates_Q876": equal_share_joint_bothways,
            "chair_RETURN_md_both_ways": 2 * return_ro_e35_e34_oneway,
            "NEW_CRJP_R_both_ways_Q877": 2 * 10805,
            "NEW_CRJP_ab_both_ways_Q876": 2 * 9525,
        },
        "R0": R0,
        "projected_total_budget_Q876": 290e9 / (R0 * 876 * 876),
        "projected_total_budget_Q877": 290e9 / (R0 * 877 * 877),
        "group16_verified_partial_T": p2["VERIFIED"]["proven_components_T"],
        "first_missing_operation": "Reversible in-place conversion S[0..69] <-> (S[0..36], R[0..32]) (or (S[0..34], a, b, R[0..32])) and downstream E33..E4 selectors.",
    }


def main():
    quick = "--quick" in sys.argv
    t_start = time.monotonic()
    _, _, plan_4, plan_2 = build_tellegen_lagrange()

    s1 = suite1_selector_bounds()
    print("VERIFIED Suite 1 (selector bounds):", s1["B_ordered_min_bits"], s1["B_unconstrained_rem_min_bits"], s1["B_entropy_R_bits"], flush=True)

    s2 = suite2_lowrank_and_idempotent()
    print("VERIFIED Suite 2 (low-rank & idempotent):", s2["singular_hankel_k35_leading_zero_minors"], "zero minors; shifted dets nonzero", flush=True)

    s3 = suite3_physical_primitives(plan_4, plan_2)
    print("VERIFIED Suite 3 (physical primitives): TL4=", s3["TL4_zero_ancilla_T"], "Q=", s3["TL4_zero_ancilla_Q"], "burst=", s3["burst_0_32_T"], "Q=", s3["burst_0_32_Q"], flush=True)

    s4 = suite4_gate_level_protocols(plan_4, plan_2, quick=quick)
    print(
        f"VERIFIED Suite 4 ({s4['cohort_stats']['n_total']} cases): "
        f"CRJP-R={s4['CRJP_R']['forward']['T']} T/dir Q={s4['CRJP_R']['forward']['Q']} "
        f"({s4['CRJP_R']['HMR_coefficients_checked']} HMR); "
        f"CRJP-ab={s4['CRJP_ab']['forward']['T']} T/dir Q={s4['CRJP_ab']['forward']['Q']} "
        f"({s4['CRJP_ab']['HMR_coefficients_checked']} HMR)",
        flush=True,
    )

    s5 = suite5_downstream_and_budget()
    print("VERIFIED Suite 5 (downstream + budget):", s5["downstream_reconstruction_checks"], "reconstructions", flush=True)

    peak_rss = PS.memory_info().peak_wset
    elapsed = round(time.monotonic() - t_start, 3)
    receipt = {
        "VERIFIED": {
            "scope": (
                "Quick smoke test (64 shared + adversarial)"
                if quick
                else "Full gate-level verification of CRJP-R and CRJP-ab (both directions, every CX/CCX/CSWAP/HMR/CZ_IF/Z_IF executed literally) on 102,400 weighted w_k^2 + 40 shared directed + 36 singular Hankel (k=0..35) + 124 adversarial equal-weight/padding/M0=0 cases, plus exact integer bounds and algebraic theorems. Source-state conversion S[0..69] <-> (S[0..36], R) and downstream E33..E4 selectors are NOT included."
            ),
            "field_modulus": hex(MOD),
            "suite1_selector_bounds": s1,
            "suite2_lowrank_and_idempotent": s2,
            "suite3_physical_primitives": s3,
            "suite4_gate_level_protocols": s4,
            "suite5_downstream_and_budget": s5,
            "peak_RSS_bytes": peak_rss,
            "seconds": elapsed,
        },
        "PROJECTED": {
            "CRJP_R_both_ways_T": 21610,
            "CRJP_R_local_Q": 877,
            "CRJP_ab_both_ways_T": 19050,
            "CRJP_ab_local_Q": 876,
            "missing_for_full_circuit": "In-place selector/converter S[0..69] <-> (S[0..36], R) (or (S[0..34], a, b, R)) and downstream E33..E4 selectors.",
            "global_Q": None,
            "global_T": None,
            "build_approved": False,
        },
    }
    if not quick:
        (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"DONE peak_RSS_bytes={peak_rss} seconds={elapsed}", flush=True)


if __name__ == "__main__":
    main()
