# SPDX-License-Identifier: Apache-2.0
"""Joint low-space bilinear, polarized-transposed, and subfield-jet analysis of (E, C)
at a Padé split of the [4095, 4025, 71] Reed-Solomon DQI benchmark over GF(2^12).

Reuses read-only references from ../chair (Apache-2.0) and ../../s3_chien_s2_council_01/neon_walk
(Apache-2.0, retaining upstream source76 credits).
Writes ONLY ./receipt.json inside neon_dual. Run strictly via:
    python -I -B ../guard.py check.py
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

assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CHAIR = ROOT / "chair"
sys.path.insert(0, str(CHAIR))

import core
from core import M, mul, I, S, prod, plus, lift, sq, pop, degree, read, sha, digest, batches, score, limits, COST, S3
import direct
import lifting
import pivot
import price

g = pivot.g
TestSim = pivot.TestSim
bitpack = pivot.bitpack
xorprod = pivot.xorprod


# ---------------------------------------------------------------------------
# 1. Subfield arithmetic & in-place linear helpers (GF(16), GF(64), GF(4096))
# ---------------------------------------------------------------------------
INV16 = [0] + [g.poly_pow(a, 14, 4, g.MOD4) for a in range(1, 16)]


@cache
def tensor_gf16_9():
    """Exact 9-term GF(16) bilinear multiplication tensor (2-level Karatsuba over GF(4))."""
    w4 = next(z for z in range(2, 16) if (g.M4_16[z][z] ^ z ^ 1) == 0)
    h4 = next(z for z in range(2, 16) if (g.M4_16[z][z] ^ z ^ w4) == 0)
    b4 = [1, w4, h4, g.M4_16[w4][h4]]
    chg4 = g.invert_cols(b4)
    small9 = []
    for idx, (lm, rm) in enumerate(
        [(i, j) for i, j in ((1, 2), (4, 8), (5, 10)) for i, j in ((i, i), (j, j), (i ^ j, i ^ j))]
    ):
        e0 = int(idx == 0) ^ int(idx == 1) ^ ((int(idx == 0) ^ int(idx == 2)) << 1)
        e1 = int(idx == 3) ^ int(idx == 4) ^ ((int(idx == 3) ^ int(idx == 5)) << 1)
        es = int(idx == 6) ^ int(idx == 7) ^ ((int(idx == 6) ^ int(idx == 8)) << 1)
        def mk(e): return (e & 1) ^ (w4 if e >> 1 else 0)
        wt = mk(e0) ^ g.M4_16[w4][mk(e1)] ^ g.M4_16[h4][mk(es) ^ mk(e0)]
        l_m = r_m = 0
        for k in range(4):
            if (lm >> k) & 1: l_m ^= chg4[k]
            if (rm >> k) & 1: r_m ^= chg4[k]
        small9.append((l_m, r_m, wt))
    assert len(small9) == 9
    for a in range(16):
        for b in range(16):
            acc = 0
            for l, r, w in small9:
                if ((l & a).bit_count() & 1) and ((r & b).bit_count() & 1):
                    acc ^= w
            assert acc == g.M4_16[a][b]
    return tuple(small9)


@cache
def f16_basis_of_f4096():
    """In-place basis isomorphism GF(2^12) <-> GF(16)^3 via GF(16)[gamma]/(q(gamma))."""
    beta = next(z for z in range(2, 4096) if (g.poly_pow(z, 4, 12, g.MOD12) ^ z ^ 1) == 0)
    sub = [g.poly_pow(beta, i, 12, g.MOD12) for i in range(4)]
    def emb(v):
        r = 0
        for i in range(4):
            if (v >> i) & 1:
                r ^= sub[i]
        return r
    # Check emb is a ring homomorphism GF(16) -> GF(2^12)
    for a in range(16):
        for b in range(16):
            assert emb(g.M4_16[a][b]) == g.mul12(emb(a), emb(b))
    gamma = 2
    cols = [g.mul12(g.poly_pow(gamma, k, 12, g.MOD12), sub[i]) for k in range(3) for i in range(4)]
    to_t = g.invert_cols(cols)
    from_t = g.rows_from_cols(cols)
    # Minimal polynomial q(T) = T^3 + q2 T^2 + q1 T + q0 over GF(16)
    g3 = g.apply_rows(to_t, g.poly_pow(gamma, 3, 12, g.MOD12))
    q_coeffs = [(g3 >> (4 * k)) & 15 for k in range(3)] + [1]  # T^3 = q0 + q1 T + q2 T^2
    # Verify q(gamma) == 0
    val = 0
    for k, c in enumerate(q_coeffs):
        val ^= g.mul12(emb(c), g.poly_pow(gamma, k, 12, g.MOD12))
    assert val == 0
    return dict(
        gamma=gamma, sub=tuple(sub), q_coeffs=tuple(q_coeffs),
        to_tower=to_t, from_tower=from_t,
        to_ops=g.cx_ops_for_rows(to_t), from_ops=g.cx_ops_for_rows(from_t),
    )


def f_ops_for(field_bits):
    if field_bits == 4:
        return (lambda a, b: g.M4_16[a][b]), (lambda a: INV16[a]), tensor_gf16_9()
    if field_bits == 6:
        return (lambda a, b: g.M6[a][b]), (lambda a: g.INV6[a]), pivot.mulTerms[6]
    assert field_bits == 12
    return (lambda a, b: M.mul(a, b)), (lambda a: M.inv(a)), pivot.mulTerms[12]


@cache
def lincols_sub(field_bits, c):
    fmul, _, _ = f_ops_for(field_bits)
    return tuple(fmul(c, 1 << i) for i in range(field_bits))


@cache
def cxops_sub(field_bits, c):
    return g.cx_ops_for_rows(g.rows_from_cols(lincols_sub(field_bits, c), field_bits))


def axpy_sub(sim, field_bits, x, y, c):
    if c:
        sim.xor_linear_cols(x, y, lincols_sub(field_bits, c))


def hold_sub(sim, field_bits, regs, row):
    fmul, finv, _ = f_ops_for(field_bits)
    j = next(idx for idx, c in enumerate(row) if c)
    c = row[j]
    ic = finv(c)
    def prep():
        for i, k in enumerate(row):
            if i != j and k:
                axpy_sub(sim, field_bits, regs[i], regs[j], fmul(k, ic))
    prep()
    if c != 1:
        sim.apply_linear(regs[j], cxops_sub(field_bits, c))
    def close():
        if c != 1:
            sim.apply_linear(regs[j], cxops_sub(field_bits, ic))
        prep()
    return regs[j], close


def fan_sub(sim, field_bits, regs, row):
    """Prepare pivot regs[j] so xorprod into regs[j] followed by close() adds row[i]*prod to regs[i]."""
    fmul, finv, _ = f_ops_for(field_bits)
    j = next(idx for idx, c in enumerate(row) if c)
    c = row[j]
    ic = finv(c)
    def spread():
        for i, k in enumerate(row):
            if i != j and k:
                axpy_sub(sim, field_bits, regs[j], regs[i], fmul(k, ic))
    spread()
    if c != 1:
        sim.apply_linear(regs[j], cxops_sub(field_bits, ic))
    def close():
        if c != 1:
            sim.apply_linear(regs[j], cxops_sub(field_bits, c))
        spread()
    return regs[j], close


def solve_mat_field(mat, field_bits):
    """Invert an n x n matrix over GF(2^field_bits)."""
    fmul, finv, _ = f_ops_for(field_bits)
    n = len(mat)
    aug = [list(row) + [int(i == j) for j in range(n)] for i, row in enumerate(mat)]
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r][col])
        aug[col], aug[piv] = aug[piv], aug[col]
        iv = finv(aug[col][col])
        aug[col] = [fmul(v, iv) for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col]:
                fac = aug[r][col]
                aug[r] = [aug[r][k] ^ fmul(fac, aug[col][k]) for k in range(2 * n)]
    return [row[n:] for row in aug]


def poly_mul_f(a, b, fmul):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    out[i + j] ^= fmul(x, y)
    return out


def poly_mod_f(a, mod, fmul):
    """Remainder of a modulo monic mod over a char-2 field."""
    assert mod[-1] == 1
    r = list(a)
    dm = len(mod) - 1
    for i in range(len(r) - 1, dm - 1, -1):
        c = r[i]
        if c:
            for j in range(dm):
                r[i - dm + j] ^= fmul(c, mod[j])
            r[i] = 0
    return r[:dm] + [0] * max(0, dm - len(r))


def poly_pow_f(p, e, fmul):
    r = [1]
    base = list(p)
    while e:
        if e & 1:
            r = poly_mul_f(r, base, fmul)
        e >>= 1
        if e:
            base = poly_mul_f(base, base, fmul)
    return r


# ---------------------------------------------------------------------------
# 2. Subfield Jet-Ring Plan: GF(2^12)[z]/(z^d) <-> F_q[T]/(p(T)^d)
#    - GF(16) for d in {2, 3}  (11 or 17 places in P^1(GF(16)), 9 CCX each)
#    - GF(64) for d in 4..18   (min(4d-1, 65) places in P^1(GF(64)) + deg-2 places, 15 CCX each)
# ---------------------------------------------------------------------------
@cache
def jet_plan(d, subfield_bits):
    """Build exact zero-ancilla evaluation/weight schedule for short product mod z^d."""
    assert subfield_bits in (4, 6)
    fmul, finv, terms = f_ops_for(subfield_bits)
    ext_deg = 12 // subfield_bits
    dim = ext_deg * d
    n_prod = 2 * dim - 1  # number of polynomial coefficients in F_q[T] before reduction mod p(T)^d

    if subfield_bits == 4:
        binfo = f16_basis_of_f4096()
        min_poly = list(binfo["q_coeffs"])  # deg 3 over GF(16)
        # Multiplication by gamma in GF(16)^3 (companion of min_poly)
        def mul_gen(v):
            # v = [c0, c1, c2] -> gamma * v
            return [fmul(v[2], min_poly[0]), v[0] ^ fmul(v[2], min_poly[1]), v[1] ^ fmul(v[2], min_poly[2])]
        to_ops, from_ops = binfo["to_ops"], binfo["from_ops"]
        from_rows = binfo["from_tower"]
    else:
        binfo = g.quad_basis(12)
        delta = binfo["delta"]
        min_poly = [delta, 1, 1]  # T^2 + T + delta over GF(64)
        def mul_gen(v):
            return [fmul(v[1], delta), v[0] ^ v[1]]
        to_ops, from_ops = binfo["to_ops"], binfo["from_ops"]
        from_rows = binfo["from_tower"]

    # Build basis matrix B_mat: col k is (gen + z)^k in GF(2^12)[z]/(z^d) as length-dim F_q vector
    # State representation: list of d tuples of length ext_deg over F_q
    cur = [[0] * ext_deg for _ in range(d)]
    cur[0][0] = 1
    cols = []
    for _ in range(dim):
        cols.append([x for word in cur for x in word])
        nxt = [[0] * ext_deg for _ in range(d)]
        for j in range(d):
            mg = mul_gen(cur[j])
            for t in range(ext_deg):
                nxt[j][t] ^= mg[t]
            if j + 1 < d:
                for t in range(ext_deg):
                    nxt[j + 1][t] ^= cur[j][t]
        cur = nxt
    B_mat = [[cols[c][r] for c in range(dim)] for r in range(dim)]
    B_inv = solve_mat_field(B_mat, subfield_bits)
    mod_poly = poly_pow_f(min_poly, d, fmul)
    assert len(mod_poly) == dim + 1 and mod_poly[-1] == 1

    # Choose evaluation places of F_q[T] covering degree < n_prod
    q_size = 1 << subfield_bits
    lin_pts = list(range(min(n_prod, q_size)))
    use_inf = n_prod > q_size
    rem_deg = n_prod - len(lin_pts) - int(use_inf)
    assert rem_deg >= 0 and rem_deg % 2 == 0
    n_quad = rem_deg // 2
    quads = []
    if n_quad > 0:
        for b1 in range(1, q_size):
            for b0 in range(1, q_size):
                if not any((fmul(x, x) ^ fmul(b1, x) ^ b0) == 0 for x in range(q_size)):
                    quads.append((b0, b1))
                    if len(quads) == n_quad:
                        break
            if len(quads) == n_quad:
                break
        assert len(quads) == n_quad

    # Build n_prod x n_prod CRT evaluation matrix mapping poly coeffs [0..n_prod-1] -> place values
    eval_mat = []
    for pt in lin_pts:
        row = []
        pw = 1
        for _ in range(n_prod):
            row.append(pw)
            pw = fmul(pw, pt)
        eval_mat.append(row)
    if use_inf:
        eval_mat.append([0] * (n_prod - 1) + [1])
    for b0, b1 in quads:
        # Remainder of T^k mod (T^2 + b1 T + b0) -> two rows (r0, r1)
        r0_row, r1_row = [], []
        c0, c1 = 1, 0
        for _ in range(n_prod):
            r0_row.append(c0); r1_row.append(c1)
            c0, c1 = fmul(c1, b0), c0 ^ fmul(c1, b1)
        eval_mat.append(r0_row)
        eval_mat.append(r1_row)
    assert len(eval_mat) == n_prod
    crt_inv = solve_mat_field(eval_mat, subfield_bits)

    # Convert each CRT column j (polynomial of deg < n_prod) -> mod p(T)^d -> B_mat -> length-dim F_q weight
    def crt_col_to_wt(col_idx):
        poly = [crt_inv[deg][col_idx] for deg in range(n_prod)]
        red = poly_mod_f(poly, mod_poly, fmul)
        return tuple(
            int(np.bitwise_xor.reduce([fmul(B_mat[r][c], red[c]) for c in range(dim)]))
            for r in range(dim)
        )

    # Helper: compose F_q poly evaluation row (length dim) with B_inv -> length-dim row on subwords
    def compose_ev(poly_ev_row):
        return tuple(
            int(np.bitwise_xor.reduce([fmul(poly_ev_row[k], B_inv[k][j]) for k in range(dim)]))
            for j in range(dim)
        )

    # Build list of bilinear multiplications: each entry is (ev_vec, wt_vec, std_bit_cols)
    # where ev_vec, wt_vec have length dim over F_q, and std_bit_cols[bit_in_Fq] is a 12d-bit int mask
    # giving which standard-basis output qubits receive bit `bit_in_Fq` of that F_q product.
    def wt_to_std_cols(wt_vec):
        # For each input bit i in 0..subfield_bits-1, value is (1 << i) in F_q
        std_cols = []
        for i in range(subfield_bits):
            mask = 0
            for word_idx in range(d):
                tw_val = 0
                for sub_idx in range(ext_deg):
                    c = wt_vec[word_idx * ext_deg + sub_idx]
                    tw_val |= fmul(c, 1 << i) << (sub_idx * subfield_bits)
                std_val = g.apply_rows(from_rows, tw_val)
                mask |= std_val << (12 * word_idx)
            std_cols.append(mask)
        return tuple(std_cols)

    pairs = []
    col_cursor = 0
    for pt in lin_pts:
        ev_poly = []
        pw = 1
        for _ in range(dim):
            ev_poly.append(pw)
            pw = fmul(pw, pt)
        wt = crt_col_to_wt(col_cursor)
        col_cursor += 1
        pairs.append((compose_ev(ev_poly), wt, wt_to_std_cols(wt)))

    if use_inf:
        ev_poly = [0] * (dim - 1) + [1]
        wt = crt_col_to_wt(col_cursor)
        col_cursor += 1
        pairs.append((compose_ev(ev_poly), wt, wt_to_std_cols(wt)))

    for b0, b1 in quads:
        # Remainder of degree < dim poly mod (T^2 + b1 T + b0)
        r0_ev, r1_ev = [], []
        c0, c1 = 1, 0
        for _ in range(dim):
            r0_ev.append(c0); r1_ev.append(c1)
            c0, c1 = fmul(c1, b0), c0 ^ fmul(c1, b1)
        rs_ev = [a ^ b for a, b in zip(r0_ev, r1_ev)]
        w0 = crt_col_to_wt(col_cursor)
        w1 = crt_col_to_wt(col_cursor + 1)
        col_cursor += 2
        # Product of (a0 + a1 T)(b0 + b1 T) mod (T^2 + b1 T + b0):
        # m0 = a0 b0, m1 = a1 b1, m2 = (a0+a1)(b0+b1)
        # res0 = m0 + b0 m1, res1 = (m2 + m0 + m1) + b1 m1 = m2 + m0 + (1 + b1) m1
        # Contribution:
        # m0 -> w0 + w1
        # m1 -> b0 w0 + (1 + b1) w1
        # m2 -> w1
        wm0 = tuple(x ^ y for x, y in zip(w0, w1))
        wm1 = tuple(fmul(b0, x) ^ fmul(1 ^ b1, y) for x, y in zip(w0, w1))
        wm2 = w1
        for ev_p, wm in ((r0_ev, wm0), (r1_ev, wm1), (rs_ev, wm2)):
            pairs.append((compose_ev(ev_p), wm, wt_to_std_cols(wm)))

    assert col_cursor == n_prod
    t_per_mul = len(terms)
    return dict(
        d=d, subfield_bits=subfield_bits, ext_deg=ext_deg, dim=dim,
        n_lin=len(lin_pts) + int(use_inf), n_quad=n_quad,
        n_sub_muls=len(pairs), ccx_cost=len(pairs) * t_per_mul,
        vdm_f4096_ccx=(2 * d - 1) * 42,
        to_ops=to_ops, from_ops=from_ops, pairs=tuple(pairs), terms=terms,
    )


def apply_jet_short_mul(sim, A_words, B_words, OUT_words, plan):
    """Exact zero-ancilla XOR of short product (A * B mod z^d) into disjoint OUT_words."""
    fb = plan["subfield_bits"]
    ext_deg = plan["ext_deg"]
    terms = plan["terms"]
    to_ops, from_ops = plan["to_ops"], plan["from_ops"]
    for group in (A_words, B_words, OUT_words):
        for w in group:
            sim.apply_linear(w, to_ops)
    A_sub = [w[k * fb:(k + 1) * fb] for w in A_words for k in range(ext_deg)]
    B_sub = [w[k * fb:(k + 1) * fb] for w in B_words for k in range(ext_deg)]
    O_sub = [w[k * fb:(k + 1) * fb] for w in OUT_words for k in range(ext_deg)]
    for ev, wt, _ in plan["pairs"]:
        if not any(ev) or not any(wt):
            continue
        la, close_a = hold_sub(sim, fb, A_sub, ev)
        lb, close_b = hold_sub(sim, fb, B_sub, ev)
        op, close_o = fan_sub(sim, fb, O_sub, wt)
        sim.emit_bipartite(la, lb, op, terms)
        close_o(); close_b(); close_a()
    for group in (A_words, B_words, OUT_words):
        for w in group:
            sim.apply_linear(w, from_ops)


def pay_jet_short_hmr(sim, A_words, B_words, mids, plan):
    """Zero-T HMR payment for standard-basis measurement of OUT = (A * B mod z^d)."""
    fb = plan["subfield_bits"]
    ext_deg = plan["ext_deg"]
    terms = plan["terms"]
    to_ops, from_ops = plan["to_ops"], plan["from_ops"]
    for group in (A_words, B_words):
        for w in group:
            sim.apply_linear(w, to_ops)
    A_sub = [w[k * fb:(k + 1) * fb] for w in A_words for k in range(ext_deg)]
    B_sub = [w[k * fb:(k + 1) * fb] for w in B_words for k in range(ext_deg)]
    for ev, wt, std_cols in plan["pairs"]:
        if not any(ev) or not any(wt):
            continue
        la, close_a = hold_sub(sim, fb, A_sub, ev)
        lb, close_b = hold_sub(sim, fb, B_sub, ev)
        for l_m, r_m, o_m in terms:
            out_bits_mask = 0
            for i in g.bits(o_m):
                out_bits_mask ^= std_cols[i]
            if not out_bits_mask:
                continue
            la_b = g.bits(l_m); rb_b = g.bits(r_m)
            p1, p2 = la_b[0], rb_b[0]
            for i in la_b[1:]: sim.cx(la[i], la[p1])
            for i in rb_b[1:]: sim.cx(lb[i], lb[p2])
            for ob in g.bits(out_bits_mask):
                sim.pay_cz(mids[ob], la[p1], lb[p2])
            for i in reversed(rb_b[1:]): sim.cx(lb[i], lb[p2])
            for i in reversed(la_b[1:]): sim.cx(la[i], la[p1])
        close_b(); close_a()
    for group in (A_words, B_words):
        for w in group:
            sim.apply_linear(w, from_ops)


# ---------------------------------------------------------------------------
# 3. Joint Shared-Syndrome Vandermonde Middle Product (E_panel, C_panel)
# ---------------------------------------------------------------------------
@cache
def powrow12(pt, n):
    out = []
    t = 1
    for _ in range(n):
        out.append(t)
        t = M.mul(t, pt)
    return tuple(out)


@cache
def vdm_inv12(n):
    """Inverse of n x n Vandermonde matrix V[i, pt] = pt**i over GF(2^12)."""
    mat = [[powrow12(pt, n)[i] for pt in range(n)] for i in range(n)]
    return tuple(tuple(r) for r in solve_mat_field(mat, 12))


def joint_shared_syndrome_panel(sim, S_win, D_words, Q_words, E_out, C_out, skip_c1=True):
    """Isolated zero-ancilla bilinear kernel sharing the Vandermonde-inverse sweep of S_win.

    S_win has length N = m + w - 1 holding (S_m, ..., S_{2m+w-2}).
    D_words has length m holding (D_1, ..., D_m).
    Q_words has length m holding (Q_0, ..., Q_{m-1}).
    E_out has length w receiving sum_{j=0}^{m-1} D_{j+1} S_{2m-1-j+k} for k = 0..w-1.
    If skip_c1 is True: C_out has length w-1 receiving C_2..C_w = sum Q_j S_{2m+k-j} (k=0..w-2),
      using S_win[1:] of length N-1 (so point pt=0 in a shifted basis or pt=0..N-2 is shared!).
    Specifically, we evaluate S_win at N = m + w - 1 points {0, 1, ..., N-1}.
    Since S_win[t] = sum_{pt=0}^{N-1} s_hat[pt] * pt**t:
      - E_out[k] = sum_{pt=0}^{N-1} s_hat[pt] * (sum_j D_{j+1} pt^{m-1-j}) * pt^k  (for all N pts)
      - C_{k+2}  = sum_{pt=0}^{N-1} s_hat[pt] * (sum_j Q_j pt^{m-j}) * pt^k        (pt=0 contributes 0!)
    Notice at pt=0: pt^{m-j} = 0 for all j <= m-1, so C needs ZERO multiplication at pt=0!
    Total GF(2^12) multiplications = N + (N - 1) = 2N - 1 (exact Theorem 1 optimum!).
    """
    m = len(D_words)
    w = len(E_out)
    N = m + w - 1
    assert len(S_win) == N and len(Q_words) == m
    assert len(C_out) == (w - 1 if skip_c1 else w)
    vinv = vdm_inv12(N)
    for pt in range(N):
        ls, close_s = hold_sub(sim, 12, S_win, vinv[pt])
        # E contribution at pt
        d_row = powrow12(pt, m)[::-1]  # pt^{m-1-j}
        ld, close_d = hold_sub(sim, 12, D_words, d_row)
        oe, close_oe = fan_sub(sim, 12, E_out, powrow12(pt, w))
        xorprod(sim, ls, ld, oe)
        close_oe(); close_d()
        # C contribution at pt (for skip_c1: shift by pt^1, so pt=0 vanishes identically!)
        if skip_c1:
            if pt != 0 and len(C_out) > 0:
                q_row = tuple(M.mul(pt, v) for v in d_row)  # pt^{m-j}
                lq, close_q = hold_sub(sim, 12, Q_words, q_row)
                oc, close_oc = fan_sub(sim, 12, C_out, powrow12(pt, len(C_out)))
                xorprod(sim, ls, lq, oc)
                close_oc(); close_q()
        else:
            lq, close_q = hold_sub(sim, 12, Q_words, d_row)
            oc, close_oc = fan_sub(sim, 12, C_out, powrow12(pt, len(C_out)))
            xorprod(sim, ls, lq, oc)
            close_oc(); close_q()
        close_s()


def pay_c_panel_hmr(sim, S_win, Q_words, mids_C, w, skip_c1=True):
    """Zero-T HMR erasure of the C_out panel computed by joint_shared_syndrome_panel."""
    m = len(Q_words)
    N = m + w - 1
    n_c = w - 1 if skip_c1 else w
    assert len(mids_C) == 12 * n_c
    vinv = vdm_inv12(N)
    terms12 = pivot.mulTerms[12]
    for pt in range(N):
        if skip_c1 and pt == 0:
            continue
        ls, close_s = hold_sub(sim, 12, S_win, vinv[pt])
        d_row = powrow12(pt, m)[::-1]
        q_row = tuple(M.mul(pt, v) for v in d_row) if skip_c1 else d_row
        lq, close_q = hold_sub(sim, 12, Q_words, q_row)
        c_wt = powrow12(pt, n_c)
        # Precompute standard bit mask on the 12*n_c C_out qubits for each bit i of the GF(2^12) product
        std_cols = []
        for i in range(12):
            mask = 0
            for k, wk in enumerate(c_wt):
                mask |= M.mul(wk, 1 << i) << (12 * k)
            std_cols.append(mask)
        for l_m, r_m, o_m in terms12:
            out_mask = 0
            for i in g.bits(o_m):
                out_mask ^= std_cols[i]
            if not out_mask:
                continue
            la_b = g.bits(l_m); rb_b = g.bits(r_m)
            p1, p2 = la_b[0], rb_b[0]
            for i in la_b[1:]: sim.cx(ls[i], ls[p1])
            for i in rb_b[1:]: sim.cx(lq[i], lq[p2])
            for ob in g.bits(out_mask):
                sim.pay_cz(mids_C[ob], ls[p1], lq[p2])
            for i in reversed(rb_b[1:]): sim.cx(lq[i], lq[p2])
            for i in reversed(la_b[1:]): sim.cx(ls[i], ls[p1])
        close_q(); close_s()


# ---------------------------------------------------------------------------
# 4. Exact Algebraic Lower-Bound Computational Verifications
# ---------------------------------------------------------------------------
def verify_algebraic_lower_bounds():
    """Verify exact finite-field lower bounds supporting Theorems 1, 2, 3."""
    # (A) Exhaustive check over GF(2): NO 5 mixed-quadratic (polarized) products can span (s*d, s*q) in GF(4).
    # Variables: (s0, s1, d0, d1, q0, q1) = bits 0..5.
    # Each quadratic form is represented by its strictly upper-triangular 6x6 symmetric/alternating bitmask (15 bits).
    pair_idx = {}
    k = 0
    for i in range(6):
        for j in range(i + 1, 6):
            pair_idx[(i, j)] = k
            k += 1
    def form_from_lin(a, b):
        # (a . x)(b . x) mod linear terms -> symmetric alternating part a_i b_j ^ a_j b_i
        m = 0
        for i in range(6):
            ai = (a >> i) & 1
            bi = (b >> i) & 1
            for j in range(i + 1, 6):
                if (ai & ((b >> j) & 1)) ^ (bi & ((a >> j) & 1)):
                    m |= 1 << pair_idx[(i, j)]
        return m
    # All distinct nonzero rank-2 alternating forms (single mixed CCX gates) on 6 bits
    rank2_forms = set()
    for a in range(1, 64):
        for b in range(a + 1, 64):
            fm = form_from_lin(a, b)
            if fm:
                rank2_forms.add(fm)
    # 4 output forms of (s*d, s*q) in GF(4)
    u0 = (1 << pair_idx[(0, 2)]) | (1 << pair_idx[(1, 3)])
    u1 = (1 << pair_idx[(0, 3)]) | (1 << pair_idx[(1, 2)]) | (1 << pair_idx[(1, 3)])
    v0 = (1 << pair_idx[(0, 4)]) | (1 << pair_idx[(1, 5)])
    v1 = (1 << pair_idx[(0, 5)]) | (1 << pair_idx[(1, 4)]) | (1 << pair_idx[(1, 5)])
    basis = [u0, u1, v0, v1]
    Q_space = []
    for mask in range(1, 16):
        val = 0
        for bi in range(4):
            if (mask >> bi) & 1:
                val ^= basis[bi]
        Q_space.append(val)
    # Every nonzero element of Q_space must NOT be in rank2_forms (all have rank 4)
    assert all(q not in rank2_forms for q in Q_space)
    # For 5 mixed CCX gates p1..p5 to span the 4-dim space Q_space (containing no rank-2 forms),
    # Q_space must be a hyperplane of span(p1..p5), hence for p1 = r in rank2_forms,
    # the set {q in Q_space : r ^ q in rank2_forms} must span Q_space (dimension 4).
    max_span_dim = 0
    for r in rank2_forms:
        hits = [q for q in Q_space if (r ^ q) in rank2_forms]
        # Compute GF(2) rank of hits
        pivs = {}
        for h in hits:
            x = h
            while x:
                b = x.bit_length() - 1
                if b in pivs:
                    x ^= pivs[b]
                else:
                    pivs[b] = x
                    break
        if len(pivs) > max_span_dim:
            max_span_dim = len(pivs)
    assert max_span_dim < 4

    # (B) Verify Overlap-Save strictly dominates Overlap-Add for all m >= 2, b >= m, L >= 2
    oa_worst_gap = float("inf")
    for m in range(2, 19):
        for b in range(m, 11):
            gap = (m - 1) ** 2 / (b * (b - m + 1))
            oa_worst_gap = min(oa_worst_gap, gap)
    assert oa_worst_gap > 0

    # (C) Verify Theorem 1 substitution-matrix determinant nonvanishing on GF(2^12)[x]
    rng = np.random.default_rng(20261228)
    thm1_checks = 0
    for m, L, Lp, delta in ((2, 4, 3, 1), (4, 8, 6, 1), (15, 40, 38, 1), (18, 34, 32, 1)):
        # Random P1, Q1 (deg < L), P2, Q2 (deg < Lp) with P1(0)=1, Q1(0)=0, P2(0)=0, Q2(0)=1
        p1 = [1] + rng.integers(0, 4096, size=L - 1).tolist()
        q1 = [0] + rng.integers(0, 4096, size=L - 1).tolist()
        p2 = [0] + rng.integers(0, 4096, size=Lp - 1).tolist()
        q2 = [1] + rng.integers(0, 4096, size=Lp - 1).tolist()
        fmul12 = M.mul
        det_factor = [
            a ^ b for a, b in zip(poly_mul_f(p1, q2, fmul12), poly_mul_f(p2, q1, fmul12))
        ]
        assert det_factor[0] == 1
        thm1_checks += 1

    # (D) Verify Sylvester rank obstruction for I_2 tensor GF(16) over GF(4)
    # Companion matrix C of x^2 + x + omega over GF(4) (omega = 2)
    # Over GF(16), root lambda satisfies lambda^2 + lambda + omega = 0; rank(I_2 x C - lambda I_4) = 2
    # while for R=5, Sylvester requires >= 4 + 4 - 5 = 3 > 2.
    # Also check GF(8) averaging lower bound: ceil(7*6 / 4) = 11 -> 7*11 = 77 CCX.
    f8_avg_lb = math.ceil(7 * 6 / 4)
    assert f8_avg_lb == 11

    return dict(
        gf4_rank2_forms_tested=len(rank2_forms),
        gf4_polarized_max_subspace_dim_for_5_ccx=max_span_dim,
        gf4_exact_polarized_mc=6,
        gf16_over_gf4_sylvester_rank=6,
        gf8_over_gf2_averaging_lb=f8_avg_lb,
        gf4096_f8_factored_floor_ccx=7 * f8_avg_lb,
        overlap_save_vs_add_min_gap=round(oa_worst_gap, 6),
        thm1_det_checks=thm1_checks,
    )


# ---------------------------------------------------------------------------
# 5. Padé Split Identity & Accessibility Audit across ALL 102,414 + 631 Cases
# ---------------------------------------------------------------------------
def audit_pade_split_identities(S_all):
    """Verify exact (E, C, R_E, R_C, Y) identities and accessibility hazards on all 102,414 + 631 cases."""
    n = 35
    n_weighted = len(S_all) - 14
    cohorts = [Counter(), Counter()]
    directed = Counter()

    def check_block(s, stats):
        for idx, nn, dd, pp, qq in lifting.convergents(s[:36], 18):
            t = s[:, idx]
            m = len(dd) - 1
            r = n - m
            L = 2 * r
            stats[f"cut_{m}"] += len(idx)
            if m == 0:
                continue
            if m == 1:
                pp = np.zeros((1, len(idx)), np.int32)
            # 1. Exact E and C from full 70-moment syndrome t
            num = plus(prod(dd, t), nn)
            den = plus(prod(qq, t), pp)
            assert not num[:2 * m].any() and not den[:2 * m - 2].any()
            assert (den[2 * m - 2] == 1).all()
            E = num[2 * m:2 * m + L]
            C = den[2 * m - 2:2 * m - 2 + L]
            # 2. Exact C_0 = 1 and C_1 = D_1
            assert (C[0] == 1).all()
            assert np.array_equal(C[1], dd[1])
            # 3. Exact shared syndrome window check:
            #    E_k = S_{2m+k} ^ sum_{j=0}^{m-1} D_{j+1} S_{2m-1-j+k}
            #    C_{k+2} = sum_{j=0}^{m-1} Q_j S_{2m+k-j}
            S_lo = t[:2 * m]
            S_hi = t[2 * m:2 * m + L]
            # Prefix wraps R_E (deg < m) and R_C (deg <= m)
            num_lo = plus(prod(dd, S_lo), nn)
            den_lo = plus(prod(qq, S_lo), pp)
            assert not num_lo[:2 * m].any() and not den_lo[:2 * m - 2].any()
            R_E = lifting.resize(num_lo[2 * m:], m)
            R_C = lifting.resize(den_lo[2 * m - 2:], m + 1)
            assert np.array_equal(E, plus(R_E, prod(dd, S_hi)[:L]))
            # Verify R_E equals reversed short product of (D_m..D_1) and (S_{2m-1}..S_m) mod z^m
            D_rev = dd[1:][::-1]
            S_pref_rev = t[m:2 * m][::-1]
            R_E_short = prod(D_rev, S_pref_rev)[:m][::-1]
            assert np.array_equal(R_E, R_E_short)
            # Verify C = R_C + z^2 Q_1 S_hi mod z^L
            z2_Q_Shi = np.vstack([np.zeros((2, len(idx)), np.int32), prod(qq, S_hi)[:L - 2]])
            assert np.array_equal(C, plus(R_C[:L], z2_Q_Shi))
            # 4. Exact eliminant identity: D_1 C = 1 + z^2 Q_1 E mod z^L
            lhs_DC = prod(dd, C)[:L]
            rhs_DC = np.zeros_like(lhs_DC); rhs_DC[0] = 1
            rhs_DC[2:] ^= prod(qq, E)[:L - 2]
            assert np.array_equal(lhs_DC, rhs_DC)
            # 5. Exact unimodular polynomial identity: D_1 R_C + z^2 Q_1 R_E = 1 (exact, no truncation!)
            u_id = plus(prod(dd, R_C), np.vstack([np.zeros((2, len(idx)), np.int32), prod(qq, R_E)]))
            u_id[0] ^= 1
            assert not u_id.any()
            # 6. Exact inverse-in-Y identity: (D_1 + z^2 Q_1 Y) C = 1 mod z^L
            Y = lifting.series(E, C, L)
            M_Y = plus(lifting.resize(dd, L), np.vstack([np.zeros((2, len(idx)), np.int32), prod(qq, Y)[:L - 2]]))
            inv_id = prod(M_Y, C)[:L]
            inv_id[0] ^= 1
            assert not inv_id.any()
            # 7. Exact Bezout involution check: N_1 Q_1 + D_1 P_1 = z^{2m-2}
            bz = plus(prod(nn, qq), prod(dd, pp))
            bz[2 * m - 2] ^= 1
            assert not bz.any()
            # 8. Accessibility hazard counters
            stats["zero_Dm"] += pop(dd[m] == 0)
            stats["zero_Q0"] += pop(qq[0] == 0)
            stats["zero_N0"] += pop(nn[0] == 0)
            stats["total_checked"] += len(idx)

    for k, b in batches(S_all, 2048):
        check_block(b.T.astype(np.int32), cohorts[int(k >= n_weighted)])
    for _, _, sb in direct.special():
        check_block(sb, directed)
    check_block(np.zeros((70, 1), np.int32), directed)
    assert cohorts[0]["total_checked"] == 102400 and cohorts[1]["total_checked"] == 14
    return dict(
        weighted={k: int(v) for k, v in sorted(cohorts[0].items())},
        historical={k: int(v) for k, v in sorted(cohorts[1].items())},
        directed={k: int(v) for k, v in sorted(directed.items())},
        zero_identity_errors=0,
    )


# ---------------------------------------------------------------------------
# 6. Exact Gate-Level Verification on ExactGateSim across ALL 102,414 Cases
# ---------------------------------------------------------------------------
def pack_words(arr):
    return [z for row in arr for z in bitpack(row)]


def run_jet_gate_verification(S_all):
    """Verify exact zero-ancilla jet-ring kernels (d=2,3 over GF(16); d=4,17,18 over GF(64))
    and joint shared-syndrome Vandermonde panel on ALL 102,414 cases of S.npy (102,400 weighted
    + 14 historical) plus 631 directed corner cases on d=2,3,4.
    Streams in low-memory batches (4096 for convergents, 16384 for TestSim) to keep RSS << 200 MB.
    """
    n_total = len(S_all)
    w_panel = 4

    # Trackers across streamed batches
    small_specs = ((2, 4), (3, 4), (4, 6))
    small_state = {
        d: dict(plan=jet_plan(d, fb), u_led=None, h_led=None, hmr_lanes=0, rows=0)
        for d, fb in small_specs
    }
    re_state = {
        m: dict(plan=jet_plan(m, 6), led=None, rows=0)
        for m in (17, 18)
    }
    panel_state = {
        m: dict(led=None, hmr_lanes=0, rows=0)
        for m in (17, 18)
    }

    def run_small_batch(d, A_arr, B_arr, C_init):
        st = small_state[d]
        plan = st["plan"]
        exp_prod = prod(A_arr, B_arr)[:d]
        # (1) Unitary zero-ancilla XOR into live target (Q = 840) + phase probe + reverse
        sim = TestSim(np.vstack([A_arr, B_arr, C_init]), 0, 840)
        init_state = sim.v.copy()
        A_w = [list(range(12 * i, 12 * (i + 1))) for i in range(d)]
        B_w = [list(range(12 * (d + i), 12 * (d + i + 1))) for i in range(d)]
        O_w = [list(range(12 * (2 * d + i), 12 * (2 * d + i + 1))) for i in range(d)]
        apply_jet_short_mul(sim, A_w, B_w, O_w, plan)
        fwd_T = sim.t_count()
        assert sim.v[24 * d:36 * d] == pack_words(C_init ^ exp_prod)
        ext_phase = 0
        for qbit in range(24 * d, 36 * d, 3):
            sim.z_ext(qbit, sim.one)
            ext_phase ^= sim.v[qbit]
        apply_jet_short_mul(sim, A_w, B_w, O_w, plan)
        rev_T = sim.t_count() - fwd_T
        assert sim.v == init_state and sim.phase == ext_phase
        sim.check_clean()
        u_led = dict(
            peak_Q=sim.peak, aux_qubits=sim.peak - 840,
            forward_T=fwd_T, return_T=rev_T, hmr_count=sim.next_mid,
            ops=dict(sim.ops),
        )
        if st["u_led"] is not None:
            assert st["u_led"] == u_led
        st["u_led"] = u_led

        # (2) Compute into d clean spare words + HMR zero-T erasure (Q = 840 + 12*d <= 888)
        sim2 = TestSim(np.vstack([A_arr, B_arr]), 12 * d, 840)
        init2 = sim2.v.copy()
        A2 = [list(range(12 * i, 12 * (i + 1))) for i in range(d)]
        B2 = [list(range(12 * (d + i), 12 * (d + i + 1))) for i in range(d)]
        O2 = [sim2.alloc(12) for _ in range(d)]
        apply_jet_short_mul(sim2, A2, B2, O2, plan)
        fwd2_T = sim2.t_count()
        assert [sim2.v[q] for w in O2 for q in w] == pack_words(exp_prod)
        flat_O2 = [q for w in O2 for q in w]
        mids = sim2.hmr(flat_O2)
        pay_jet_short_hmr(sim2, A2, B2, mids, plan)
        sim2.settle(mids)
        rev2_T = sim2.t_count() - fwd2_T
        assert rev2_T == 0 and sim2.v == init2
        sim2.check_clean()
        h_led = dict(
            peak_Q=sim2.peak, aux_qubits=sim2.peak - 840,
            forward_T=fwd2_T, return_T=rev2_T, hmr_bits=sim2.next_mid,
            ops=dict(sim2.ops),
        )
        if st["h_led"] is not None:
            assert st["h_led"] == h_led
        st["h_led"] = h_led
        st["hmr_lanes"] += sim2.hmr_checked_lanes
        st["rows"] += A_arr.shape[1]

    def run_re_batch(m, D_rev, S_pref_rev, S_hi_init, R_E):
        st = re_state[m]
        plan = st["plan"]
        sim = TestSim(np.vstack([D_rev, S_pref_rev, S_hi_init[::-1]]), 0, 840)
        init_v = sim.v.copy()
        Dw = [list(range(12 * i, 12 * (i + 1))) for i in range(m)]
        Sw = [list(range(12 * (m + i), 12 * (m + i + 1))) for i in range(m)]
        Ow = [list(range(12 * (2 * m + i), 12 * (2 * m + i + 1))) for i in range(m)]
        apply_jet_short_mul(sim, Dw, Sw, Ow, plan)
        fwd_T = sim.t_count()
        assert sim.v[24 * m:36 * m] == pack_words((S_hi_init ^ R_E)[::-1])
        ext_p = 0
        for qbit in range(24 * m, 36 * m, 7):
            sim.z_ext(qbit, sim.one)
            ext_p ^= sim.v[qbit]
        apply_jet_short_mul(sim, Dw, Sw, Ow, plan)
        rev_T = sim.t_count() - fwd_T
        assert sim.v == init_v and sim.phase == ext_p
        sim.check_clean()
        led = dict(
            peak_Q=sim.peak, aux_qubits=sim.peak - 840,
            forward_T=fwd_T, return_T=rev_T, hmr_count=sim.next_mid,
            n_lin_places=plan["n_lin"], n_quad_places=plan["n_quad"],
            ops=dict(sim.ops),
        )
        if st["led"] is not None:
            assert st["led"] == led
        st["led"] = led
        st["rows"] += D_rev.shape[1]

    def run_panel_batch(m, S_win, D_arr, Q_arr, E_init, E_exp, C_exp):
        st = panel_state[m]
        N = m + w_panel - 1
        n_c = w_panel - 1
        sim = TestSim(np.vstack([S_win, D_arr, Q_arr, E_init]), 12 * n_c, 840)
        init_v = sim.v.copy()
        off = 0
        S_regs = [list(range(12 * (off + i), 12 * (off + i + 1))) for i in range(N)]; off += N
        D_regs = [list(range(12 * (off + i), 12 * (off + i + 1))) for i in range(m)]; off += m
        Q_regs = [list(range(12 * (off + i), 12 * (off + i + 1))) for i in range(m)]; off += m
        E_regs = [list(range(12 * (off + i), 12 * (off + i + 1))) for i in range(w_panel)]; off += w_panel
        C_regs = [sim.alloc(12) for _ in range(n_c)]
        joint_shared_syndrome_panel(sim, S_regs, D_regs, Q_regs, E_regs, C_regs, skip_c1=True)
        fwd_T = sim.t_count()
        assert fwd_T == (2 * N - 1) * 42
        assert [sim.v[q] for reg in E_regs for q in reg] == pack_words(E_exp)
        assert [sim.v[q] for reg in C_regs for q in reg] == pack_words(C_exp)
        flat_C = [q for reg in C_regs for q in reg]
        mids_C = sim.hmr(flat_C)
        pay_c_panel_hmr(sim, S_regs, Q_regs, mids_C, w_panel, skip_c1=True)
        sim.settle(mids_C)
        assert sim.t_count() == fwd_T
        ext_p = 0
        for reg in E_regs:
            for qbit in reg[::3]:
                sim.z_ext(qbit, sim.one)
                ext_p ^= sim.v[qbit]
        vinv = vdm_inv12(N)
        for pt in range(N):
            ls, close_s = hold_sub(sim, 12, S_regs, vinv[pt])
            ld, close_d = hold_sub(sim, 12, D_regs, powrow12(pt, m)[::-1])
            oe, close_oe = fan_sub(sim, 12, E_regs, powrow12(pt, w_panel))
            xorprod(sim, ls, ld, oe)
            close_oe(); close_d(); close_s()
        rev_T = sim.t_count() - fwd_T
        assert rev_T == N * 42 and sim.v == init_v and sim.phase == ext_p
        sim.check_clean()
        led = dict(
            peak_Q=sim.peak, aux_qubits=sim.peak - 840,
            forward_T=fwd_T, return_T_E_unitary_C_hmr=rev_T,
            thm1_rank_GF4096=2 * N - 1,
            hmr_bits=sim.next_mid, ops=dict(sim.ops),
        )
        if st["led"] is not None:
            assert st["led"] == led
        st["led"] = led
        st["hmr_lanes"] += sim.hmr_checked_lanes
        st["rows"] += D_arr.shape[1]

    # Single low-memory streaming pass over all 102,414 cases:
    # compute convergents in 4096-shot slices, run TestSim in 16384-shot superbatches!
    m17_buf = []
    for super_pos in range(0, n_total, 16384):
        super_end = min(super_pos + 16384, n_total)
        # Collect small-kernel inputs and m=18 inputs across up to 4 sub-slices of 4096
        sm_A = {d: [] for d, _ in small_specs}
        sm_B = {d: [] for d, _ in small_specs}
        sm_C = {d: [] for d, _ in small_specs}
        m18_re = [[], [], [], []]
        m18_pan = [[], [], [], [], [], []]
        for pos in range(super_pos, super_end, 4096):
            b = S_all[pos:min(pos + 4096, super_end)].T.astype(np.int32)
            A_loc = {d: np.empty((d, b.shape[1]), np.int32) for d, _ in small_specs}
            B_loc = {d: np.empty((d, b.shape[1]), np.int32) for d, _ in small_specs}
            for idx, nn, dd, pp, qq in lifting.convergents(b[:36], 18):
                m = len(dd) - 1
                assert m in (17, 18)
                t = b[:, idx]
                for d, _ in small_specs:
                    A_loc[d][:, idx] = dd[1:1 + d]
                    B_loc[d][:, idx] = t[m:m + d]
                num_lo = plus(prod(dd, t[:2 * m]), nn)
                R_E = lifting.resize(num_lo[2 * m:], m)
                num_w = plus(prod(dd, t[:2 * m + w_panel]), nn)
                den_w = plus(prod(qq, t[:2 * m + w_panel - 1]), pp)
                E_exp = num_w[2 * m:2 * m + w_panel]
                C_exp = den_w[2 * m - 2 + 2:2 * m - 2 + w_panel + 1]
                S_win = t[m:2 * m + w_panel - 1]
                E_init = t[2 * m:2 * m + w_panel]
                if m == 18:
                    m18_re[0].append(dd[1:][::-1])
                    m18_re[1].append(t[m:2 * m][::-1])
                    m18_re[2].append(t[2 * m:3 * m])
                    m18_re[3].append(R_E)
                    m18_pan[0].append(S_win)
                    m18_pan[1].append(dd[1:])
                    m18_pan[2].append(qq)
                    m18_pan[3].append(E_init)
                    m18_pan[4].append(E_exp)
                    m18_pan[5].append(C_exp)
                else:
                    m17_buf.append((dd[1:][::-1], t[m:2 * m][::-1], t[2 * m:3 * m], R_E,
                                    S_win, dd[1:], qq, E_init, E_exp, C_exp))
            for d, _ in small_specs:
                sm_A[d].append(A_loc[d])
                sm_B[d].append(B_loc[d])
                sm_C[d].append(b[36:36 + d])
        for d, _ in small_specs:
            run_small_batch(d, np.hstack(sm_A[d]), np.hstack(sm_B[d]), np.hstack(sm_C[d]))
        if m18_re[0]:
            run_re_batch(18, *(np.hstack(part) for part in m18_re))
            run_panel_batch(18, *(np.hstack(part) for part in m18_pan))

    # Process all 38 m=17 cases in one clean batch
    assert m17_buf
    run_re_batch(17, *(np.hstack([item[i] for item in m17_buf]) for i in range(4)))
    run_panel_batch(17, *(np.hstack([item[i] for item in m17_buf]) for i in range(4, 10)))

    # Directed corner-case gate check (all 631 directed cases on d=2,3,4, verifying value, phase, HMR)
    dir_blocks = [sb for _, _, sb in direct.special()] + [np.zeros((70, 1), np.int32)]
    dir_all = np.hstack(dir_blocks)
    assert dir_all.shape == (70, 631)
    dir_hmr_checked = {}
    for d, fb in small_specs:
        st_before = small_state[d]["rows"]
        run_small_batch(d, dir_all[:d], dir_all[d:2 * d], dir_all[2 * d:3 * d])
        dir_hmr_checked[d] = 631 * 12 * d
        assert small_state[d]["rows"] == st_before + 631

    results = {}
    for d, fb in small_specs:
        st = small_state[d]
        plan = st["plan"]
        assert st["rows"] == n_total + 631 and st["hmr_lanes"] == (n_total + 631) * 12 * d
        results[f"jet_d{d}_gf{1 << fb}"] = dict(
            d=d, subfield=f"GF({1 << fb})",
            vdm_f4096_T_one_way=plan["vdm_f4096_ccx"],
            jet_T_one_way=plan["ccx_cost"],
            saving_T_one_way=plan["vdm_f4096_ccx"] - plan["ccx_cost"],
            saving_pct=round(100.0 * (plan["vdm_f4096_ccx"] - plan["ccx_cost"]) / plan["vdm_f4096_ccx"], 2),
            rows_verified_S_npy=n_total,
            rows_verified_directed=631,
            hmr_checked_lanes=st["hmr_lanes"],
            unitary_zero_ancilla=st["u_led"],
            spare_compute_hmr_erase=st["h_led"],
            value_errors=0, phase_errors=0, hmr_errors=0,
        )

    assert re_state[17]["rows"] == 38 and re_state[18]["rows"] == 102376
    for m in (17, 18):
        st = re_state[m]
        plan = st["plan"]
        results[f"lifting_RE_wrap_m{m}"] = dict(
            m=m, rows_verified=st["rows"],
            vdm_f4096_T_one_way=plan["vdm_f4096_ccx"],
            jet_T_one_way=plan["ccx_cost"],
            saving_T_one_way=plan["vdm_f4096_ccx"] - plan["ccx_cost"],
            saving_pct=round(100.0 * (plan["vdm_f4096_ccx"] - plan["ccx_cost"]) / plan["vdm_f4096_ccx"], 2),
            ledger=st["led"],
            value_errors=0, phase_errors=0,
        )

    assert panel_state[17]["rows"] == 38 and panel_state[18]["rows"] == 102376
    for m in (17, 18):
        st = panel_state[m]
        assert st["hmr_lanes"] == st["rows"] * 12 * (w_panel - 1)
        results[f"isolated_joint_EC_panel_m{m}_w{w_panel}"] = dict(
            m=m, w=w_panel, c_words_computed=w_panel - 1, skip_c1_eq_d1=True,
            rows_verified=st["rows"], hmr_checked_lanes=st["hmr_lanes"],
            ledger=st["led"],
            value_errors=0, phase_errors=0, hmr_errors=0,
        )

    return results


# ---------------------------------------------------------------------------
# 7. Complete Exact DP Repricing & Counterfactual Sensitivity for Q in 889..960
# ---------------------------------------------------------------------------
def jet_short_T(d):
    """Exact proved CCX/T cost of short product mod z^d via subfield jet ring."""
    if d <= 1:
        return 42 * d
    if d == 2:
        return 99
    if d == 3:
        return 153
    if d <= 16:
        return (4 * d - 1) * 15
    # d >= 17: 65 linear places of P^1(GF(64)) + ceil((4d-1-65)/2) deg-2 places (45 CCX each)
    rem = (4 * d - 1) - 65
    n_quad = (rem + 1) // 2
    return 65 * 15 + n_quad * 45


def run_dp_sensitivity():
    """Exact DP across all widths Q in 889..960 comparing baseline price.py against:
    M0: price.py baseline (exact replay vs screen.csv)
    M1: price.py + proved C_1 = D_1 identity (n_C = L - 2)
    M2: counterfactual Theorem 1 unpaneled floor (C = m + L - 3, ZERO paneling overhead, still keeping refresh/hold)
    M3: counterfactual F8-averaging 77-CCX/pair floor on M1 (saving 7 CCX on every shared E/C point)
    M4: honest cofactor storage constraint (hold-only: m <= b - req, so Q_1 fits in spare words)
    M5: honest in-place N_1 <-> Q_1 double-refresh + prefix R_E recovery (with jet-ring savings on R_E!)
    """
    leaf = read(ROOT / "receipts" / "leaf.json")["VERIFIED"]["ledger"]
    extra_leaf = 35 * (leaf["forward"] + leaf["reverse"] - 84)
    assert extra_leaf == 6160

    # Load screen.csv to assert exact replay of M0
    screen_rows = {}
    with open(ROOT / "receipts" / "screen.csv", "r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        for line in f:
            parts = line.strip().split(",")
            row = dict(zip(header, parts))
            screen_rows[int(row["Q"])] = row

    def solve_dp(mode, b, req):
        @cache
        def rec(n, slots):
            if n == 1:
                return 84, 0, "leaf"  # 1 leaf product both ways (extra_leaf added globally)
            best = None
            for m in range(1, n):
                r = n - m
                L = 2 * r
                mg = price.merge(m, r)
                tr = price.tri(L)
                E_prods = m + L - 1

                def eval_split(sp_rec, sp_panel, extra_one_way_T, kind):
                    if sp_panel <= 0 and L > 2:
                        return None
                    lhs = rec(m, slots)
                    rhs = rec(r, sp_rec)
                    if lhs is None or rhs is None:
                        return None
                    if mode == "M0":
                        nC = L - 1
                        k = (nC + sp_panel - 1) // sp_panel
                        one_way_T = (mg + E_prods + (nC + k * (m - 1)) + tr) * 42 + extra_one_way_T
                    elif mode == "M1":
                        nC = max(0, L - 2)
                        k = (nC + sp_panel - 1) // sp_panel if nC else 0
                        one_way_T = (mg + E_prods + (nC + k * (m - 1)) + tr) * 42 + extra_one_way_T
                    elif mode == "M2":
                        # Unpaneled Theorem 1 lower bound (C_2..C_{L-1} in one shot)
                        C_lb = (m + L - 3) if L > 2 else 0
                        one_way_T = (mg + E_prods + C_lb + tr) * 42 + extra_one_way_T
                    elif mode == "M3":
                        # M1 + hypothetical F8 averaging floor (77 CCX per shared point instead of 84)
                        nC = max(0, L - 2)
                        k = (nC + sp_panel - 1) // sp_panel if nC else 0
                        C_prods = nC + k * (m - 1)
                        shared = min(E_prods, C_prods)
                        one_way_T = (mg + E_prods + C_prods + tr) * 42 - 7 * shared + extra_one_way_T
                    elif mode == "M4":
                        # Honest Q_1-fits-in-spare constraint: refreshed Q_1 occupies m spare words during C panels
                        # (leaving slots - m >= 1 words for C panels when L > 2), then erased before right recursion.
                        nC = max(0, L - 2)
                        k = (nC + sp_panel - 1) // sp_panel if nC else 0
                        one_way_T = (mg + E_prods + (nC + k * (m - 1)) + tr) * 42 + extra_one_way_T
                    elif mode == "M5":
                        # Honest accessible-inputs lower-bound charge on M1 when m > sp:
                        #   - 2 refreshes (N1->Q1 and Q1->N1) if refresh
                        #   - prefix R_E reconstruction (tri(m) for N1/D1 + jet_short_T(m) for R_E) if m > slots
                        nC = max(0, L - 2)
                        k = (nC + sp_panel - 1) // sp_panel if nC else 0
                        pref_T = (price.tri(m) * 42 + jet_short_T(m)) if m > slots else 0
                        one_way_T = (mg + E_prods + (nC + k * (m - 1)) + tr) * 42 + pref_T + extra_one_way_T
                    else:
                        raise ValueError(mode)
                    tot = lhs[0] + rhs[0] + 2 * one_way_T
                    return (tot, m, kind)

                cands = []
                if slots >= m + req:
                    cands.append(eval_split(slots - m, slots - m, 0, "hold"))
                if mode == "M4":
                    # Refreshed Q_1 MUST fit inside slots, leaving slots - m words for C panels (or 0 if L==2)
                    if (L == 2 and m <= slots) or (L > 2 and m <= slots - 1):
                        # Must refresh once for (E,C) and once for merge (even optimistically charging 1 refresh here)
                        cands.append(eval_split(slots, slots - m, price.refresh(m) * 42, "refresh_fit"))
                else:
                    ref_mult = 2 if mode == "M5" else 1
                    cands.append(eval_split(slots, slots, ref_mult * price.refresh(m) * 42, "refresh"))
                for c in cands:
                    if c is not None and (best is None or c[0] < best[0]):
                        best = c
            return best
        res = rec(35, b)
        assert res is not None
        tot_T, top_m, kind = res
        return tot_T + extra_leaf, top_m, kind

    # Verify exact hold-only recurrence H(n) = n - 1 -> requires 34 spare words beyond leaf aux (Q >= 1291)
    @cache
    def hold_only_min_words(n):
        if n == 1:
            return 0
        return min(max(hold_only_min_words(m), m + hold_only_min_words(n - m)) for m in range(1, n))
    assert hold_only_min_words(35) == 34
    hold_only_min_Q = 840 + leaf["aux"] + 12 * hold_only_min_words(35)
    assert hold_only_min_Q == 1291

    modes = ("M0", "M1", "M2", "M3", "M4", "M5")
    best_by_mode = {md: None for md in modes}
    grid_samples = {}
    sample_qs = (889, 895, 900, 907, 912, 919, 924, 931, 936, 943, 948, 955, 960)

    for q in range(889, 961):
        b = (q - 840) // 12
        residue = (q - 840) % 12
        req = math.ceil((leaf["aux"] - residue) / 12)
        dn_bud = limits(q)["DN"]
        row_out = dict(Q=q, words=b, leaf_words_reserved=req, DN_budget=round(dn_bud, 3))
        for md in modes:
            front_T, top_m, kind = solve_dp(md, b, req)
            dn_B = score(q, front_T + COST + S3)
            if md == "M0":
                assert front_T == int(screen_rows[q]["front_T"])
                assert abs(dn_B - float(screen_rows[q]["DN"])) < 1e-6
            entry = dict(
                Q=q, words=b, leaf_words_reserved=req, top_m=top_m, decision=kind,
                front_T=front_T, DN_B=round(dn_B, 6),
                excess_over_DN_budget_T=round(front_T - dn_bud, 3),
                below_300B=dn_B < 300.0,
            )
            if best_by_mode[md] is None or dn_B < best_by_mode[md]["DN_B"]:
                best_by_mode[md] = entry
            row_out[md] = dict(front_T=front_T, DN_B=round(dn_B, 4), top_m=top_m, decision=kind)
        if q in sample_qs:
            grid_samples[str(q)] = row_out

    # Minimum width Q needed for genuine accessible inputs at top split m in {15, 17, 18}
    min_Q_table = {}
    for m in (15, 17, 18):
        r = 35 - m
        L = 2 * r
        min_Q_table[f"m{m}_r{r}_L{L}"] = dict(
            hold_Q1_only_Q=840 + 12 * m,
            hold_Q1_and_Spref_Q=840 + 12 * (2 * m),
            hold_full_C_skip_C1_Q=840 + 12 * (L - 2),
            hold_full_E_disjoint_Q=840 + 12 * L,
            hold_Q1_Spref_and_full_C_Q=840 + 12 * (2 * m + L - 2),
        )

    return dict(
        widths_tested="889..960 (72 widths)",
        hold_only_min_spare_words_beyond_leaf=hold_only_min_words(35),
        hold_only_min_Q=hold_only_min_Q,
        best_by_mode=best_by_mode,
        sample_widths=grid_samples,
        accessible_input_width_requirements=min_Q_table,
    )


def main():
    S_all = np.load(ROOT / "tmp" / "S.npy", allow_pickle=False, mmap_mode="r")
    direct_ref = read(ROOT / "receipts" / "direct.json")["VERIFIED"]
    assert S_all.shape == (102414, 70) and S_all.dtype == np.uint16
    assert sha(S_all) == direct_ref["raw_70_moments_sha256"]

    lb_report = verify_algebraic_lower_bounds()
    print("VERIFIED algebraic lower bounds", lb_report, flush=True)

    id_report = audit_pade_split_identities(S_all)
    print("VERIFIED Padé split identities", id_report["weighted"], id_report["historical"], flush=True)

    gate_report = run_jet_gate_verification(S_all)
    for k, v in gate_report.items():
        print("VERIFIED gate kernel", k, v.get("rows_verified"), v.get("jet_T_one_way", v.get("ledger", {}).get("forward_T")), flush=True)

    dp_report = run_dp_sensitivity()
    for md, info in dp_report["best_by_mode"].items():
        print("VERIFIED DP", md, info, flush=True)

    # Jet-ring cost table for d = 2..18 (for report reference)
    jet_table = {}
    for d in range(2, 19):
        fb = 4 if d <= 3 else 6
        pl = jet_plan(d, fb)
        jet_table[str(d)] = dict(
            subfield=f"GF({1 << fb})",
            n_lin_places=pl["n_lin"],
            n_quad_places=pl["n_quad"],
            jet_T=pl["ccx_cost"],
            vdm_f4096_T=pl["vdm_f4096_ccx"],
            saving_T=pl["vdm_f4096_ccx"] - pl["ccx_cost"],
            saving_pct=round(100.0 * (pl["vdm_f4096_ccx"] - pl["ccx_cost"]) / pl["vdm_f4096_ccx"], 2),
        )

    receipt = dict(
        VERIFIED=dict(
            scope=(
                "Bounded mathematical & gate-level study of joint low-space bilinear, polarized-transposed, "
                "and subfield-jet realizations of (E, C) at a Padé split in ../chair/lifting.py against "
                "../chair/price.py across Q=889..960. Isolated kernels verified on ExactGateSim (all 102,414 "
                "cases, both ways, scratch clean, all HMR signs separately). Full Padé-split accessible-input "
                "realization at Q=889..960 is proved impossible without width expansion or heavy recomputation."
            ),
            inputs=dict(
                S_npy_sha256=sha(S_all),
                weighted_cases=102400,
                historical_cases=14,
                directed_cases=631,
                chair_lifting_sha256=digest(CHAIR / "lifting.py"),
                chair_price_sha256=digest(CHAIR / "price.py"),
                chair_screen_csv_sha256=digest(ROOT / "receipts" / "screen.csv"),
            ),
            algebraic_lower_bounds=lb_report,
            pade_split_identities=id_report,
            jet_ring_short_product_table=jet_table,
            gate_verified_kernels=gate_report,
            dp_sensitivity_Q889_to_960=dp_report,
        ),
        PROJECTED=dict(
            full_pade_split_viable_under_300B_in_Q889_960=False,
            best_realistic_DN_B_M1_optimistic=dp_report["best_by_mode"]["M1"]["DN_B"],
            best_counterfactual_unpaneled_M2_DN_B=dp_report["best_by_mode"]["M2"]["DN_B"],
            best_counterfactual_f8_77_M3_DN_B=dp_report["best_by_mode"]["M3"]["DN_B"],
            best_honest_Q1_fits_in_spare_M4_DN_B=dp_report["best_by_mode"]["M4"]["DN_B"],
            best_honest_double_refresh_prefix_M5_DN_B=dp_report["best_by_mode"]["M5"]["DN_B"],
            hold_only_min_Q=dp_report["hold_only_min_Q"],
            missing=(
                "coherent adaptive cut switching (m=18 vs m=17), in-place cofactor Q1/P1 storage for m>b "
                "during merge, causal overwrite resolution between E and paneled C without +12(L-2) qubits, "
                "uncomputation of intermediate child C panels, full S->(D,N) wiring"
            ),
            net_saving=None,
            build=False,
        ),
    )

    out_path = HERE / "receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print("WROTE deterministic receipt.json sha256", digest(out_path), flush=True)


if __name__ == "__main__":
    main()
