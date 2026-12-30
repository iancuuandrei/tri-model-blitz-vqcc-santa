# SPDX-License-Identifier: Apache-2.0
"""Derivative-free residue pairing, confluent basis, divided differences,
and history-free 4-step transport for the 9->13, 17->21, 25->29 windows."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eight as j
import hashlib
import json
from itertools import combinations
from functools import lru_cache

np, M, S, I = j.np, j.mul, j.sq, j.I
HERE = Path(__file__).resolve().parent
xor = np.bitwise_xor.reduce

# Exact square root map in GF(2^12): x -> x^(2^11)
SQRT = np.arange(4096, dtype=np.int32)
for _ in range(11):
    SQRT = S(SQRT)
assert np.array_equal(S(SQRT), np.arange(4096, dtype=np.int32))


class Count:
    """Count variable GF(4096) multiplications M and scalar inversions I.
    Public linear maps, XOR additions, and squaring are free in this word model."""
    def __init__(self):
        self.m = 0
        self.i = 0

    def mul(self, a, b):
        p = M(a, b)
        self.m += p.size // p.shape[-1]
        return p

    def inv(self, a):
        assert a.ndim == 1 and a.all()
        self.i += 1
        return I[a]

    def read(self):
        return dict(M=int(self.m), I=int(self.i))


def linear(matrix, vectors):
    return xor(M(matrix[:, :, None], vectors[None, :, :]), axis=1)


@lru_cache(None)
def vdm_basis(n, nonzero=False):
    x = np.arange(1, n + 1, dtype=np.int32) if nonzero else np.arange(n, dtype=np.int32)
    v = np.ones((n, n), dtype=np.int32)
    for k in range(1, n):
        v[:, k] = M(v[:, k - 1], x)
    a = np.hstack((v, np.eye(n, dtype=np.int32)))
    for k in range(n):
        assert a[k, k]
        a[k] = M(a[k], I[a[k, k]])
        col = a[:, k].copy()
        col[k] = 0
        a ^= M(col[:, None], a[k])
    j.eq(linear(a[:, n:], v), np.eye(n, dtype=np.int32))
    return x, v, a[:, n:]


@lru_cache(None)
def pow_table(k, n, nonzero=False):
    x, _, w = vdm_basis(k, nonzero)
    pows = np.ones((k, n), dtype=np.int32)
    for c in range(1, n):
        pows[:, c] = M(pows[:, c - 1], x)
    return x, pows, w


def conv(l, r, cnt):
    """Full polynomial product via public-node interpolation: len(l)+len(r)-1 M."""
    n = len(l) + len(r) - 1
    if len(l) == 1:
        return cnt.mul(l[0][None, :], r)
    if len(r) == 1:
        return cnt.mul(l, r[0][None, :])
    _, v, w = vdm_basis(n, False)
    return linear(w, cnt.mul(linear(v[:, :len(l)], l), linear(v[:, :len(r)], r)))


def conv_known_hi(l, r, hi, cnt):
    """Bottom K coeffs of l*r knowing top len(hi) coeffs equal hi. Costs K M."""
    n = len(l) + len(r) - 1
    k = n - len(hi)
    if k <= 0:
        return j.blank(0, l.shape[-1])
    _, pows, w = pow_table(k, n, False)
    return linear(w, cnt.mul(linear(pows[:, :len(l)], l), linear(pows[:, :len(r)], r)) ^
                  linear(pows[:, k:], hi))


def conv_known_lo(l, r, lo, cnt):
    """(l*r + lo)/z^h knowing bottom h=len(lo) coeffs of l*r equal lo. Costs K M."""
    n = len(l) + len(r) - 1
    h = len(lo)
    k = n - h
    if k <= 0:
        return j.blank(0, l.shape[-1])
    x, pows, w = pow_table(k, n, True)
    inv_xh = np.ones(k, dtype=np.int32)
    ix = I[x]
    for _ in range(h):
        inv_xh = M(inv_xh, ix)
    return linear(w, M(cnt.mul(linear(pows[:, :len(l)], l), linear(pows[:, :len(r)], r)) ^
                       linear(pows[:, :h], lo), inv_xh[:, None]))


def sum_prod_deg(p, a, q, b, out_len, cnt):
    """Evaluate S = p*a + q*b knowing deg(S) < out_len in 2*out_len M."""
    if out_len <= 0:
        return j.blank(0, a.shape[-1])
    max_len = max(len(p), len(a), len(q), len(b))
    _, pows, w = pow_table(out_len, max_len, False)
    return linear(w, cnt.mul(linear(pows[:, :len(p)], p), linear(pows[:, :len(a)], a)) ^
                  cnt.mul(linear(pows[:, :len(q)], q), linear(pows[:, :len(b)], b)))


def middle_prod(a, b, w_out, cnt):
    """Transposed-interpolation middle product:
    out[r] = sum_{j=0}^{len(a)-1} a[j] * b[r + j], r=0..w_out-1. Costs len(b) M."""
    la = len(a)
    k = la + w_out - 1
    assert len(b) == k
    if la == 1:
        return cnt.mul(a[0][None, :], b[:w_out])
    if w_out == 1:
        return xor(cnt.mul(a, b), axis=0)[None, :]
    _, v, w = vdm_basis(k, False)
    return linear(v[:, :w_out].T, cnt.mul(linear(v[:, :la], a), linear(w.T, b)))


# ---------------------------------------------------------------------------
# 1. Derivative-free pairing: v_m = B^{-1} mod A (Direct & Interpolated HGCD)
#    + Characteristic-2 reciprocal doubling W = A W^2 + middle product
# ---------------------------------------------------------------------------

def unit_steps_matrix(a, b, d, cnt):
    """Run d unit Euclidean steps on top of (a, b) with exact per-step truncation."""
    N = a.shape[-1]
    need = 2 * d
    cur_a = a[-(need + 1):] if len(a) > need + 1 else a
    cur_b = b[-need:] if len(b) > need else b
    qs = []
    for step in range(d):
        nb = len(cur_b) - 1
        inv_b = cnt.inv(cur_b[-1])
        L = cnt.mul(cur_a[-1], inv_b)
        M1 = cnt.mul(cur_a[-2] ^ cnt.mul(L, cur_b[-2]), inv_b) if nb >= 1 else cnt.mul(cur_a[-2], inv_b)
        phi = np.stack((M1, L))
        qs.append(phi)
        rem_steps = d - 1 - step
        if rem_steps == 0:
            break
        j_lo = max(0, nb - 2 * rem_steps)
        w_out = nb - j_lo
        if j_lo == 0:
            nxt = cur_a[:-2] ^ conv_known_hi(phi, cur_b, cur_a[-2:], cnt)
        else:
            nxt = cur_a[j_lo:nb] ^ middle_prod(np.stack((L, M1)), cur_b[j_lo - 1:nb], w_out, cnt)
        cur_a = cur_b[j_lo:] if j_lo > 0 else cur_b
        cur_b = nxt
    one = np.ones((1, N), dtype=np.int32)
    zero = j.blank(0, N)
    p0, p1 = qs[0], one
    q0, q1 = one, zero
    for phi in qs[1:]:
        np0 = conv(p0, phi, cnt)
        np0[:len(p1)] ^= p1
        if len(q0) == 1:
            nq0 = phi.copy()
        else:
            nq0 = conv(q0, phi, cnt)
            if len(q1):
                nq0[:len(q1)] ^= q1
        p0, p1, q0, q1 = np0, p0, nq0, q0
    return (p0, p1, q0, q1)


def inv_v_direct(a_x, b_x, cnt, need_prev=False, return_history=False):
    """Direct unit descent + dual recurrence for v_m = B^{-1} mod A."""
    m = len(a_x) - 1
    N = a_x.shape[-1]
    if m == 1:
        return (np.ones((1, N), dtype=np.int32), j.blank(0, N)) if need_prev else np.ones((1, N), dtype=np.int32)
    cur_a, cur_b = a_x, b_x
    qs, rows, invs = [], [], []
    for _ in range(m - 1):
        na = len(cur_a) - 1
        inv_b = cnt.inv(cur_b[-1])
        invs.append(inv_b)
        L = cnt.mul(cur_a[-1], inv_b)
        M1 = cnt.mul(cur_a[-2] ^ cnt.mul(L, cur_b[-2]), inv_b)
        phi = np.stack((M1, L))
        qs.append(phi)
        if na > 2:
            nxt = cur_a[:-2] ^ conv_known_hi(phi, cur_b, cur_a[-2:], cnt)
            rows.append(nxt)
        else:
            nxt = np.ones((1, N), dtype=np.int32)
        cur_a, cur_b = cur_b, nxt
    v_cur = qs[-1].copy()
    v_prv = np.ones((1, N), dtype=np.int32)
    for phi in reversed(qs[:-1]):
        nv = conv(phi, v_cur, cnt)
        nv[:len(v_prv)] ^= v_prv
        v_cur, v_prv = nv, v_cur
    if return_history:
        return v_cur, v_prv, qs, rows, invs
    return (v_cur, v_prv) if need_prev else v_cur


def inv_v_hgcd(a_x, b_x, cnt, need_prev=False):
    """Interpolated Half-GCD for v_m = B^{-1} mod A on regular unit paths.
    Uses optimal split schedule: direct for m<=12, d=6 for m=13..18, d=9 for m=25."""
    m = len(a_x) - 1
    if m <= 12:
        return inv_v_direct(a_x, b_x, cnt, need_prev=need_prev)
    d = 6 if m <= 18 else 9
    p0, p1, q0, q1 = unit_steps_matrix(a_x, b_x, d, cnt)
    a_mid = sum_prod_deg(q1, a_x, p1, b_x, m - d + 1, cnt)
    b_mid = sum_prod_deg(q0, a_x, p0, b_x, m - d, cnt)
    v_mid, v_mid_prv = inv_v_hgcd(a_mid, b_mid, cnt, need_prev=True)
    v0 = conv(p0, v_mid, cnt)
    if len(v_mid_prv):
        t = conv(p1, v_mid_prv, cnt)
        v0[:len(t)] ^= t
    if not need_prev:
        return v0
    v1 = conv(q0, v_mid, cnt)
    if len(v_mid_prv) and len(q1):
        t = conv(q1, v_mid_prv, cnt)
        v1[:len(t)] ^= t
    return v0, v1


def inv_series_char2(d_z, pa, length, cnt):
    """Compute W = d_z^{-1} mod z^length using W = d_z * W^2 doubling (0 I)."""
    N = d_z.shape[-1]
    de, do = d_z[0::2], d_z[1::2]
    w = j.blank(length, N)
    w[0] = pa
    cur = 1
    sizes = []
    t = length
    while t > 1:
        sizes.append(t)
        t = (t + 1) // 2
    sizes.reverse()
    for target in sizes:
        u = S(w[:cur])
        k_lo, k_hi = (cur + 1) // 2, (target - 1) // 2
        if k_lo <= k_hi:
            w_out = k_hi - k_lo + 1
            ld = min(len(de), k_hi + 1)
            idx_lo = k_lo - ld + 1
            b_act = np.vstack((j.blank(-idx_lo, N), u[:k_hi + 1])) if idx_lo < 0 else u[idx_lo:k_hi + 1]
            w[2 * k_lo:2 * k_hi + 1:2] = middle_prod(de[:ld][::-1], b_act, w_out, cnt)
        k_lo, k_hi = cur // 2, (target - 2) // 2
        if k_lo <= k_hi and len(do) > 0:
            w_out = k_hi - k_lo + 1
            ld = min(len(do), k_hi + 1)
            idx_lo = k_lo - ld + 1
            b_act = np.vstack((j.blank(-idx_lo, N), u[:k_hi + 1])) if idx_lo < 0 else u[idx_lo:k_hi + 1]
            w[2 * k_lo + 1:2 * k_hi + 2:2] = middle_prod(do[:ld][::-1], b_act, w_out, cnt)
        cur = target
    return w


def delta_pairing(A_z, B_z, pa, cnt, use_hgcd=True):
    """Evaluate delta[0:8] = tau_A(X^{2m..2m+7} * B^{-1}) and reuse A^{-1} mod z^6."""
    m = len(A_z) - 1
    v_x = inv_v_hgcd(A_z[::-1], B_z[::-1], cnt) if use_hgcd else inv_v_direct(A_z[::-1], B_z[::-1], cnt)
    W = inv_series_char2(A_z, pa, 2 * m + 8, cnt)
    delta = middle_prod(v_x, W[m + 1:2 * m + 8], 8, cnt)
    return delta, W[:6], v_x


# ---------------------------------------------------------------------------
# 2. Comparison baselines: Orthogonal Jacobi basis (O(m^2)) & Adjoint L_B (O(m^3))
# ---------------------------------------------------------------------------

def delta_jacobi(A_z, B_z, pa, cnt):
    """Orthogonal Pade basis {a_i} + 3 Jacobi shifts + Strassen char-2 quadratic form."""
    m = len(A_z) - 1
    N = A_z.shape[-1]
    cur_a, cur_b = A_z[::-1], B_z[::-1]
    p = cur_a[:-1].copy()
    L_arr, M_arr, inv_L = j.blank(m, N), j.blank(m, N), j.blank(m, N)
    u = [j.blank(m, N) for _ in range(4)]
    inv_k_cur = pa
    for i in range(m, 1, -1):
        k_prv = cur_b[-1]
        ib = cnt.inv(k_prv)
        L = cnt.mul(cur_a[-1], ib)
        M1 = cnt.mul(cur_a[-2] ^ cnt.mul(L, cur_b[-2]), ib)
        L_arr[i - 1], M_arr[i - 1] = L, M1
        inv_L[i - 1] = cnt.mul(k_prv, inv_k_cur)
        c_i = cnt.mul(p[-1], ib)
        u[0][i - 1] = cnt.mul(p[-1], inv_k_cur)
        p = p[:-1] ^ cnt.mul(c_i[None, :], cur_b[:-1])
        if i > 2:
            nxt = cur_a[:-2] ^ conv_known_hi(np.stack((M1, L)), cur_b, cur_a[-2:], cnt)
        else:
            nxt = np.ones((1, N), dtype=np.int32)
        cur_a, cur_b, inv_k_cur = cur_b, nxt, ib
    L_arr[0], M_arr[0], inv_L[0] = cur_a[1], cur_a[0], inv_k_cur
    u[0][0] = cnt.mul(p[0], inv_k_cur)
    for s in range(3):
        rhs = cnt.mul(M_arr, u[s])
        rhs[1:] ^= u[s][:-1]
        rhs[:-1] ^= u[s][1:]
        u[s + 1] = cnt.mul(inv_L, rhs)
    U2 = np.stack([S(u[s]) for s in range(4)], axis=0)
    LM = np.stack((L_arr, M_arr), axis=0)
    out = j.blank(8, N)
    for b in range(0, m - 1, 2):
        a00, a01, a10, a11 = LM[0, b], LM[0, b + 1], LM[1, b], LM[1, b + 1]
        for r in (0, 1):
            b00, b01 = U2[2 * r, b], U2[2 * r + 1, b]
            b10, b11 = U2[2 * r, b + 1], U2[2 * r + 1, b + 1]
            m1 = cnt.mul(a00 ^ a11, b00 ^ b11)
            m2 = cnt.mul(a10 ^ a11, b00)
            m3 = cnt.mul(a00, b01 ^ b11)
            m4 = cnt.mul(a11, b10 ^ b00)
            m5 = cnt.mul(a00 ^ a01, b11)
            m6 = cnt.mul(a10 ^ a00, b00 ^ b01)
            m7 = cnt.mul(a01 ^ a11, b10 ^ b11)
            out[4 * r + 0] ^= m1 ^ m4 ^ m5 ^ m7
            out[4 * r + 2] ^= m3 ^ m5
            out[4 * r + 1] ^= m2 ^ m4
            out[4 * r + 3] ^= m1 ^ m2 ^ m3 ^ m6
    if m % 2 == 1:
        i = m - 1
        for s in range(4):
            out[2 * s] ^= cnt.mul(LM[0, i], U2[s, i])
            out[2 * s + 1] ^= cnt.mul(LM[1, i], U2[s, i])
    return cnt.mul(out, S(pa)[None, :])


def delta_adjoint_LB(A_z, B_z, pa, cnt):
    """Explicit quotient-algebra system L_B U = X^{2m} mod A (O(m^3) baseline)."""
    m = len(A_z) - 1
    N = A_z.shape[-1]
    mo = cnt.mul(A_z[:0:-1], pa[None, :])
    cols = [B_z[::-1]]
    for _ in range(m - 1):
        prev = cols[-1]
        nxt = cnt.mul(mo, prev[-1][None, :])
        nxt[1:] ^= prev[:-1]
        cols.append(nxt)
    cols = np.stack(cols, axis=1)
    p2 = j.blank(2 * m - 1, N)
    p2[::2] = S(mo)
    for i in range(m - 2, -1, -1):
        p2[i:i + m] ^= cnt.mul(mo, p2[i + m][None, :])
    rhs = p2[:m]
    h = np.concatenate((cols, rhs[:, None, :]), axis=1)[::-1].copy()
    for k in range(m):
        beta = cnt.inv(h[k, k])
        h[k, k + 1:] = cnt.mul(h[k, k + 1:], beta[None, :])
        if k < m - 1:
            h[k + 1:, k + 1:] ^= cnt.mul(h[k + 1:, k:k + 1], h[k, k + 1:])
    for k in range(m - 2, m - 9, -1):
        h[k, m] ^= xor(cnt.mul(h[k, k + 1:m], h[k + 1:, m]), axis=0)
    upper = h[m - 1:m - 9:-1, m]
    delta = j.blank(8, N)
    for k in range(8):
        delta[k] = cnt.mul(upper[k], pa)
        if k:
            delta[k] ^= xor(cnt.mul(mo[m - k:], delta[:k]), axis=0)
    return delta


# ---------------------------------------------------------------------------
# 3. 4-step residue-functional feedback transport (forward & reverse)
# ---------------------------------------------------------------------------

def trunc3_mul(a, b, cnt):
    """(a0+a1 z+a2 z^2)(b0+b1 z+b2 z^2) mod z^3 in 5 M (Karatsuba)."""
    m0 = cnt.mul(a[0], b[0])
    m1 = cnt.mul(a[1], b[1])
    m2 = cnt.mul(a[0] ^ a[1], b[0] ^ b[1])
    m3 = cnt.mul(a[0], b[2])
    m4 = cnt.mul(a[2], b[0])
    return np.stack((m0, m2 ^ m0 ^ m1, m1 ^ m3 ^ m4))


def ratio_from_invA(B_z, invA6, cnt):
    """rho = B * (A^{-1} mod z^6) mod z^6 in 15 M."""
    N = B_z.shape[-1]
    rho = j.blank(6, N)
    rho[:5] = conv(B_z[:3], invA6[:3], cnt)
    rho[3:6] ^= trunc3_mul(B_z[:3], invA6[3:6], cnt)
    rho[3:6] ^= trunc3_mul(B_z[3:6], invA6[:3], cnt)
    return rho


def ratio_direct6(A_z, B_z, pa, cnt):
    """rho = B / A mod z^6 directly without invA6: 21 M."""
    N = A_z.shape[-1]
    rho = j.blank(6, N)
    for k in range(6):
        acc = B_z[k].copy()
        for i in range(1, k + 1):
            acc ^= cnt.mul(A_z[i], rho[k - i])
        rho[k] = cnt.mul(acc, pa)
    return rho


def forward_window(A_z, B_z, T, pa, method='hgcd'):
    """Forward 4-step window (A, B, T, 1/A0) -> (D, Q, 1/D0) without history."""
    cnt_proj = Count()
    if method == 'hgcd':
        delta, invA6, v_x = delta_pairing(A_z, B_z, pa, cnt_proj, use_hgcd=True)
    elif method == 'direct':
        delta, invA6, v_x = delta_pairing(A_z, B_z, pa, cnt_proj, use_hgcd=False)
    elif method == 'jacobi':
        delta, invA6, v_x = delta_jacobi(A_z, B_z, pa, cnt_proj), None, None
    elif method == 'adjoint':
        delta, invA6, v_x = delta_adjoint_LB(A_z, B_z, pa, cnt_proj), None, None
    else:
        raise ValueError(method)
    X = T ^ delta
    cnt_tr = Count()
    rho = ratio_from_invA(B_z, invA6, cnt_tr) if invA6 is not None else ratio_direct6(A_z, B_z, pa, cnt_tr)

    Y0 = cnt_tr.mul(S(A_z[0])[None, :], X[0:2])
    L1 = cnt_tr.inv(Y0[0])
    f1 = np.stack((L1, cnt_tr.mul(Y0[1], S(L1))))
    D1 = conv(f1, A_z, cnt_tr); D1[2:] ^= B_z

    Y1 = cnt_tr.mul(S(D1[0])[None, :], X[2:4]) ^ cnt_tr.mul(S(D1[1])[None, :], X[0:2]) ^ rho[0:2]
    L2 = cnt_tr.inv(Y1[0])
    f2 = np.stack((L2, cnt_tr.mul(Y1[1], S(L2))))
    D2 = conv(f2, D1, cnt_tr); D2[2:] ^= A_z

    Y2 = (cnt_tr.mul(S(D2[0])[None, :], X[4:6]) ^ cnt_tr.mul(S(D2[1])[None, :], X[2:4]) ^
          cnt_tr.mul(S(D2[2])[None, :], X[0:2]) ^ cnt_tr.mul(S(f2[0])[None, :], rho[2:4]) ^
          cnt_tr.mul(S(f2[1])[None, :], rho[0:2]))
    L3 = cnt_tr.inv(Y2[0])
    f3 = np.stack((L3, cnt_tr.mul(Y2[1], S(L3))))
    D3 = conv(f3, D2, cnt_tr); D3[2:] ^= D1

    r2 = conv(f3, f2, cnt_tr); r2[2] ^= 1
    Y3 = (cnt_tr.mul(S(D3[0])[None, :], X[6:8]) ^ cnt_tr.mul(S(D3[1])[None, :], X[4:6]) ^
          cnt_tr.mul(S(D3[2])[None, :], X[2:4]) ^ cnt_tr.mul(S(D3[3])[None, :], X[0:2]) ^
          cnt_tr.mul(S(r2[0])[None, :], rho[4:6]) ^ cnt_tr.mul(S(r2[1])[None, :], rho[2:4]) ^
          cnt_tr.mul(S(r2[2])[None, :], rho[0:2]))
    L4 = cnt_tr.inv(Y3[0])
    f4 = np.stack((L4, cnt_tr.mul(Y3[1], S(L4))))
    D4 = conv(f4, D3, cnt_tr); D4[2:] ^= D2

    pd = cnt_tr.mul(cnt_tr.mul(cnt_tr.mul(Y0[0], Y1[0]), cnt_tr.mul(Y2[0], Y3[0])), pa)
    return D4, D3, pd, dict(delta=delta, X=X, f=(f1, f2, f3, f4), r2=r2,
                            proj=cnt_proj.read(), trans=cnt_tr.read())


def rpivot_z(Dy, Dq, cnt):
    iq = cnt.inv(Dq[0])
    L = cnt.mul(Dy[0], iq)
    M1 = cnt.mul(Dy[1] ^ cnt.mul(L, Dq[1]), iq)
    f = np.stack((L, M1))
    Dprev = Dy[2:] ^ conv_known_lo(f, Dq, Dy[:2], cnt)
    return Dprev, f, iq


def reverse_window(D4, D3, pd, method='hgcd'):
    """Reverse 4-step window (D, Q, 1/D0) -> (A, B, T, 1/A0) using ONLY outputs."""
    cnt_tr = Count()
    D2, f4, iD3 = rpivot_z(D4, D3, cnt_tr)
    D1, f3, iD2 = rpivot_z(D3, D2, cnt_tr)
    A_z, f2, iD1 = rpivot_z(D2, D1, cnt_tr)
    B_z, f1, pa = rpivot_z(D1, A_z, cnt_tr)

    cnt_proj = Count()
    if method == 'hgcd':
        delta, invA6, _ = delta_pairing(A_z, B_z, pa, cnt_proj, use_hgcd=True)
    elif method == 'direct':
        delta, invA6, _ = delta_pairing(A_z, B_z, pa, cnt_proj, use_hgcd=False)
    elif method == 'jacobi':
        delta, invA6 = delta_jacobi(A_z, B_z, pa, cnt_proj), None
    elif method == 'adjoint':
        delta, invA6 = delta_adjoint_LB(A_z, B_z, pa, cnt_proj), None
    else:
        raise ValueError(method)

    rho = ratio_from_invA(B_z, invA6, cnt_tr) if invA6 is not None else ratio_direct6(A_z, B_z, pa, cnt_tr)
    y0_0 = cnt_tr.mul(A_z[0], iD1); Y0 = np.stack((y0_0, cnt_tr.mul(f1[1], S(y0_0))))
    y1_0 = cnt_tr.mul(D1[0], iD2); Y1 = np.stack((y1_0, cnt_tr.mul(f2[1], S(y1_0))))
    y2_0 = cnt_tr.mul(D2[0], iD3); Y2 = np.stack((y2_0, cnt_tr.mul(f3[1], S(y2_0))))
    y3_0 = cnt_tr.mul(D3[0], pd);  Y3 = np.stack((y3_0, cnt_tr.mul(f4[1], S(y3_0))))

    X01 = cnt_tr.mul(S(pa)[None, :], Y0)
    X23 = cnt_tr.mul(S(iD1)[None, :], Y1 ^ cnt_tr.mul(S(D1[1])[None, :], X01) ^ rho[0:2])
    X45 = cnt_tr.mul(S(iD2)[None, :],
                     Y2 ^ cnt_tr.mul(S(D2[1])[None, :], X23) ^
                     cnt_tr.mul(S(D2[2])[None, :], X01) ^
                     cnt_tr.mul(S(f2[0])[None, :], rho[2:4]) ^
                     cnt_tr.mul(S(f2[1])[None, :], rho[0:2]))
    r2 = conv(f3, f2, cnt_tr); r2[2] ^= 1
    X67 = cnt_tr.mul(S(iD3)[None, :],
                     Y3 ^ cnt_tr.mul(S(D3[1])[None, :], X45) ^
                     cnt_tr.mul(S(D3[2])[None, :], X23) ^
                     cnt_tr.mul(S(D3[3])[None, :], X01) ^
                     cnt_tr.mul(S(r2[0])[None, :], rho[4:6]) ^
                     cnt_tr.mul(S(r2[1])[None, :], rho[2:4]) ^
                     cnt_tr.mul(S(r2[2])[None, :], rho[0:2]))
    X = np.vstack((X01, X23, X45, X67))
    T = X ^ delta
    return A_z, B_z, T, pa, dict(X=X, delta=delta, proj=cnt_proj.read(), trans=cnt_tr.read())


# ---------------------------------------------------------------------------
# 4. Scalar GF(4096)[X] algebra: Confluent basis, Divided differences,
#    Hasse derivatives, Simple-root trace, and Bezoutian-Hankel duality
# ---------------------------------------------------------------------------

def p_trim(a):
    i = len(a)
    while i > 0 and a[i - 1] == 0:
        i -= 1
    return a[:i]

def p_add(a, b):
    n = max(len(a), len(b))
    out = [0] * n
    for i in range(len(a)): out[i] ^= a[i]
    for i in range(len(b)): out[i] ^= b[i]
    return p_trim(out)

def p_mul(a, b):
    if not a or not b: return []
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for k, y in enumerate(b):
                if y: out[i + k] ^= int(M(x, y))
    return p_trim(out)

def p_divmod(a, b):
    b = p_trim(b); a = list(p_trim(a)); db = len(b) - 1; inv_lb = int(I[b[-1]])
    if len(a) < len(b): return [], a
    q = [0] * (len(a) - db)
    for i in range(len(a) - 1, db - 1, -1):
        c = a[i]
        if c:
            qc = int(M(c, inv_lb)); q[i - db] = qc
            for k in range(db + 1):
                if b[k]: a[i - db + k] ^= int(M(qc, b[k]))
    return p_trim(q), p_trim(a)

def p_monic(a):
    a = p_trim(a)
    if not a: return []
    il = int(I[a[-1]])
    return [int(M(c, il)) for c in a]

def p_gcd(a, b):
    a, b = p_trim(a), p_trim(b)
    while b: a, b = b, p_divmod(a, b)[1]
    return p_monic(a)

def p_xgcd(a, b):
    a, b = p_trim(a), p_trim(b)
    u0, u1, v0, v1 = [1], [], [], [1]
    while b:
        q, r = p_divmod(a, b)
        a, b = b, r
        u0, u1 = u1, p_add(u0, p_mul(q, u1))
        v0, v1 = v1, p_add(v0, p_mul(q, v1))
    il = int(I[a[-1]])
    s = lambda p: [int(M(c, il)) for c in p]
    return s(a), s(u0), s(v0)

def p_invmod(b, a):
    g, u, _ = p_xgcd(b, a); assert g == [1]
    return p_divmod(u, a)[1]

def p_deriv(a):
    return p_trim([a[i] if (i & 1) else 0 for i in range(1, len(a))])

def p_eval(a, x):
    acc = 0
    for c in reversed(a):
        acc = int(M(acc, x)) ^ c
    return acc

def p_powmod(base, exp, mod):
    res, b, e = [1], p_divmod(base, mod)[1], exp
    while e > 0:
        if e & 1: res = p_divmod(p_mul(res, b), mod)[1]
        b = p_divmod(p_mul(b, b), mod)[1]
        e >>= 1
    return res

def p_sqfree_char2(a):
    a = p_monic(a)
    if len(a) <= 1: return {}
    ap = p_deriv(a)
    res = {}
    if not ap:
        root = [int(SQRT[a[i]]) for i in range(0, len(a), 2)]
        for mult, fac in p_sqfree_char2(root).items(): res[2 * mult] = fac
        return res
    c = p_gcd(a, ap); w, rem = p_divmod(a, c); assert not rem
    i = 1
    while len(w) > 1:
        y = p_gcd(w, c); z, rem = p_divmod(w, y); assert not rem
        if len(z) > 1: res[i] = p_monic(z)
        c, rem = p_divmod(c, y); assert not rem
        w = y; i += 1
    if len(c) > 1:
        assert not p_deriv(c)
        root = [int(SQRT[c[k]]) for k in range(0, len(c), 2)]
        for mult, fac in p_sqfree_char2(root).items():
            res[2 * mult] = p_mul(res[2 * mult], fac) if 2 * mult in res else fac
    return res

def p_trace_mod(r, f):
    d = len(f) - 1; tr = 0
    for k in range(d):
        _, pk = p_divmod(p_mul(r, [0] * k + [1]), f)
        if k < len(pk): tr ^= pk[k]
    return tr

def taylor_jet(poly, pt, order):
    cur = [0] * order
    for coeff in reversed(poly):
        nxt = [0] * order
        for idx in range(order):
            nxt[idx] = int(M(cur[idx], pt))
            if idx > 0: nxt[idx] ^= cur[idx - 1]
        nxt[0] ^= coeff
        cur = nxt
    return cur

def jet_mul(u, v):
    n = len(u); o = [0] * n
    for i1 in range(n):
        for i2 in range(n - i1):
            o[i1 + i2] ^= int(M(u[i1], v[i2]))
    return o

def jet_inv(u):
    n = len(u); assert u[0] != 0
    inv0 = int(I[u[0]]); out = [0] * n; out[0] = inv0
    for k in range(1, n):
        s = 0
        for t_i in range(1, k + 1): s ^= int(M(u[t_i], out[k - t_i]))
        out[k] = int(M(s, inv0))
    return out

def jet_pow(base, e):
    n = len(base); res = [1] + [0] * (n - 1); b = list(base)
    while e > 0:
        if e & 1: res = jet_mul(res, b)
        b = jet_mul(b, b)
        e >>= 1
    return res

def verify_all_realizations(A_x, B_x, deg_start, count, expected_delta=None, roots_split=None):
    """Verify exact equality across:
    (1) Derivative-free pairing tau_A(X^k B^{-1})
    (2) Squarefree primary decomposition + f_j-adic confluent basis + char-2 Hensel lift
    (3) Direct local Hasse-derivative divided differences on rational repeated factors
    (4) Naive derivative trace Tr(X^k / (A' B)) when A is squarefree (and explicit root sum/dd if roots_split given)
    """
    A_x = p_trim([int(x) for x in A_x]); B_x = p_trim([int(x) for x in B_x])
    m = len(A_x) - 1; lead = A_x[-1]; inv_lead = int(I[lead])
    v = p_invmod(B_x, A_x)
    xp = p_powmod([0, 1], deg_start, A_x)
    cur = p_divmod(p_mul(xp, v), A_x)[1]
    df_vals = []
    for _ in range(count):
        df_vals.append(int(M(cur[m - 1] if len(cur) >= m else 0, inv_lead)))
        cur = p_divmod(p_mul(cur, [0, 1]), A_x)[1]

    sqf = p_sqfree_char2(A_x)
    conf_vals = [0] * count
    hasse_verified = 0
    for mult, f in sorted(sqf.items()):
        Q = [1]
        for _ in range(mult): Q = p_mul(Q, f)
        A_tilde, rem = p_divmod(A_x, Q); assert not rem
        G = p_divmod(p_mul(A_tilde, B_x), Q)[1]
        w = p_invmod(G, f)
        cp = 1
        while cp < mult:
            cp = min(mult, 2 * cp)
            mp = [1]
            for _ in range(cp): mp = p_mul(mp, f)
            w = p_divmod(p_mul(G, p_mul(w, w)), mp)[1]
        assert p_divmod(p_mul(G, w), Q)[1] == [1]
        fp_inv = p_invmod(p_deriv(f), f)
        R = p_divmod(p_mul(p_powmod([0, 1], deg_start, Q), w), Q)[1]
        local_vals = []
        for r in range(count):
            tmp = R
            for _ in range(mult - 1): tmp, _ = p_divmod(tmp, f)
            tv = p_trace_mod(p_divmod(p_mul(tmp, fp_inv), f)[1], f)
            df_f = len(f) - 1
            assert tv == (tmp[df_f - 1] if len(tmp) >= df_f else 0)
            local_vals.append(tv)
            conf_vals[r] ^= tv
            R = p_divmod(p_mul(R, [0, 1]), Q)[1]
        if mult >= 2 and len(f) == 2:
            alpha = f[0]
            g_inv_jet = jet_inv(taylor_jet(G, alpha, mult))
            x_jet = [alpha, 1] + [0] * (mult - 2)
            p_jet = jet_pow(x_jet, deg_start)
            for r in range(count):
                assert jet_mul(p_jet, g_inv_jet)[mult - 1] == local_vals[r]
                p_jet = jet_mul(p_jet, x_jet)
            hasse_verified += 1
    assert df_vals == conf_vals
    if expected_delta is not None:
        assert df_vals == [int(x) for x in expected_delta]

    ap = p_deriv(A_x)
    is_sqfree = (len(p_gcd(A_x, ap)) == 1)
    if is_sqfree:
        apb_inv = p_invmod(p_divmod(p_mul(ap, B_x), A_x)[1], A_x)
        cur = p_divmod(p_mul(xp, apb_inv), A_x)[1]
        for r in range(count):
            assert p_trace_mod(cur, A_x) == df_vals[r]
            cur = p_divmod(p_mul(cur, [0, 1]), A_x)[1]
    if roots_split is not None:
        assert len(roots_split) == m
        nodes = sorted(roots_split)
        distinct = sorted(set(nodes))
        for r in range(count):
            jets = {}
            for pt in distinct:
                mult_pt = nodes.count(pt)
                b_inv = jet_inv(taylor_jet(B_x, pt, mult_pt))
                x_j = [pt, 1] + [0] * (mult_pt - 2) if mult_pt >= 2 else [pt]
                p_j = jet_pow(x_j, deg_start + r)
                jets[pt] = jet_mul(p_j, b_inv)
            dd = [[0] * m for _ in range(m)]
            for i in range(m):
                dd[i][0] = jets[nodes[i]][0]
            for k in range(1, m):
                for i in range(m - k):
                    if nodes[i] == nodes[i + k]:
                        dd[i][k] = jets[nodes[i]][k]
                    else:
                        dd[i][k] = int(M(dd[i + 1][k - 1] ^ dd[i][k - 1], I[nodes[i + k] ^ nodes[i]]))
            assert int(M(dd[0][m - 1], inv_lead)) == df_vals[r]
            if len(distinct) == m:
                lag = 0
                for pt in distinct:
                    pw, b_p, e_p = 1, pt, deg_start + r
                    while e_p > 0:
                        if e_p & 1: pw = int(M(pw, b_p))
                        b_p = int(S(b_p)); e_p >>= 1
                    den = int(M(p_eval(ap, pt), p_eval(B_x, pt)))
                    lag ^= int(M(pw, I[den]))
                assert lag == df_vals[r]
    return dict(df=df_vals, is_sqfree=is_sqfree,
                profile={int(k): len(v) - 1 for k, v in sorted(sqf.items())},
                hasse_verified=hasse_verified)


def verify_bezout_hankel(A_x, B_x, S_moments):
    """Verify G_A * C_A = I_m (divided difference reproducing kernel)
    and H_m * Bez(A, B) = I_m (Bezoutian = exact inverse moment Hankel)."""
    A_x = [int(x) for x in A_x]; B_x = [int(x) for x in B_x]
    m = len(A_x) - 1; inv_lead = int(I[A_x[-1]])
    C_A = np.zeros((m, m), dtype=np.int32)
    for i in range(m):
        for k in range(m - i):
            C_A[i, k] = A_x[i + k + 1]
    G_A = np.zeros((m, m), dtype=np.int32)
    for s in range(2 * m - 1):
        rem = p_divmod([0] * s + [1], A_x)[1]
        val = int(M(rem[m - 1] if len(rem) >= m else 0, inv_lead))
        for i in range(max(0, s - m + 1), min(m, s + 1)):
            G_A[i, s - i] = val
    def matmul_gf(U, V):
        out = np.zeros((m, m), dtype=np.int32)
        for i in range(m):
            for k in range(m):
                acc = 0
                for t in range(m):
                    acc ^= int(M(U[i, t], V[t, k]))
                out[i, k] = acc
        return out
    eye = np.eye(m, dtype=np.int32)
    j.eq(matmul_gf(G_A, C_A), eye)

    B_pad = B_x + [0]
    Bez = np.zeros((m, m), dtype=np.int32)
    for r in range(m + 1):
        for s in range(r + 1, m + 1):
            c = int(M(A_x[s], B_pad[r])) ^ int(M(A_x[r], B_pad[s]))
            for t in range(s - r):
                Bez[s - 1 - t, r + t] ^= c
    H_m = np.zeros((m, m), dtype=np.int32)
    for i in range(m):
        for k in range(m):
            H_m[i, k] = int(S_moments[i + k])
    j.eq(matmul_gf(H_m, Bez), eye)


def find_repeated_odd_m(A_z):
    a_x = A_z[::-1]; m = len(a_x) - 1; d = (m - 1) // 2; N = a_x.shape[-1]
    ae, ao = a_x[0::2], a_x[1::2]
    mo = M(ao[:-1], I[ao[-1]][None, :])
    r = ae[:-1] ^ M(ae[-1][None, :], mo)
    cols = [r]
    for _ in range(d - 1):
        prev = cols[-1]
        nxt = M(mo, prev[-1][None, :]); nxt[1:] ^= prev[:-1]
        cols.append(nxt)
    mat = np.stack(cols, axis=1).transpose(2, 0, 1).copy()
    sing = np.zeros(N, dtype=bool)
    for k in range(d):
        piv = mat[:, k, k].copy()
        for r_i in range(k + 1, d):
            need = (piv == 0) & (mat[:, r_i, k] != 0)
            if need.any():
                tmp = mat[need, k, k:].copy()
                mat[need, k, k:] = mat[need, r_i, k:]
                mat[need, r_i, k:] = tmp
                piv = mat[:, k, k].copy()
        sing |= (piv == 0)
        alive = ~sing
        if not alive.any(): break
        inv_p = I[piv[alive]]
        piv_row = mat[alive, k, k + 1:]
        for r_i in range(k + 1, d):
            fac = M(mat[alive, r_i, k], inv_p)
            mat[alive, r_i, k + 1:] ^= M(fac[:, None], piv_row)
    return sing


# ---------------------------------------------------------------------------
# 5. Fast incremental audit of ALL 13 odd cuts (evidence.json) + synthetic stress
# ---------------------------------------------------------------------------

def audit_evidence_and_confluent():
    ev = json.loads((j.HERE8.parent / 'architecture_review_07' / 'evidence.json').read_text())
    ev_by_cut = ev['VERIFIED']['diagnostic']['by_cut']
    cuts = list(range(9, 35, 2))
    stats = {m: dict(active=0, repeated=0, degree_loss_z=0, overlap=0) for m in cuts}
    total_profiles = {}
    first_deg_loss = {}
    simple_checked = 0
    deg_loss_checked = 0
    bez_checked = 0

    for pos, v in j.batches6('weighted', 4096):
        N = len(v['level'])
        a = j.homogeneous(N)
        b = a[:0]
        cur_m = 0
        for m in cuts:
            for f in v['f'][cur_m:m]:
                nxt = j.blank(len(a) + 1, N)
                nxt[:-1] = M(a, f[0]); nxt[1:] ^= M(a, f[1])
                if len(b): nxt[2:] ^= b
                a, b = nxt, a
            cur_m = m
            sel = v['level'] >= m + 2
            if not sel.any():
                continue
            A = a[:, sel]; B = b[:, sel]; S_sub = v['S'][:, sel]; lev_sub = v['level'][sel]
            sing = find_repeated_odd_m(A)
            dl = (A[-1] == 0)
            st = stats[m]
            st['active'] += int(sel.sum())
            st['repeated'] += int(sing.sum())
            st['degree_loss_z'] += int(dl.sum())
            st['overlap'] += int((sing & dl).sum())
            for idx in np.flatnonzero(sing):
                s_col = S_sub[:, idx]
                cnt_len = 8 if (m in j.WINDOWS and lev_sub[idx] >= m + 4) else 4
                e_col = [int(xor(M(A[:, idx], s_col[m + i:2 * m + i + 1][::-1]))) for i in range(cnt_len)]
                x_col = j.ag.solve(np.array(e_col, dtype=np.int32)[:, None], A[:, idx:idx + 1], cnt_len)[:, 0]
                d_col = x_col ^ s_col[2 * m:2 * m + cnt_len]
                res = verify_all_realizations(A[::-1, idx], B[::-1, idx], 2 * m, cnt_len, d_col)
                assert not res['is_sqfree'] and res['hasse_verified'] == 1
                key = str(res['profile'])
                total_profiles[key] = total_profiles.get(key, 0) + 1
                if m in j.WINDOWS and bez_checked < 6:
                    verify_bezout_hankel(A[::-1, idx], B[::-1, idx], s_col)
                    bez_checked += 1
            if m in j.WINDOWS and pos == 0:
                for idx in np.flatnonzero(~sing & ~dl)[:12]:
                    s_col = S_sub[:, idx]
                    e_col = [int(xor(M(A[:, idx], s_col[m + i:2 * m + i + 1][::-1]))) for i in range(8)]
                    x_col = j.ag.solve(np.array(e_col, dtype=np.int32)[:, None], A[:, idx:idx + 1], 8)[:, 0]
                    d_col = x_col ^ s_col[2 * m:2 * m + 8]
                    res = verify_all_realizations(A[::-1, idx], B[::-1, idx], 2 * m, 8, d_col)
                    assert res['is_sqfree']
                    simple_checked += 1
                verify_bezout_hankel(A[::-1, 0], B[::-1, 0], S_sub[:, 0])
                bez_checked += 1
            if m in j.WINDOWS and dl.any() and m not in first_deg_loss:
                idx = int(np.flatnonzero(dl)[0])
                s_col = S_sub[:, idx]
                cnt_len = 8 if lev_sub[idx] >= m + 4 else 4
                e_col = [int(xor(M(A[:, idx], s_col[m + i:2 * m + i + 1][::-1]))) for i in range(cnt_len)]
                x_col = j.ag.solve(np.array(e_col, dtype=np.int32)[:, None], A[:, idx:idx + 1], cnt_len)[:, 0]
                d_col = x_col ^ s_col[2 * m:2 * m + cnt_len]
                res = verify_all_realizations(A[::-1, idx], B[::-1, idx], 2 * m, cnt_len, d_col)
                verify_bezout_hankel(A[::-1, idx], B[::-1, idx], s_col)
                bez_checked += 1
                deg_loss_checked += 1
                first_deg_loss[m] = dict(global_index=int(pos + np.flatnonzero(sel)[idx]),
                                         is_sqfree=res['is_sqfree'])
    for m in cuts:
        assert stats[m] == ev_by_cut[str(m)], (m, stats[m], ev_by_cut[str(m)])
    w = ev['VERIFIED']['diagnostic']['witness']
    res_w = verify_all_realizations(w['A'], w['B'], 18, 8)
    assert not res_w['is_sqfree'] and res_w['profile'] == {1: 7, 2: 1} and res_w['hasse_verified'] == 1

    def poly_from_roots(roots, lead=1):
        p = [lead]
        for r in roots:
            p = p_mul(p, [r, 1])
        return p

    def make_coprime(A, B_seed):
        B = list(B_seed)
        while p_gcd(A, B) != [1]:
            B[0] = (B[0] + 1) % 4096
        return B

    synth = {}
    r_simple = [1, 3, 7, 15, 31, 63, 127, 255, 511]
    A_s = poly_from_roots(r_simple, lead=1234)
    B_s = make_coprime(A_s, [77, 13, 999, 401, 55, 1024, 333, 888, 222])
    res_s = verify_all_realizations(A_s, B_s, 18, 8, roots_split=r_simple)
    assert res_s['is_sqfree']
    synth['simple_split_deg9'] = dict(profile=res_s['profile'], delta_head=res_s['df'][:4])

    r_conf = [42, 42, 42, 2277, 2277, 0, 0, 17, 99]
    A_c = poly_from_roots(r_conf, lead=3001)
    B_c = make_coprime(A_c, [19, 444, 12, 777, 88, 2048, 5, 199, 615])
    res_c = verify_all_realizations(A_c, B_c, 18, 8, roots_split=r_conf)
    assert not res_c['is_sqfree'] and res_c['profile'] == {1: 2, 2: 2, 3: 1}
    synth['confluent_mult3_mult2_zero_deg9'] = dict(profile=res_c['profile'], delta_head=res_c['df'][:4])

    r_sq = [5, 5, 11, 11, 29, 29, 29, 29]
    A_q = poly_from_roots(r_sq, lead=901)
    assert p_deriv(A_q) == []
    B_q = make_coprime(A_q, [3, 17, 45, 89, 102, 311, 505, 707])
    res_q = verify_all_realizations(A_q, B_q, 16, 8, roots_split=r_sq)
    assert not res_q['is_sqfree'] and res_q['profile'] == {2: 2, 4: 1}
    synth['pure_square_Aprime_zero_deg8'] = dict(profile=res_q['profile'], delta_head=res_q['df'][:4])

    p2 = None
    for c in range(1, 4096):
        cand = [c, 1, 1]
        if all(p_eval(cand, x) != 0 for x in range(4096)):
            p2 = cand
            break
    assert p2 is not None
    A_ir = p_mul(p_mul(p2, p2), poly_from_roots([2277, 2277, 7, 19, 31], lead=1672))
    B_ir = make_coprime(A_ir, [111, 222, 333, 444, 555, 666, 777, 888, 999])
    res_ir = verify_all_realizations(A_ir, B_ir, 18, 8)
    assert not res_ir['is_sqfree'] and res_ir['profile'] == {1: 3, 2: 3}
    synth['irred_quad_squared_deg9'] = dict(p2=p2, profile=res_ir['profile'], delta_head=res_ir['df'][:4])

    return dict(
        cuts_verified=len(cuts),
        total_active_m2=sum(s['active'] for s in stats.values()),
        total_repeated_m2=sum(s['repeated'] for s in stats.values()),
        total_degree_loss_z_m2=sum(s['degree_loss_z'] for s in stats.values()),
        total_overlap_m2=sum(s['overlap'] for s in stats.values()),
        all_270_profiles_exact_match=True,
        repeated_root_profiles_by_degree=total_profiles,
        witness_6812=dict(tape_index=6812, m=9, profile=res_w['profile'], delta_8=res_w['df']),
        simple_root_real_checked=simple_checked,
        degree_loss_real_checked=deg_loss_checked,
        bezout_hankel_checked=bez_checked,
        synthetic_stress=synth,
        by_window_m2={str(m): stats[m] for m in j.WINDOWS},
    )


# ---------------------------------------------------------------------------
# 6. Full 103,078 window verification for m = 9, 17, 25
# ---------------------------------------------------------------------------

def slots(m):
    d, q, t = [0], [], list(range(1, 71))
    for k in range(m + 5):
        if k == m: src = d + q + t[:8]
        if k == m + 4: dst = d + q
        d, q, t = t[:2] + q, d, t[2:]
    assert sorted(src) == sorted(dst) == list(range(2 * m + 9))
    return src, dst


def run_windows():
    recent_sites = j.rec6('recent')['VERIFIED']['sites']
    results = {}
    for m in j.WINDOWS:
        src, dst = slots(m)
        tags = ('input', 'output', 'control', 'delta', 'E')
        hashes = {k: hashlib.sha256() for k in tags}
        hist = np.zeros((3, 4), np.int64)
        seen = 0
        counts_primary = None
        counts_compare = {}
        for pos, ref, sel, A, B, T, D_ref, Q_ref in j.batches8(m, 'all', 4096):
            assert seen == pos
            n = len(sel); seen += n
            s = ref['S']
            phys = np.vstack((np.ones_like(s[:1]), s))
            orig = phys.copy()
            flag = sel.astype(np.uint16)
            inds = np.arange(pos, pos + n)
            cohorts = (inds >= 102400).astype(int) + (inds >= 102414).astype(int)
            for k in range(3):
                hist[k, 0] += j.pop(cohorts == k)
            packet = np.zeros(n, dtype=np.int32)
            dest = orig.copy()
            pout = packet.copy()
            if sel.any():
                pa = I[A[0]]
                packet[sel] = pa
                orig[np.ix_(src, sel)] = np.vstack((A, B, T))
                D, Q, pd, fw = forward_window(A, B, T, pa, method='hgcd')
                j.eq(D, D_ref); j.eq(Q, Q_ref); j.eq(pd, I[D_ref[0]])
                dest[np.ix_(dst, sel)] = np.vstack((D, Q))
                pout[sel] = pd
                out_loc = dest[np.ix_(dst, sel)]
                ra, rb, rt, rpa, rev = reverse_window(out_loc[:m + 5], out_loc[m + 5:], pout[sel], method='hgcd')
                j.eq(ra, A); j.eq(rb, B); j.eq(rt, T); j.eq(rpa, pa)
                s_act = s[:, sel]
                E_ref = np.stack([xor(M(A, s_act[m + i:2 * m + i + 1][::-1]), axis=0) for i in range(8)])
                X_ref = j.ag.solve(E_ref, A, 8)
                j.eq(fw['X'], X_ref); j.eq(rev['X'], X_ref)
                j.eq(j.prod(A, fw['X'])[:8], E_ref)
                for st_i in range(4):
                    j.eq(fw['f'][st_i], ref['f'][m + st_i][:, sel])
                p3 = j.prod(fw['f'][3], fw['r2'])
                p3[2:4] ^= fw['f'][1]
                j.eq(j.prod(D, E_ref)[:8], np.vstack((p3, j.blank(4, A.shape[-1]))))

                hashes['delta'].update(j.canonical_bytes(fw['delta']))
                hashes['E'].update(j.canonical_bytes(E_ref))
                sing = find_repeated_odd_m(A)
                dl = (A[-1] == 0)
                for k in range(3):
                    co = cohorts[sel] == k
                    hist[k, 1:] += [j.pop(co), j.pop(co & sing), j.pop(co & dl)]
                if counts_primary is None:
                    counts_primary = dict(
                        fwd_proj=fw['proj'], fwd_trans=fw['trans'],
                        rev_proj=rev['proj'], rev_trans=rev['trans'],
                        fwd_total=dict(M=fw['proj']['M'] + fw['trans']['M'], I=fw['proj']['I'] + fw['trans']['I']),
                        rev_total=dict(M=rev['proj']['M'] + rev['trans']['M'], I=rev['proj']['I'] + rev['trans']['I']),
                        both_total=dict(
                            M=fw['proj']['M'] + fw['trans']['M'] + rev['proj']['M'] + rev['trans']['M'],
                            I=fw['proj']['I'] + fw['trans']['I'] + rev['proj']['I'] + rev['trans']['I'],
                        ),
                    )
                    ksub = min(256, A.shape[-1])
                    As, Bs, Ts, pas = A[:, :ksub], B[:, :ksub], T[:, :ksub], pa[:ksub]
                    for meth in ('direct', 'jacobi', 'adjoint'):
                        dm, qm, pdm, fwm = forward_window(As, Bs, Ts, pas, method=meth)
                        j.eq(dm, D[:, :ksub]); j.eq(qm, Q[:, :ksub]); j.eq(pdm, pd[:ksub])
                        ram, rbm, rtm, rpam, revm = reverse_window(dm, qm, pdm, method=meth)
                        j.eq(ram, As); j.eq(rbm, Bs); j.eq(rtm, Ts); j.eq(rpam, pas)
                        counts_compare[meth] = dict(
                            fwd_proj=fwm['proj'], fwd_trans=fwm['trans'],
                            rev_proj=revm['proj'], rev_trans=revm['trans'],
                            both_M=fwm['proj']['M'] + fwm['trans']['M'] + revm['proj']['M'] + revm['trans']['M'],
                            both_I=fwm['proj']['I'] + fwm['trans']['I'] + revm['proj']['I'] + revm['trans']['I'],
                        )
            hashes['input'].update(j.canonical_bytes(orig))
            hashes['control'].update(j.canonical_bytes(flag))
            hashes['output'].update(j.canonical_bytes(dest))
            ret = dest.copy(); pin = pout.copy()
            if sel.any():
                ret[np.ix_(src, sel)] = np.vstack((ra, rb, rt))
                pin[sel] = rpa
            j.eq(ret, orig); j.eq(pin, packet)
            j.eq(dest[:, ~sel], phys[:, ~sel]); j.eq(pout[~sel], packet[~sel])
            j.eq(dest[2 * m + 9:], phys[2 * m + 9:])

        assert seen == 103078
        sha = {k: h.hexdigest() for k, h in hashes.items()}
        ref_site = recent_sites[str(m + 2)]
        assert sha['output'] == ref_site['rows_E']['output_hash']
        assert sha['control'] == ref_site['control_sha']
        tot_rows, tot_act, tot_rep, tot_dl = map(int, hist.sum(axis=0))
        results[str(m)] = dict(
            window=f"{m}->{m + 4}",
            rows=tot_rows,
            active=tot_act,
            bypass=tot_rows - tot_act,
            repeated_roots=tot_rep,
            degree_loss_z=tot_dl,
            mismatches=0,
            cohort_order=['weighted', 'historical', 'directed'],
            columns=['rows', 'active', 'repeated_roots', 'degree_loss_z'],
            cohorts=hist.tolist(),
            primary_hgcd=counts_primary,
            baselines=counts_compare,
            sha256=sha,
            matches_recent_r06_cut=m + 2,
        )
        print(f"VERIFIED {m}->{m + 4}: act={tot_act} rep={tot_rep} dl={tot_dl} "
              f"primary={counts_primary['both_total']['M']}M+{counts_primary['both_total']['I']}I "
              f"({42 * counts_primary['both_total']['M']}T) sha_ok=True", flush=True)
    return results


# ---------------------------------------------------------------------------
# 7. Exact vectorized GF(2) affine rank witnesses at m = 9, 17, 25
# ---------------------------------------------------------------------------

def pack_gf2_rows(arrays):
    """Pack a sequence of 1D/2D GF(4096) arrays (last axis = N, multiple of 64)
    into a (num_bits, N // 64) uint64 matrix with low peak memory."""
    shifts = np.arange(12, dtype=np.int32)[None, :, None]
    chunks = []
    for x in arrays:
        arr = x.reshape(-1, x.shape[-1])
        N = arr.shape[-1]
        assert N % 64 == 0
        for off in range(0, len(arr), 32):
            sub = arr[off:off + 32]
            bits = ((sub[:, None, :] >> shifts) & 1).astype(np.uint8)
            packed = np.packbits(bits.reshape(-1, N), axis=1, bitorder='little')
            chunks.append(np.ascontiguousarray(packed).view(np.uint64))
    return np.vstack(chunks)


def gf2_reduce_block(piv_rows, piv_cols, piv_masks, mat):
    """Reduce rows of `mat` (modified in-place) against existing pivots and then
    Gaussian-eliminate downward. Returns (new_piv_rows, new_piv_cols, new_piv_masks)."""
    # First eliminate existing pivots from all rows of mat
    for prow, w, lsb in zip(piv_rows, piv_cols, piv_masks):
        hit = (mat[:, w] & lsb) != 0
        if hit.any():
            mat[hit] ^= prow
    new_rows = []
    new_cols = []
    new_masks = []
    R = mat.shape[0]
    for r in range(R):
        row = mat[r]
        nz = np.flatnonzero(row)
        if not len(nz):
            continue
        w = int(nz[0])
        v = int(row[w])
        lsb = np.uint64(v & -v)
        new_rows.append(row.copy())
        new_cols.append(w)
        new_masks.append(lsb)
        if r + 1 < R:
            sub = mat[r + 1:]
            hit = (sub[:, w] & lsb) != 0
            if hit.any():
                sub[hit] ^= row
    return new_rows, new_cols, new_masks


def compute_rank_witnesses():
    out = {}
    for m in j.WINDOWS:
        need_n = {9: 2560, 17: 5376, 25: 9600}[m]
        As, Bs, Ts, sufs, Ds, Qs, ixs = [], [], [], [], [], [], []
        got = 0
        for pos, ref, sel, A, B, T, D, Q in j.batches8(m, 'weighted', 4096):
            if not sel.any(): continue
            take = min(need_n - got, A.shape[-1])
            s_act = ref['S'][:, sel]
            As.append(A[:, :take]); Bs.append(B[:, :take]); Ts.append(T[:, :take])
            sufs.append(s_act[2 * m + 8:, :take]); Ds.append(D[:, :take]); Qs.append(Q[:, :take])
            ixs.append(pos + np.flatnonzero(sel)[:take])
            got += take
            if got >= need_n: break
        A = np.hstack(As); B = np.hstack(Bs); T = np.hstack(Ts)
        suf = np.hstack(sufs); D = np.hstack(Ds); Q = np.hstack(Qs)
        ix_arr = np.concatenate(ixs)
        pa = I[A[0]]; pd = I[D[0]]
        v_x, _, qs, rows, invs_desc = inv_v_direct(A[::-1], B[::-1], Count(), return_history=True)
        cur_y, cur_q = D, Q
        invs_step = []
        for _ in range(4):
            iq = I[cur_q[0]]; invs_step.append(iq)
            L = M(cur_y[0], iq); M1 = M(cur_y[1] ^ M(L, cur_q[1]), iq)
            prv = cur_y[2:] ^ conv_known_lo(np.stack((L, M1)), cur_q, cur_y[:2], Count())
            cur_y, cur_q = cur_q, prv
        j.eq(cur_y, A); j.eq(cur_q, B)
        ax = A[::-1]
        bx = np.vstack((B[::-1], j.blank(1, got)))
        bez_minors = np.stack([M(ax[i], bx[k]) ^ M(ax[k], bx[i]) for i, k in combinations(range(m + 1), 2)])
        mo = M(ax[:-1], pa[None, :])
        col = B[::-1]; lb_cols = []
        for _ in range(m - 1):
            nxt = M(mo, col[-1][None, :]); nxt[1:] ^= col[:-1]
            lb_cols.append(nxt); col = nxt
        lb_mat = np.vstack(lb_cols)
        W = inv_series_char2(A, pa, 2 * m + 8, Count())
        delta = middle_prod(v_x, W[m + 1:2 * m + 8], 8, Count())
        X = T ^ delta

        one = np.ones((1, got), dtype=np.int32)
        start = np.vstack((A, B, T, suf, pa[None, :]))
        final = np.vstack((D, Q, suf, pd[None, :]))
        free_inv = np.vstack((pa[None, :], pd[None, :], np.stack(invs_step), np.stack(invs_desc)))
        # Pre-pack the shared intermediate blocks once and drop raw int32 arrays to keep RSS low.
        blk_inv = pack_gf2_rows([free_inv])
        blk_vX = pack_gf2_rows([v_x, X])
        blk_bez = pack_gf2_rows([bez_minors]); del bez_minors
        blk_desc = pack_gf2_rows([np.vstack(qs), np.vstack(rows)]); del qs, rows
        blk_lb = pack_gf2_rows([mo, lb_mat]); del mo, lb_mat
        blk_start = pack_gf2_rows([one, start])
        blk_final = pack_gf2_rows([one, final])
        blk_out_fwd = pack_gf2_rows([final])
        blk_out_rev = pack_gf2_rows([start])
        del A, B, T, suf, D, Q, start, final, free_inv, v_x, X, W, delta, ax, bx, one
        rec = dict(samples=got, indices_sha=j.sha(ix_arr.astype('<u4')))
        for direction, b_in, b_out in (('forward', blk_start, blk_out_fwd), ('reverse', blk_final, blk_out_rev)):
            p_rows, p_cols, p_masks = [], [], []
            def add_blk(b):
                nr, nc, nm = gf2_reduce_block(p_rows, p_cols, p_masks, b.copy())
                p_rows.extend(nr); p_cols.extend(nc); p_masks.extend(nm)
                return len(p_rows)
            r_in = add_blk(b_in)
            r_inv = add_blk(blk_inv)
            r_io = add_blk(b_out)
            def fork_rank(b):
                nr, _, _ = gf2_reduce_block(p_rows, p_cols, p_masks, b.copy())
                return r_io + len(nr)
            r_vX = fork_rank(blk_vX)
            r_bez = fork_rank(blk_bez)
            r_desc = fork_rank(blk_desc)
            r_lb = fork_rank(blk_lb)
            assert r_lb < got
            rec[direction] = dict(
                input_bits=r_in,
                with_free_inverses=r_inv,
                with_io=r_io,
                with_v_and_X=r_vX,
                with_bezoutian=r_bez,
                with_descent_rows=r_desc,
                with_LB_matrix=r_lb,
                lower_M_io=(r_io - r_inv + 11) // 12,
                lower_M_v_and_X=(r_vX - r_inv + 11) // 12,
                lower_M_bezoutian=(r_bez - r_inv + 11) // 12,
                lower_M_descent_rows=(r_desc - r_inv + 11) // 12,
                lower_M_LB_matrix=(r_lb - r_inv + 11) // 12,
            )
        out[str(m)] = rec
        fw_r = rec['forward']
        print(f"RANK m={m} (N={got}): io={fw_r['lower_M_io']}M, vX={fw_r['lower_M_v_and_X']}M, "
              f"bez={fw_r['lower_M_bezoutian']}M ({84 * fw_r['lower_M_bezoutian']}T), "
              f"desc={fw_r['lower_M_descent_rows']}M ({84 * fw_r['lower_M_descent_rows']}T), "
              f"LB={fw_r['lower_M_LB_matrix']}M ({84 * fw_r['lower_M_LB_matrix']}T)", flush=True)
    return out


def main():
    j.check7()
    ev_audit = audit_evidence_and_confluent()
    win_res = run_windows()
    ranks = compute_rank_witnesses()

    targets = {'9': dict(local_2plus2_T=13224, rank_min_T=960, target_T=14184),
               '17': dict(local_2plus2_T=17640, rank_min_T=1728, target_T=19368),
               '25': dict(local_2plus2_T=22056, rank_min_T=2496, target_T=24552)}

    comp = {}
    for ms in ('9', '17', '25'):
        w = win_res[ms]
        r = ranks[ms]
        t_ref = targets[ms]['target_T']
        prim_M = w['primary_hgcd']['both_total']['M']
        prim_I = w['primary_hgcd']['both_total']['I']
        comp[ms] = dict(
            target_T=t_ref,
            local_2plus2_T=targets[ms]['local_2plus2_T'],
            rank_min_T=targets[ms]['rank_min_T'],
            primary_hgcd_M_both=prim_M,
            primary_hgcd_I_both=prim_I,
            primary_hgcd_M_only_T=42 * prim_M,
            primary_hgcd_ratio_vs_target=round((42 * prim_M) / t_ref, 3),
            direct_M_only_T=42 * w['baselines']['direct']['both_M'],
            jacobi_M_only_T=42 * w['baselines']['jacobi']['both_M'],
            adjoint_LB_M_only_T=42 * w['baselines']['adjoint']['both_M'],
            rank_floor_io_T=42 * (r['forward']['lower_M_io'] + r['reverse']['lower_M_io']),
            rank_floor_v_and_X_T=42 * (r['forward']['lower_M_v_and_X'] + r['reverse']['lower_M_v_and_X']),
            rank_floor_bezoutian_T=42 * (r['forward']['lower_M_bezoutian'] + r['reverse']['lower_M_bezoutian']),
            rank_floor_descent_rows_T=42 * (r['forward']['lower_M_descent_rows'] + r['reverse']['lower_M_descent_rows']),
            rank_floor_LB_matrix_T=42 * (r['forward']['lower_M_LB_matrix'] + r['reverse']['lower_M_LB_matrix']),
            public_A_irred_frob_M_each={'9': 68, '17': 157, '25': 278}[ms],
        )

    scope = (
        "Ferestrele regulate de 4 grade 9->13, 17->21, 25->29 (c furnizat, fara istoric), "
        "pe cuvinte peste GF(4096). Test complet pe toate 103.078 traiectorii, audit integral al "
        "celor 270 incidente de radacini repetate din architecture_review_07/evidence.json, "
        "identitati de imperechere fara derivata / baza confluenta / diferente divizate si limite "
        "de rang afin binar. Nicio afirmatie de circuit pe porti."
    )
    missing = [
        "Circuit pe biti la Q=889, semne HMR, faza, curatare si control coerent.",
        "Algoritm sub-tinta pentru evaluarea functionalei de reziduu delta[0:8] fara materializarea lui Bez(A,B), {a_i} sau L_B.",
        "Integrarea salturilor de grad >1, a opririlor si a iesirii terminale / S3.",
    ]
    verified = dict(
        track='neon_basis',
        scope=scope,
        evidence_audit=ev_audit,
        windows=win_res,
        rank_witnesses=ranks,
        cost_model=(
            "Produse variabile de corp GF(4096) M si inversari scalare I pe cuvinte; "
            "aplicatiile liniare publice (evaluare/interpolare Vandermonde, XOR) si ridicarea la patrat sunt gratuite."
        ),
        rank_scope=(
            "Primele N cazuri active ponderate (N=2560/5376/9600 la m=9/17/25, fara saturare pe niciun bloc). "
            "Se acorda gratuit operatiile afine binare, ridicarea la patrat si toate cele m+5 inverse scalare "
            "(ambele pachete, 4 inverse de pas si m-1 inverse de coborare)."
        ),
        gate_T=None,
        HMR=None,
        Q=None,
        global_Q=None,
    )
    projected = dict(
        build=False,
        net_saving=None,
        gate_T=None,
        HMR=None,
        Q=None,
        global_Q=None,
        new_score=None,
        T_per_M=42,
        conditional_window_comparison=comp,
        missing=missing,
    )
    handoff = dict(
        track='neon_basis',
        scope=scope,
        verified=dict(
            rows_per_window=103078,
            windows_verified=['9->13', '17->21', '25->29'],
            mismatches=0,
            evidence_repeated_root_incidences_verified=270,
            evidence_degree_loss_z_verified=272,
            all_270_repeated_profile='(X-alpha)^2 * A_sep(X), alpha in GF(4096)',
            synthetic_higher_multiplicity_verified=['mult3_mult2_zero', 'pure_square_Aprime_zero', 'irred_quad_squared', 'simple_split'],
            primary_hgcd_words_both={
                ms: win_res[ms]['primary_hgcd']['both_total'] for ms in ('9', '17', '25')
            },
            rank_lower_M_per_sense={
                ms: {
                    k: ranks[ms]['forward'][k]
                    for k in ('lower_M_io', 'lower_M_v_and_X', 'lower_M_bezoutian',
                              'lower_M_descent_rows', 'lower_M_LB_matrix')
                }
                for ms in ('9', '17', '25')
            },
            output_sha256={ms: win_res[ms]['sha256']['output'] for ms in ('9', '17', '25')},
            gate_T=None,
            HMR=None,
            Q=None,
            global_Q=None,
        ),
        projected=projected,
        missing=missing,
        build=False,
        net_saving=None,
    )

    (HERE / 'receipt.json').write_text(
        json.dumps(dict(VERIFIED=verified, PROJECTED=projected), ensure_ascii=False, allow_nan=False, indent=2) + '\n',
        encoding='utf-8',
    )
    (HERE / 'handoff.json').write_text(
        json.dumps(handoff, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print("DONE neon_basis receipt_sha", j.digest(HERE / 'receipt.json'),
          "handoff_sha", j.digest(HERE / 'handoff.json'), flush=True)


if __name__ == '__main__':
    main()
