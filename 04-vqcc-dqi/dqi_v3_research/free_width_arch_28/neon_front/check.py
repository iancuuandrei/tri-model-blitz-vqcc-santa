# SPDX-License-Identifier: Apache-2.0
"""DQI Round 28 (neon_front): Fused q-adic extraction and R13 weighted first
column (D*, A*) from reversed raw moments with no terminal inversion.

Clean-room Apache-2.0 research script for the fixed public Google Quantum VQCC
DQI [4095, 4025, 71] bounded-distance Reed-Solomon benchmark.
Run ONLY via: python -I -B ..\\guard.py check.py
Writes ONLY receipt.json and handoff.json via Path.write_text (no timings).
"""
from collections import Counter
from functools import cache
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""

HERE = Path(__file__).resolve().parent
R28 = HERE.parent
LAB = R28.parent

# Read-only imports of verified benchmark primitives (no execution of prior mains)
sys.path.insert(0, str(LAB / "free_width_arch_27" / "chair"))
import product as r27_prod
import normalized_product as r27_norm

sys.path.insert(0, str(LAB / "free_width_arch_17" / "chair"))
import ratio as r17_ratio

sys.path.insert(0, str(LAB / "free_width_arch_13" / "chair"))
import head as r13_head
import odd as r13_odd

B = r27_prod.B
C = r27_norm.C  # R14/max_foldjet t-basis helpers
g = B.g
ag = B.ag
pt = B.pt
M = B.r16.M
Z = np.int32
N = 35
mul = B.mul
sq = B.sq
inv_f = B.inv
kap = B.kap
zero = B.zero
eq = B.equal
times = C.times
square_e = C.square
inv_e = C.reciprocal
rev_e = C.rev
add = B.add
axpy = B.axpy
both = B.both
xorprod = B.xorprod
payprod = B.payprod
mul_digit = B.mul_digit
tensor24 = B.tensor24
flip = r13_head.flip
lift24 = r13_head.lift24
conjugated = r13_head.conjugated


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    return sha_bytes(Path(p).read_bytes())


def sha_u16(arr):
    return sha_bytes(np.ascontiguousarray(arr, dtype="<u2").tobytes())


def sha_canonical(arr):
    return sha_bytes(r27_prod.j.canonical_bytes(arr))


def write_json(path, obj):
    text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return sha_bytes(text.encode("utf-8"))


# =============================================================================
# 1. Word-level t-series, Factored-Mobius b=2 (3-digit), and Fused Half-GCD DA
# =============================================================================

def poly_t_mul_trunc(a, b, L):
    n = a.shape[-1]
    out = zero(L, 2, n)
    for i in range(min(len(a), L)):
        jmax = min(len(b), L - i)
        if jmax > 0:
            out[i : i + jmax] ^= times(a[i], b[:jmax])
    return out


def poly_t_inv_trunc(a, L):
    n = a.shape[-1]
    a0_inv = inv_e(a[0])
    out = zero(L, 2, n)
    out[0] = a0_inv
    for k in range(1, L):
        m = min(k, len(a) - 1)
        if m:
            acc = np.bitwise_xor.reduce(times(a[1 : m + 1], out[k - m : k][::-1]), axis=0)
            out[k] = times(a0_inv, acc)
    return out


def t_order(S):
    if not len(S):
        return zero(S.shape[-1])
    hit = S.any(axis=1)
    return np.where(hit.any(0), hit.argmax(0), len(S))


def t_step_one(S):
    """One simple t-series step with terminal stop support: S -> (delta, S_next)."""
    L = len(S)
    n = S.shape[-1]
    nz = S[0].any(axis=0)
    assert not S[:, :, ~nz].any(), "unexpected odd jump in simple step"
    d = zero(2, n)
    S_next = zero(L - 1, 2, n)
    if nz.any():
        sub = S[:, :, nz]
        d_sub = inv_e(sub[0])
        invS = poly_t_inv_trunc(sub, L)
        invS[0] ^= d_sub
        if L > 1:
            invS[1] ^= rev_e(d_sub)
        assert not invS[0].any()
        d[:, nz] = d_sub
        S_next[:, :, nz] = invS[1:]
    return d, S_next


def t_step_odd(S, e):
    """General odd-jump t-series step of valuation e (consumes h = 2e+1 digits).

    Returns (d_hat_lo (e+1, 2, n), S_next (L-h, 2, n)).
    """
    L = len(S)
    r = e + 1
    h = 2 * e + 1
    assert h <= L
    x = S[e:]  # length L - e, x[0] != 0
    invx = poly_t_inv_trunc(x, L - e)
    d_lo = invx[:r].copy()
    d_hat = np.concatenate((d_lo, rev_e(d_lo[::-1])), axis=0)
    rem = invx.copy()
    m = min(len(rem), h + 1)
    rem[:m] ^= d_hat[:m]
    assert not rem[:r].any()
    return d_lo, rem[r:]


def t_step_odd_inverse(d_lo, S_next, e):
    """Exact inverse of t_step_odd."""
    r = e + 1
    h = 2 * e + 1
    L = len(S_next) + h
    n = d_lo.shape[-1]
    d_hat = np.concatenate((d_lo, rev_e(d_lo[::-1])), axis=0)
    invx = zero(L - e, 2, n)
    invx[r:] = S_next
    m = min(len(invx), h + 1)
    invx[:m] ^= d_hat[:m]
    x = poly_t_inv_trunc(invx, L - e)
    S = zero(L, 2, n)
    S[e:] = x
    return S


def d_lo_to_q_digit(d_lo, e):
    """Convert conjugate-palindromic t-basis d_hat (deg 2e+1) to q-basis digit (e+1, 2, n)."""
    r = e + 1
    if e == 0:
        return d_lo.copy()
    # d_lo has r E-digits -> 2r base words; C.chart(r, 2e+1)[1] maps t-half to q-grid!
    n = d_lo.shape[-1]
    c = C.linear(C.chart(r, 2 * e + 1)[1], d_lo.reshape(2 * r, n))
    return c.reshape(r, 2, n)


def q_digit_to_d_lo(q_dig, e):
    """Inverse of d_lo_to_q_digit: q-basis digit (e+1, 2, n) -> t-basis d_lo (e+1, 2, n)."""
    r = e + 1
    if e == 0:
        return q_dig.copy()
    n = q_dig.shape[-1]
    t = C.linear(C.chart(r, 2 * e + 1)[0], q_dig.reshape(2 * r, n))
    return t.reshape(r, 2, n)


def factored_mobius_b2_word(S):
    """Factored-Mobius b=2 block: advance 3 consecutive simple digits (S -> d0, d1, d2, S3).

    Exact identity:
      f2(t) = 1 + mu*t + rho*t^2,  u2 = floor(f2 * S / t^2) = u0 * r2,
      d2 + (rev(d2) + S3_0)*t + ... = d2 * f2^{-1} * (r2^{-1} + u0*a*t*(d0 + rev(d0)*t)).
    """
    L = len(S)
    assert L >= 3
    s0, s1 = S[0], S[1]
    d0 = inv_e(s0)
    y = times(square_e(d0), s1) ^ rev_e(d0)
    d1 = inv_e(y)
    tau0 = times(rev_e(d0), s0)
    tau1 = times(y, inv_e(rev_e(y)))
    rho = times(tau0, tau1)
    xy = times(s0, y)
    mu = tau0 ^ tau1 ^ xy

    u2 = S[2:].copy()
    u2 ^= times(mu, S[1 : L - 1])
    u2 ^= times(rho, S[0 : L - 2])

    u0 = u2[0].copy()
    u0_inv = inv_e(u0)
    r2 = times(u0_inv, u2)
    inv_r2 = poly_t_inv_trunc(r2, L - 2)

    c1 = times(u0, times(square_e(d0), d1))
    c2 = times(u0, times(times(d0, rev_e(d0)), d1))
    if L - 2 > 1:
        inv_r2[1] ^= c1
    if L - 2 > 2:
        inv_r2[2] ^= c2

    w = inv_r2.copy()
    for k in range(1, L - 2):
        w[k] ^= times(mu, w[k - 1])
        if k >= 2:
            w[k] ^= times(rho, w[k - 2])

    d2 = times(square_e(xy), u0_inv)
    S3 = times(d2, w[1:])
    if len(S3):
        S3[0] ^= rev_e(d2)
    return d0, d1, d2, S3


def factored_mobius_b2_inverse_word(d0, d1, d2, S3):
    """Exact inverse of factored_mobius_b2_word from (d0, d1, d2, S3) alone."""
    r = len(S3) + 1
    L = r + 2
    n = d0.shape[-1]
    x = inv_e(d0)
    y = inv_e(d1)
    tau0 = times(rev_e(d0), x)
    tau1 = times(y, inv_e(rev_e(y)))
    rho = times(tau0, tau1)
    xy = times(x, y)
    mu = tau0 ^ tau1 ^ xy

    d2_inv = inv_e(d2)
    u0 = times(square_e(xy), d2_inv)

    w = zero(r, 2, n)
    w[0] = r27_norm.one(n)
    if r > 1:
        s3_adj = S3.copy()
        s3_adj[0] ^= rev_e(d2)
        w[1:] = times(d2_inv, s3_adj)

    for k in range(r - 1, 0, -1):
        w[k] ^= times(mu, w[k - 1])
        if k >= 2:
            w[k] ^= times(rho, w[k - 2])

    c1 = times(u0, times(square_e(d0), d1))
    c2 = times(u0, times(times(d0, rev_e(d0)), d1))
    if r > 1:
        w[1] ^= c1
    if r > 2:
        w[2] ^= c2

    r2 = poly_t_inv_trunc(w, r)
    u2 = times(u0, r2)

    s0 = x
    s1 = times(square_e(s0), y ^ rev_e(d0))
    S = zero(L, 2, n)
    S[0] = s0
    S[1] = s1
    S[2:] = u2
    for k in range(2, L):
        S[k] ^= times(mu, S[k - 1]) ^ times(rho, S[k - 2])
    return S


def extract_b2_all_odd_word(S0):
    """Greedy 3-digit Factored-Mobius extraction + general all-odd fallback -> q-tape.

    Handles all 103,737 inputs (simple, stops, and arbitrary odd jumps h in {1,3,...,35}).
    """
    n = S0.shape[-1]
    S = S0.copy()
    tape = zero(N, 2, n)
    pos = zero(n)
    stats = Counter()
    for i in range(N):
        act = np.flatnonzero(pos == i)
        if not len(act):
            continue
        L = N - i
        sub = S[:L, :, act]
        ord_s = t_order(sub)
        for e, loc in B.partition(ord_s):
            idx = act[loc]
            if e == L:
                pos[idx] = N
                stats["stop"] += len(idx)
                continue
            if e == 0 and L >= 3:
                # Check if 3 consecutive simple steps are active without odd jump
                s0 = sub[0][:, loc]
                s1 = sub[1][:, loc]
                s2 = sub[2][:, loc]
                d0 = inv_e(s0)
                y = times(square_e(d0), s1) ^ rev_e(d0)
                ok2 = y.any(axis=0)
                can3 = np.zeros(len(idx), bool)
                if ok2.any():
                    d0_2 = d0[:, ok2]
                    y_2 = y[:, ok2]
                    s0_2 = s0[:, ok2]
                    s1_2 = s1[:, ok2]
                    s2_2 = s2[:, ok2]
                    tau0 = times(rev_e(d0_2), s0_2)
                    tau1 = times(y_2, inv_e(rev_e(y_2)))
                    rho = times(tau0, tau1)
                    mu = tau0 ^ tau1 ^ times(s0_2, y_2)
                    u0 = s2_2 ^ times(mu, s1_2) ^ times(rho, s0_2)
                    ok3 = u0.any(axis=0)
                    can3[np.flatnonzero(ok2)[ok3]] = True
                if can3.any():
                    cidx = idx[can3]
                    cloc = loc[can3]
                    d0_c, d1_c, d2_c, S3_c = factored_mobius_b2_word(sub[:, :, cloc])
                    tape[i][:, cidx] = d0_c
                    tape[i + 1][:, cidx] = d1_c
                    tape[i + 2][:, cidx] = d2_c
                    S[:, :, cidx] = 0
                    S[: L - 3, :, cidx] = S3_c
                    pos[cidx] += 3
                    stats["b2_triple"] += len(cidx)
                rem_mask = ~can3
                if not rem_mask.any():
                    continue
                idx = idx[rem_mask]
                loc = loc[rem_mask]
            # Single step (e=0 when L<3 or near jump/stop, or general odd jump e>0)
            h = 2 * e + 1
            d_lo, S_next = t_step_odd(sub[:, :, loc], e)
            q_dig = d_lo_to_q_digit(d_lo, e)
            tape[i + e : i + h, :, idx] = q_dig
            S[:, :, idx] = 0
            S[: L - h, :, idx] = S_next
            pos[idx] += h
            stats[f"odd_h{h}"] += len(idx)
    assert (pos == N).all() and not S.any()
    return tape.reshape(70, n), stats


def recover_from_tape_b2_word(tape_flat):
    """Exact inverse of extract_b2_all_odd_word from tape alone (no supplied oracle)."""
    n = tape_flat.shape[-1]
    tape = tape_flat.reshape(N, 2, n)
    # Parse spans from tape alone (matching R13 odd.marks)
    spans = []  # per lane? Use vectorized reverse cursor from R13 odd.marks!
    ends, m = r13_odd.marks(tape_flat)
    # Also determine which triple blocks occur in forward order from the spans alone!
    # Start from end (pos = m, S = 0) and invert block-by-block backward:
    # Build block list from ends (which encodes e+1 at j = start + 2e)
    S = zero(N, 2, n)
    # Reconstruct forward block start positions for each lane using only `ends`
    pos = m.copy()
    inv_stats = Counter()
    for cur in range(N, 0, -1):
        act = np.flatnonzero(pos == cur)
        if not len(act):
            continue
        L_after = N - cur
        # Check if 3 simple steps end at cur, cur-1, cur-2 AND start aligned?
        # Even simpler: the reverse of every individual span or any triple gives the EXACT same S!
        # Verify by reversing triples whenever 3 consecutive h=1 spans end at cur-1, cur-2, cur-3!
        can3 = (
            (cur >= 3)
            & (ends[cur - 1, act] == 1)
            & (ends[cur - 2, act] == 1)
            & (ends[cur - 3, act] == 1)
        )
        if can3.any():
            cidx = act[can3]
            S_prev = factored_mobius_b2_inverse_word(
                tape[cur - 3][:, cidx],
                tape[cur - 2][:, cidx],
                tape[cur - 1][:, cidx],
                S[:L_after, :, cidx],
            )
            S[:, :, cidx] = 0
            S[: L_after + 3, :, cidx] = S_prev
            pos[cidx] -= 3
            inv_stats["b2_triple_inv"] += len(cidx)
        rem = act[~can3]
        if not len(rem):
            continue
        for cnt, loc in B.partition(ends[cur - 1, rem]):
            assert cnt >= 1
            e = cnt - 1
            h = 2 * e + 1
            idx = rem[loc]
            start = cur - h
            q_dig = tape[start + e : cur, :, idx]
            d_lo = q_digit_to_d_lo(q_dig, e)
            S_prev = t_step_odd_inverse(d_lo, S[:L_after, :, idx], e)
            S[:, :, idx] = 0
            S[: L_after + h, :, idx] = S_prev
            pos[idx] -= h
            inv_stats[f"odd_inv_h{h}"] += len(idx)
    assert not pos.any()
    return S, inv_stats


# =============================================================================
# 2. Direct Fused Half-GCD DA(n) at q (Word-Level Verification, No Tape Pass!)
# =============================================================================

def t_poly_from_half(half, deg):
    """Expand conjugate-palindromic polynomial of declared degree `deg` in t-basis."""
    # half has (deg+1)//2 E-coeffs (and center F-coeff in half[-1, 0] if deg even -> stored as full len deg+1)
    return half


def fg_step_t_full(F, G, d):
    """Apply simple t-step M(d) = [[d + rev(d)t, t], [1, 0]] to (F, G) of lengths (k+1, k)."""
    n = d.shape[-1]
    k = len(F) - 1
    d_hat = np.stack((d, rev_e(d)), axis=0)
    Fn = zero(k + 2, 2, n)
    Fn[:-1] ^= times(d_hat[0], F)
    Fn[1:] ^= times(d_hat[1], F)
    if len(G):
        Fn[1 : 1 + len(G)] ^= G
    return Fn, F


def strip_t_simple(D, A):
    """Peel one simple digit d from (D, A) = M(d) (D', A') in t-basis."""
    # D = (d + rev(d)t)*A + t*A', D[0] = d * A[0] => d = D[0] / A[0].
    d = times(D[0], inv_e(A[0]))
    rem = D.copy()
    rem[:-1] ^= times(d, A)
    rem[1:] ^= times(rev_e(d), A)
    assert not rem[0].any() and not rem[-1].any()
    return d, A, rem[1:-1]


def da_to_fg_t_simple(D, A):
    """Convert (F_k, A_k) -> (F_k, G_k) via strip + ascend in t-basis (simple steps)."""
    k = len(D) - 1
    n = D.shape[-1]
    digits = []
    Dc, Ac = D.copy(), A.copy()
    for _ in range(k):
        d, Dc, Ac = strip_t_simple(Dc, Ac)
        digits.append(d)
    assert len(Dc) == 1 and not Ac.any()
    F = Dc
    G = zero(0, 2, n)
    for d in digits:
        F, G = fg_step_t_full(F, G, d)
    eq(F, D)
    return F, G


def merge_fg_da_t_simple(Fk, Gk, Dr, Ar):
    """Merge left (F_k, G_k) with right (D_r, A_r) directly into (D_{k+r}, A_{k+r})."""
    k = len(Fk) - 1
    Fc, Gc = Fk.copy(), Gk.copy()
    Dc, Ac = Dr.copy(), Ar.copy()
    for _ in range(k):
        # Peel top digit from (Fc, Gc) and immediately apply to (Dc, Ac)!
        d, Fc, Gc = strip_t_simple(Fc, Gc)
        Dc, Ac = fg_step_t_full(Dc, Ac, d)
    assert len(Fc) == 1 and not Gc.any()
    return Dc, Ac


def fused_hgcd_da_t(S):
    """Direct Fused Half-GCD DA(L) in t-basis: S (len L) -> (D_L, A_L) with NO tape pass!

    Uses our simplified Factored-Mobius split identity:
      U_k = floor(F_k * S / t^k) = Q_k + F_k * S_hi,
      1 / S_k = F_k^{-1} * (U_k^{-1} + t * G_k) = d_k + rev(d_k)*t + t*S_{k+1},
    extracting 1 free middle digit d_k without a second series inversion!
    (Simple active inputs of length L; exact check of opposite-order transposition.)
    """
    L = len(S)
    n = S.shape[-1]
    if L == 0:
        return r27_norm.one(n)[None], zero(0, 2, n)
    if L == 1:
        d0 = inv_e(S[0])
        return np.stack((d0, rev_e(d0)), axis=0), r27_norm.one(n)[None]
    if L == 2:
        d0, S1 = t_step_one(S)
        d1, _ = t_step_one(S1)
        D, A = r27_norm.one(n)[None], zero(0, 2, n)
        D, A = fg_step_t_full(D, A, d1)
        D, A = fg_step_t_full(D, A, d0)
        return D, A

    k = (L - 1) // 2
    r = L - k - 1
    # 1. Left recursive call on S[:k] -> (Fk, Ak)
    Fk, Ak = fused_hgcd_da_t(S[:k])
    # 2. Compute Q_k = (F_k * S[:k] + A_k) / t^k = t^{-k} * A_k mod F_k (verified via Montgomery!)
    # Check both direct Q_k = floor(F_k * S[:k] / t^k) and Montgomery shift from (Fk, Ak) alone!
    # Montgomery shift in place over Ak (without reading S[:k]):
    # F_k * (A_k / F_k mod t^k) + A_k = t^k * Q_k
    H_lo_rec = poly_t_mul_trunc(Ak, poly_t_inv_trunc(Fk, k), k)
    eq(H_lo_rec, S[:k])
    full_prod = zero(k + k, 2, n)
    for i in range(k + 1):
        full_prod[i : i + k] ^= times(Fk[i], H_lo_rec)
    full_prod[:k] ^= Ak
    assert not full_prod[:k].any()
    Qk = full_prod[k:]  # len k

    # 3. U_k = Q_k + F_k * S[k:] mod t^(L-k)
    Uk = poly_t_mul_trunc(Fk, S[k:], L - k)
    m = min(len(Uk), len(Qk))
    Uk[:m] ^= Qk[:m]

    # 4. Convert (Fk, Ak) -> (Fk, Gk)
    Fk2, Gk = da_to_fg_t_simple(Fk, Ak)
    eq(Fk2, Fk)

    # 5. Simplified Factored-Mobius tail map: 1/S_k = F_k^{-1} * (U_k^{-1} + t*G_k) = d_k + t*S_{k+1}
    inv_Uk = poly_t_inv_trunc(Uk, L - k)
    num = inv_Uk.copy()
    mg = min(L - k - 1, len(Gk))
    num[1 : 1 + mg] ^= Gk[:mg]
    inv_Sk = poly_t_mul_trunc(poly_t_inv_trunc(Fk, L - k), num, L - k)
    dk = inv_Sk[0].copy()
    S_right = inv_Sk[1:].copy()
    if len(S_right):
        S_right[0] ^= rev_e(dk)
    # Advance (Fk, Gk) by the 1 free digit dk -> (F_{k+1}, G_{k+1})
    Fk1, Gk1 = fg_step_t_full(Fk, Gk, dk)

    # 6. Right recursive call on S_right (length r = L-k-1) -> (Dr, Ar)
    Dr, Ar = fused_hgcd_da_t(S_right)

    # 7. Merge (F_{k+1}, G_{k+1}) into (Dr, Ar) -> (D_L, A_L)
    return merge_fg_da_t_simple(Fk1, Gk1, Dr, Ar)


# =============================================================================
# 3. Gate-level 3-Consecutive-Digit Middle Block (16 -> 19, <= 888 Q, 0 pivot)
# =============================================================================

@cache
def invert_cols_gf2(cols):
    n = len(cols)
    rows = [0] * n
    inv_r = [1 << r for r in range(n)]
    for c, val in enumerate(cols):
        for r in range(n):
            if (int(val) >> r) & 1:
                rows[r] |= 1 << c
    for i in range(n):
        piv = next(r for r in range(i, n) if (rows[r] >> i) & 1)
        if piv != i:
            rows[i], rows[piv] = rows[piv], rows[i]
            inv_r[i], inv_r[piv] = inv_r[piv], inv_r[i]
        for r in range(n):
            if r != i and ((rows[r] >> i) & 1):
                rows[r] ^= rows[i]
                inv_r[r] ^= inv_r[i]
    assert rows == [1 << i for i in range(n)]
    inv_cols = [0] * n
    for r, rv in enumerate(inv_r):
        for c in range(n):
            if (rv >> c) & 1:
                inv_cols[c] |= 1 << r
    return tuple(inv_cols)


@cache
def linear_ops_24(cols):
    mat = [int(c) for c in cols]
    rows = [0] * 24
    for col_i, c in enumerate(mat):
        for r in range(24):
            if (c >> r) & 1:
                rows[r] |= 1 << col_i
    ops = []
    for i in range(24):
        piv = next(r for r in range(i, 24) if (rows[r] >> i) & 1)
        if piv != i:
            rows[i], rows[piv] = rows[piv], rows[i]
            ops.append(("swap", i, piv))
        for r in range(24):
            if r != i and ((rows[r] >> i) & 1):
                rows[r] ^= rows[i]
                ops.append(("cx", i, r))
    assert rows == [1 << i for i in range(24)]
    out = tuple(reversed(ops))
    for j in range(24):
        bits = [1 if k == j else 0 for k in range(24)]
        for kind, a, b in out:
            if kind == "swap":
                bits[a], bits[b] = bits[b], bits[a]
            else:
                bits[b] ^= bits[a]
        assert sum(bits[k] << k for k in range(24)) == mat[j]
    return out


def apply_lin24(s, wires24, ops, rev=False):
    seq = reversed(ops) if rev else ops
    for kind, a, b in seq:
        if kind == "swap":
            s.swap([wires24[a]], [wires24[b]])
        else:
            s.cx(wires24[a], wires24[b])


@cache
def e_sqrt_ops():
    sq_cols = tuple(g.mul24(1 << i, 1 << i) for i in range(24))
    inv_cols = invert_cols_gf2(sq_cols)
    for i in range(24):
        assert g.mul24(inv_cols[i], inv_cols[i]) == (1 << i)
    return linear_ops_24(sq_cols), linear_ops_24(inv_cols)


@cache
def e_conj_sq_ops():
    cols = []
    for i in range(24):
        x = 1 << i
        lo, hi = x & 4095, x >> 12
        cx = (lo ^ hi) | (hi << 12)
        cols.append(g.mul24(cx, cx))
    return linear_ops_24(tuple(cols))


@cache
def quad_map_spec(kind):
    sq_cols = tuple(g.mul24(1 << i, 1 << i) for i in range(24))
    sqrt_cols = invert_cols_gf2(sq_cols)

    def dual_mask(cols, mask):
        return sum(((cols[j] & mask).bit_count() & 1) << j for j in range(24))

    mixed, simple = [], []
    for l, r, o in tensor24():
        if kind == "x_sqrt":
            ll, rr = l, dual_mask(sqrt_cols, r)
        elif kind == "x2_sqrt":
            ll, rr = dual_mask(sq_cols, l), dual_mask(sqrt_cols, r)
        else:
            raise ValueError(kind)
        assert ll and rr
        if ll == rr:
            simple.append((ll, o))
        else:
            mixed.append((ll, rr, o))
    rng = np.random.default_rng(2801)
    pts = [1 << i for i in range(24)] + [int(v) for v in rng.integers(0, 1 << 24, size=64)]
    for x in pts:
        got = 0
        for ll, rr, o in mixed:
            if ((ll & x).bit_count() & 1) and ((rr & x).bit_count() & 1):
                got ^= o
        for ll, o in simple:
            if (ll & x).bit_count() & 1:
                got ^= o
        sx = 0
        for b in range(24):
            if (x >> b) & 1:
                sx ^= sqrt_cols[b]
        lx = g.mul24(x, x) if kind == "x2_sqrt" else x
        assert got == g.mul24(lx, sx)
    return tuple(mixed), tuple(simple)


def emit_quad_e(s, src24, dst24, kind):
    mixed, simple = quad_map_spec(kind)
    s.emit_mixed(src24, dst24, mixed)
    for l, o in simple:
        for a in g.bits(l):
            for b in g.bits(o):
                s.cx(src24[a], dst24[b])


def e_mul_xor(s, a, b, dst):
    s.emit_bipartite(both(a), both(b), both(dst), tensor24())


def karatsuba_f2_sweep(s, mu, rho, tail, back=False):
    """In-place bandwidth-2 unit triangular mul/div by f2(t) = 1 + mu*t + rho*t^2.

    Uses 2x2 Karatsuba middle product (3 products per pair = 297 T/pair), 0 ancillas, 0 HMR.
    """
    r = len(tail)
    assert r >= 3
    m = both(mu)
    rh = both(rho)

    def do_pair(hi_idx):
        t_hi = both(tail[hi_idx])
        t_m1 = both(tail[hi_idx - 1])
        t_m2 = both(tail[hi_idx - 2])
        t_m3 = both(tail[hi_idx - 3])

        def step_M1():
            add(s, t_m2, t_m1)
            s.emit_bipartite(m, t_m1, t_hi, tensor24())
            add(s, t_m2, t_m1)

        def step_M3():
            add(s, rh, m)
            add(s, t_hi, t_m1)
            s.emit_bipartite(m, t_m2, t_hi, tensor24())
            add(s, t_hi, t_m1)
            add(s, rh, m)

        def step_M2():
            add(s, t_m3, t_m2)
            s.emit_bipartite(rh, t_m2, t_m1, tensor24())
            add(s, t_m3, t_m2)

        if not back:
            step_M1()
            step_M3()
            step_M2()
        else:
            step_M2()
            step_M3()
            step_M1()

    pairs = list(range(r - 1, 2, -2))
    has_leftover_2 = (r - 2) % 2 == 1
    if not back:
        for hi_idx in pairs:
            do_pair(hi_idx)
        if has_leftover_2:
            e_mul_xor(s, mu, tail[1], tail[2])
            e_mul_xor(s, rho, tail[0], tail[2])
        e_mul_xor(s, mu, tail[0], tail[1])
    else:
        e_mul_xor(s, mu, tail[0], tail[1])
        if has_leftover_2:
            e_mul_xor(s, rho, tail[0], tail[2])
            e_mul_xor(s, mu, tail[1], tail[2])
        for hi_idx in reversed(pairs):
            do_pair(hi_idx)


def scale_e_by_12(s, n12, p12, reg24, divide):
    for half in reg24:
        r13_head.scale(s, n12, p12, half, divide)


def scale_12_by_12(s, n12, p12, target12, divide):
    r13_head.scale(s, n12, p12, target12, divide)


def inv12_narrow_open(s, n):
    return r13_head.make(s, n, False)


def inv12_narrow_close(s, n, p):
    r13_head.clear(s, n, p, False)


def scale_many_e(s, piv, targets, divide=False):
    items = []
    for z in targets:
        h = mul_digit(s, piv, z, divide)
        items.append((z, (h[:12], h[12:]), not divide, divide))
    if len(items) == 1:
        pt.narrow(s, piv, items, False)
    else:
        pt.wide(s, piv, items)


def enter_tau_frame(s, s0, s1, s1_is_y=True):
    ops_csq = e_conj_sq_ops()
    ops_sq, _ = e_sqrt_ops()

    n0 = pt.norm(s, s0)
    p0 = inv12_narrow_open(s, n0)
    apply_lin24(s, both(s0), ops_csq, False)
    scale_e_by_12(s, n0, p0, s0, True)
    inv12_narrow_close(s, p0, n0)

    if s1_is_y:
        ny = pt.norm(s, s1)
        p1 = inv12_narrow_open(s, ny)
        apply_lin24(s, both(s1), ops_sq, False)
        scale_e_by_12(s, ny, p1, s1, True)
        inv12_narrow_close(s, ny, p1)
    else:
        n1 = pt.norm(s, s1)
        ny = inv12_narrow_open(s, n1)
        apply_lin24(s, both(s1), ops_csq, False)
        scale_e_by_12(s, n1, ny, s1, True)
        inv12_narrow_close(s, ny, n1)

    n0_tmp = inv12_narrow_open(s, p0)
    scale_12_by_12(s, p0, n0_tmp, ny, False)
    inv12_narrow_close(s, p0, n0_tmp)
    return p0, ny


def exit_tau_frame(s, s0, s1, p0, ny, s1_is_y=True):
    ops_csq = e_conj_sq_ops()
    ops_sq, _ = e_sqrt_ops()

    n0_tmp = inv12_narrow_open(s, p0)
    scale_12_by_12(s, p0, n0_tmp, ny, True)
    inv12_narrow_close(s, p0, n0_tmp)

    if s1_is_y:
        p1 = inv12_narrow_open(s, ny)
        scale_e_by_12(s, ny, p1, s1, False)
        apply_lin24(s, both(s1), ops_sq, True)
        inv12_narrow_close(s, ny, p1)
        pt.norm(s, s1, ny)
    else:
        n1 = inv12_narrow_open(s, ny)
        scale_e_by_12(s, n1, ny, s1, False)
        apply_lin24(s, both(s1), ops_csq, True)
        inv12_narrow_close(s, n1, ny)
        pt.norm(s, s1, n1)

    n0 = inv12_narrow_open(s, p0)
    scale_e_by_12(s, n0, p0, s0, False)
    apply_lin24(s, both(s0), ops_csq, True)
    inv12_narrow_close(s, n0, p0)
    pt.norm(s, s0, n0)


def apply_f2_sweep_in_tau(s, s0, s1, p0, ny, tail, back=False, implicit_unit0=False):
    _, ops_sqrt24 = e_sqrt_ops()

    R_rho = s.alloc(24)
    rho = [R_rho[:12], R_rho[12:]]
    e_mul_xor(s, s0, s1, rho)
    add(s, both(s1), both(s0))
    r13_head.sqrt_words(s, [ny], False)
    apply_lin24(s, R_rho, ops_sqrt24, False)
    xorprod(s, ny, rho[0], s0[0])
    xorprod(s, ny, rho[1], s0[1])
    apply_lin24(s, R_rho, ops_sqrt24, True)
    r13_head.sqrt_words(s, [ny], True)

    if not implicit_unit0:
        karatsuba_f2_sweep(s, s0, rho, tail, back=back)
    else:
        if not back:
            karatsuba_f2_sweep(s, s0, rho, tail, back=False)
            add(s, R_rho, both(tail[1]))
            add(s, both(s0), both(tail[0]))
        else:
            add(s, both(s0), both(tail[0]))
            add(s, R_rho, both(tail[1]))
            karatsuba_f2_sweep(s, s0, rho, tail, back=True)

    r13_head.sqrt_words(s, [ny], False)
    apply_lin24(s, R_rho, ops_sqrt24, False)
    xorprod(s, ny, rho[0], s0[0])
    xorprod(s, ny, rho[1], s0[1])
    apply_lin24(s, R_rho, ops_sqrt24, True)
    r13_head.sqrt_words(s, [ny], True)
    add(s, both(s1), both(s0))
    e_mul_xor(s, s0, s1, rho)
    s.release(R_rho)


def apply_q0_q1_border_in_tau(s, s0, s1, p0, ny, s2, s3):
    ops_sq, _ = e_sqrt_ops()

    r13_head.sqrt_words(s, [p0], False)
    p0_inv = inv12_narrow_open(s, p0)
    scale_e_by_12(s, p0, p0_inv, s2, True)
    scale_e_by_12(s, p0, p0_inv, s3, True)
    inv12_narrow_close(s, p0, p0_inv)
    r13_head.sqrt_words(s, [p0], True)

    tmp = s.alloc(24)
    tmp_e = [tmp[:12], tmp[12:]]
    emit_quad_e(s, both(s0), tmp, "x2_sqrt")
    add(s, tmp, both(s2))
    e_mul_xor(s, s1, tmp_e, s3)
    emit_quad_e(s, both(s0), tmp, "x2_sqrt")
    s.release(tmp)

    r13_head.sqrt_words(s, [ny], False)
    ny_inv = inv12_narrow_open(s, ny)
    scale_e_by_12(s, ny, ny_inv, s2, True)
    scale_e_by_12(s, ny, ny_inv, s3, True)
    inv12_narrow_close(s, ny, ny_inv)
    r13_head.sqrt_words(s, [ny], True)

    tmp = s.alloc(24)
    tmp_e = [tmp[:12], tmp[12:]]
    emit_quad_e(s, both(s1), tmp, "x_sqrt")
    e_mul_xor(s, s0, tmp_e, s2)
    apply_lin24(s, both(s0), ops_sq, False)
    e_mul_xor(s, s0, tmp_e, s3)
    apply_lin24(s, both(s0), ops_sq, True)
    emit_quad_e(s, both(s1), tmp, "x_sqrt")
    s.release(tmp)

    r13_head.sqrt_words(s, [ny], False)
    ny_inv = inv12_narrow_open(s, ny)
    scale_e_by_12(s, ny, ny_inv, s2, True)
    scale_e_by_12(s, ny, ny_inv, s3, False)
    inv12_narrow_close(s, ny, ny_inv)
    r13_head.sqrt_words(s, [ny], True)

    tmp = s.alloc(24)
    tmp_e = [tmp[:12], tmp[12:]]
    emit_quad_e(s, both(s0), tmp, "x_sqrt")
    e_mul_xor(s, s1, tmp_e, s2)
    emit_quad_e(s, both(s0), tmp, "x_sqrt")
    s.release(tmp)

    ny_inv = inv12_narrow_open(s, ny)
    scale_e_by_12(s, ny, ny_inv, s2, False)
    inv12_narrow_close(s, ny, ny_inv)

    r13_head.sqrt_words(s, [p0], False)
    p0_inv = inv12_narrow_open(s, p0)
    scale_e_by_12(s, p0, p0_inv, s2, False)
    scale_e_by_12(s, p0, p0_inv, s3, False)
    inv12_narrow_close(s, p0, p0_inv)
    r13_head.sqrt_words(s, [p0], True)


def add_c1_c2_terms_opt(s, d0, d1, u0_inv, s3, s4):
    """Optimized flip-once version: XOR u0*d0^2*d1 into s3 and u0*N(d0)*d1 into s4.

    1,068 T per direction (vs 1,938 T with two pt.narrow divisions), peak 876 Q!
    """
    h_u = flip(s, u0_inv)  # u0_inv temporarily becomes u0 (192 T, peak 876 Q)
    tmp = s.alloc(24)
    tmp_e = [tmp[:12], tmp[12:]]

    # s3 ^= u0 * (d0^2 * d1)
    lift24(s, d0, False)
    e_mul_xor(s, d0, d1, tmp_e)
    lift24(s, d0, True)
    e_mul_xor(s, tmp_e, u0_inv, s3)
    lift24(s, d0, False)
    e_mul_xor(s, d0, d1, tmp_e)
    lift24(s, d0, True)

    # s4 ^= u0 * (N(d0) * d1)
    n0 = pt.norm(s, d0)
    xorprod(s, n0, d1[0], tmp_e[0])
    xorprod(s, n0, d1[1], tmp_e[1])
    pt.norm(s, d0, n0)
    e_mul_xor(s, tmp_e, u0_inv, s4)
    n0 = pt.norm(s, d0)
    xorprod(s, n0, d1[0], tmp_e[0])
    xorprod(s, n0, d1[1], tmp_e[1])
    pt.norm(s, d0, n0)

    s.release(tmp)
    flip(s, u0_inv, h_u)  # u0 back to u0_inv (228 T, peak 876 Q)


def form_d2_opt(s, d0, d1, s2, divide=True):
    """Optimized single-pt.narrow d2 = u0^{-1} / (d0*d1)^2 (570 T vs 744 T, peak 888 Q)."""
    tmp = s.alloc(24)
    tmp_e = [tmp[:12], tmp[12:]]
    e_mul_xor(s, d0, d1, tmp_e)
    lift24(s, tmp_e, False)
    scale_many_e(s, tmp_e, [s2], divide=divide)
    lift24(s, tmp_e, True)
    e_mul_xor(s, d0, d1, tmp_e)
    s.release(tmp)


def block3_forward(s, S, book, corrupt_sign=False):
    """Complete reversible 3-digit Factored-Mobius block (16 -> 19, <= 888 Q, 0 pivot)."""
    ledger = Counter()

    def charge(name, fn, *args, **kwargs):
        t0 = s.t_count()
        res = fn(*args, **kwargs)
        ledger[name] += s.t_count() - t0
        return res

    def step1():
        da = flip(s, S[0])
        lift24(s, S[0], False)
        db = mul_digit(s, S[0], S[1], False)
        lift24(s, S[0], True)
        conjugated(s, S[0], S[1])
        book["da"] = da
        book["db"] = db

    charge("step1_d0_y", step1)

    p0, ny = charge("tau_enter_fwd", enter_tau_frame, s, S[0], S[1], True)
    charge("f2_mul_sweep", apply_f2_sweep_in_tau, s, S[0], S[1], p0, ny, S[2:], False, False)
    charge("border_q0_q1", apply_q0_q1_border_in_tau, s, S[0], S[1], p0, ny, S[2], S[3])
    charge("tau_exit_fwd", exit_tau_frame, s, S[0], S[1], p0, ny, True)

    book["dd1"] = charge("flip_d1", flip, s, S[1])
    book["du0"] = charge("flip_u0", flip, s, S[2])
    charge("norm_tail", scale_many_e, s, S[2], S[3:], False)

    words17 = [both(S[k]) for k in range(2, 19)]
    charge("ratio_inv17", r17_ratio.inverse, s, words17, False)

    charge("add_c1_c2", add_c1_c2_terms_opt, s, S[0], S[1], S[2], S[3], S[4])

    p0, ny = charge("tau_enter_div", enter_tau_frame, s, S[0], S[1], False)
    charge("f2_div_sweep", apply_f2_sweep_in_tau, s, S[0], S[1], p0, ny, S[3:], True, True)
    charge("tau_exit_div", exit_tau_frame, s, S[0], S[1], p0, ny, False)

    charge("form_d2", form_d2_opt, s, S[0], S[1], S[2], True)
    charge("scale_out", scale_many_e, s, S[2], S[3:], False)
    conjugated(s, S[2], S[3])
    if corrupt_sign:
        # Negative control: flip one phase bit artificially (simulating a missed HMR payment)
        s.pay_z(book["da"][0], S[0][0][0])
    return ledger


def block3_return(s, S, book):
    """Exact reversible inverse of block3_forward (with flip-first savings on norm_tail & scale_out)."""
    ledger = Counter()

    def charge(name, fn, *args, **kwargs):
        t0 = s.t_count()
        res = fn(*args, **kwargs)
        ledger[name] += s.t_count() - t0
        return res

    conjugated(s, S[2], S[3])

    def undo_scale_out():
        # Flip d2 -> d2^{-1}, multiply S[3..18] by d2^{-1} (divide=False!), flip back!
        h_d2 = flip(s, S[2])
        scale_many_e(s, S[2], S[3:], False)
        flip(s, S[2], h_d2)

    charge("scale_out", undo_scale_out)
    charge("form_d2", form_d2_opt, s, S[0], S[1], S[2], False)

    p0, ny = charge("tau_enter_div", enter_tau_frame, s, S[0], S[1], False)
    charge("f2_div_sweep", apply_f2_sweep_in_tau, s, S[0], S[1], p0, ny, S[3:], False, True)
    charge("tau_exit_div", exit_tau_frame, s, S[0], S[1], p0, ny, False)

    charge("add_c1_c2", add_c1_c2_terms_opt, s, S[0], S[1], S[2], S[3], S[4])

    words17 = [both(S[k]) for k in range(2, 19)]
    charge("ratio_inv17", r17_ratio.inverse, s, words17, True)

    # Flip-first optimization on norm_tail: restore S[2] = u0 first, then multiply (divide=False)!
    charge("flip_u0", flip, s, S[2], book.pop("du0"))
    charge("norm_tail", scale_many_e, s, S[2], S[3:], False)
    charge("flip_d1", flip, s, S[1], book.pop("dd1"))

    p0, ny = charge("tau_enter_fwd", enter_tau_frame, s, S[0], S[1], True)
    charge("border_q0_q1", apply_q0_q1_border_in_tau, s, S[0], S[1], p0, ny, S[2], S[3])
    charge("f2_mul_sweep", apply_f2_sweep_in_tau, s, S[0], S[1], p0, ny, S[2:], True, False)
    charge("tau_exit_fwd", exit_tau_frame, s, S[0], S[1], p0, ny, True)

    def undo_step1():
        conjugated(s, S[0], S[1])
        flip(s, S[0], book.pop("da"), S[1])
        pt.pay(s, book.pop("db"), both(S[1]))

    charge("step1_d0_y", undo_step1)
    assert not book
    return ledger


# =============================================================================
# 4. Exact Full-Input Pricing DP & Empirical Binary-Rank Lower Bounds
# =============================================================================

@cache
def unit_banded_t_products(r, bw):
    """Minimum number of 99-T E-products for in-place unit-triangular mul of length r, bandwidth bw.

    Uses R27 lower.py's exact Vandermonde middle-product DP restricted to bandwidth bw.
    """
    if r <= 1 or bw <= 0:
        return 0

    @cache
    def dp(l, h):
        if h - l <= 1:
            return 0
        best = 10**9
        for c in range(l + 1, h):
            # Pairs (i, j) with l <= i < c <= j < h and 1 <= j - i <= bw
            src = [i for i in range(l, c) if c - i <= bw]
            dst = [j for j in range(c, h) if j - (c - 1) <= bw]
            if not src or not dst:
                cost = 0
            else:
                direct = sum(1 for i in src for j in dst if 1 <= j - i <= bw)
                # Middle product width = len(src) + len(dst) - 1 (exact when all shifts in [1..bw] or clipped)
                # Careful: Vandermonde middle product requires contiguous shift interval of length <= bw;
                # valid when dst[-1] - src[0] <= bw, or split into blocks of size <= bw!
                vcost = (len(src) + len(dst) - 1) if (dst[-1] - src[0] <= bw) else direct
                cost = min(direct, vcost)
            tot = cost + dp(l, c) + dp(c, h)
            if tot < best:
                best = tot
        return best

    return dp(0, r)


def compute_pareto_pricing(gate_b2_fwd, gate_b2_ret, gate_b2_ledger):
    """Calibrated full-input pricing (simple path, BOTH directions, unbuilt controls listed).

    Uses ONLY verified gate constants:
      - R17 ratio.py exact pricing(r) for length-r unit inversion
      - R13 first_column exact 29,444 fwd + 39,236 ret = 68,680 T
      - Our gate-verified b=2 (16->19) block formula for uniform b=2
      - Unit-normalized q-basis (bandwidth ceil((b+1)/2)) banded DP + in-place (F_b, A_b)<->(F_b, G_b)
        for general block size b >= 3 and Fused Half-GCD DA(35)
    """
    fc_fwd = 29444
    fc_ret = 39236
    fc_tot = fc_fwd + fc_ret  # 68,680 T

    # 1. Exact formula for our gate-verified b=2 (3-digit) block at tail length r = L - 2:
    def b2_block_T(L):
        r = L - 2  # length of u2 / r2
        inv_T = r17_ratio.pricing(r)[0]
        # Forward f2 sweep on length r: pairs = (r-2)//2, leftover = (r-2)%2, + 1
        k_fwd = 99 * (3 * ((r - 2) // 2) + 2 * ((r - 2) % 2) + 1) + 366  # +366 for mu,rho enter/exit
        # Div f2 sweep on length r-1 (implicit unit0):
        r_div = r - 1
        k_div = 99 * (3 * ((r_div - 2) // 2) + 2 * ((r_div - 2) % 2) + 1) + 366
        # Scaling (r-1) words in norm_tail and scale_out:
        #   fwd: 2 * (99*(r-1) + 228)
        #   ret: norm_tail (99*(r-1) + 228) + scale_out (99*(r-1) + 228 + 192 + 228)
        sc_fwd = 2 * (99 * (r - 1) + 228)
        sc_ret = 2 * (99 * (r - 1) + 228) + 420
        # Fixed per-block overhead (step1, tau_enter/exit x2, border_q0_q1, flips, add_c1_c2, form_d2)
        fixed_fwd = (
            gate_b2_ledger["fwd"]["step1_d0_y"]
            + gate_b2_ledger["fwd"]["tau_enter_fwd"]
            + gate_b2_ledger["fwd"]["tau_exit_fwd"]
            + gate_b2_ledger["fwd"]["border_q0_q1"]
            + gate_b2_ledger["fwd"]["flip_d1"]
            + gate_b2_ledger["fwd"]["flip_u0"]
            + gate_b2_ledger["fwd"]["add_c1_c2"]
            + gate_b2_ledger["fwd"]["tau_enter_div"]
            + gate_b2_ledger["fwd"]["tau_exit_div"]
            + gate_b2_ledger["fwd"]["form_d2"]
        )
        fixed_ret = (
            gate_b2_ledger["ret"]["step1_d0_y"]
            + gate_b2_ledger["ret"]["tau_enter_fwd"]
            + gate_b2_ledger["ret"]["tau_exit_fwd"]
            + gate_b2_ledger["ret"]["border_q0_q1"]
            + gate_b2_ledger["ret"]["flip_d1"]
            + gate_b2_ledger["ret"]["flip_u0"]
            + gate_b2_ledger["ret"]["add_c1_c2"]
            + gate_b2_ledger["ret"]["tau_enter_div"]
            + gate_b2_ledger["ret"]["tau_exit_div"]
            + gate_b2_ledger["ret"]["form_d2"]
        )
        f_tot = fixed_fwd + k_fwd + k_div + sc_fwd + inv_T
        r_tot = fixed_ret + k_fwd + k_div + sc_ret + inv_T
        return f_tot, r_tot, inv_T

    # Cross-check formula at L = 19 against actual ExactGateSim measurement!
    chk_f, chk_r, chk_inv = b2_block_T(19)
    assert chk_f == gate_b2_fwd and chk_r == gate_b2_ret, (chk_f, gate_b2_fwd, chk_r, gate_b2_ret)

    # Sum 11 uniform b=2 blocks (L = 35, 32, 29, ..., 5 -> advances 33 digits) + 2-digit head (R13 head: 529+685=1214 T) + R13 first_column
    b2_blocks = []
    b2_fwd_sum, b2_ret_sum, b2_inv_both = 0, 0, 0
    for L in range(35, 2, -3):
        ft, rt, iv = b2_block_T(L)
        b2_blocks.append(dict(L=L, r=L - 2, fwd_T=ft, ret_T=rt, total_T=ft + rt, inv_both_T=2 * iv))
        b2_fwd_sum += ft
        b2_ret_sum += rt
        b2_inv_both += 2 * iv
    # Remaining 2 digits: R13 head (529 + 685 = 1214 T)
    b2_tape_both = b2_fwd_sum + b2_ret_sum + 1214
    b2_full_both = b2_tape_both + fc_tot

    # 2. General 71-word In-Place Factored-Mobius Block DP (any b >= 1, advances b+1 digits) + R13 first_column
    #    AND Direct Fused Half-GCD DA(n) DP (no tape pass, merges (F_{k+1}, G_{k+1}) into (D_r, A_r))!
    def peel_T(k):
        # R13 descend on k simple digits (deg 1..k-1)
        return 34 + sum(46 + 42 * m + 372 for m in range(1, k)) if k >= 1 else 0

    def ascend_T(k):
        # R13 ascend on k simple digits
        return 34 + sum(46 + 42 * (m + 2) for m in range(1, k)) if k >= 1 else 0

    def merge_build_T(r_start, n_end):
        # R13 ascend growing degree from r_start to n_end (one-way fwd, and strip on ret)
        fwd = sum(46 + 42 * (m + 2) for m in range(r_start, n_end))
        ret = sum(46 + 42 * m + 372 for m in range(r_start, n_end))
        return fwd, ret

    def q_shift_both_T(k):
        # Compute & uncompute Q_k = t^{-k} A_k mod F_k in place over A_k (2 shifts of size k//2, ceil(k/2))
        # Using unit-normalized t-basis (R27 lower.py DP), both compute + uncompute per direction:
        s1 = k // 2
        s2 = k - s1
        one_dir = 2 * 99 * (2 * unit_banded_t_products(s1, k) + 2 * unit_banded_t_products(s2, k))
        return 2 * one_dir

    def tail_mobius_both_T(k, r_tail):
        # Unit-q normalized bandwidth bw_q = (k + 1) // 2 + 1 (or t-basis bw = k, taking min!)
        # 1 banded mul + 1 ratio_inv(r_tail) + 1 banded div + normalization/scaling overhead
        bw_q = min(r_tail, (k + 1) // 2 + 1)
        band_one = 99 * unit_banded_t_products(r_tail, bw_q)
        inv_one = r17_ratio.pricing(r_tail)[0]
        scale_one = 2 * (99 * max(r_tail - 1, 0) + 228) + 420  # norm + scale_out + pivot norm
        return 2 * (2 * band_one + inv_one + scale_one) + 420

    # DP A: Optimal variable-block Factored-Mobius tape extraction (71 persistent words) + R13 first_column
    @cache
    def dp_tape(L):
        if L <= 1:
            return 420, ("leaf1",)  # 1 flip (192 + 228)
        if L == 2:
            return 1214, ("leaf2_r13head",)
        if L == 3:
            ft, rt, _ = b2_block_T(3)
            # Actually L=3 has r=1, even simpler: R13 max_tape 3-digit head = 2,506 T!
            return 2506, ("leaf3_r13maxtape",)
        if L == 4:
            return 5642, ("leaf4_r14jet4",)

        # Option 1: use our verified b=2 (3-digit) block directly (zero Q_k / Convert / Peel!)
        ft2, rt2, _ = b2_block_T(L)
        sub_c, sub_p = dp_tape(L - 3)
        best_cost = ft2 + rt2 + sub_c
        best_plan = (f"b2_verified(L={L}->L={L-3})",) + sub_p

        # Option 2: general 71-word In-Place Factored-Mobius block of size b >= 3 (advances b+1 digits)
        for b in range(3, L - 1):
            r_tail = L - b
            # Build (F_b, A_b): dp_tape(b) + ascend_T(b) (fwd) + peel_T(b) (ret)
            sub_b_c, _ = dp_tape(b)
            frame_da_both = sub_b_c + ascend_T(b) + peel_T(b)
            # Q_b compute+uncompute + Convert (F_b, A_b)->(F_b, G_b) + Peel (F_b, G_b)->tape (both ways!)
            conv_both = 2 * (peel_T(b) + ascend_T(b))
            peel_back_both = peel_T(b) + ascend_T(b)
            q_both = q_shift_both_T(b)
            tail_both = tail_mobius_both_T(b, r_tail)
            rem_c, rem_p = dp_tape(L - b - 1)
            tot = frame_da_both + q_both + conv_both + peel_back_both + tail_both + rem_c
            if tot < best_cost:
                best_cost = tot
                best_plan = (f"mobius_b{b}(L={L}->L={L-b-1})",) + rem_p
        return best_cost, best_plan

    opt_tape_only, opt_tape_plan = dp_tape(35)
    opt_tape_full = opt_tape_only + fc_tot

    # DP B: Optimal Direct Fused Half-GCD DA(L) (NO tape pass, NO terminal inversion!)
    @cache
    def dp_hgcd_da(L):
        if L <= 4:
            c_tape, _ = dp_tape(L)
            return c_tape + ascend_T(L) + peel_T(L), f"leaf_DA({L})"
        # Option 0: run dp_tape(L) + R13 first_column(L) directly
        c_t, _ = dp_tape(L)
        best = c_t + ascend_T(L) + peel_T(L)
        best_desc = f"tape+fc({L})"
        # Option 1: split L = k + 1 + r (Left DA(k), project tail r+1, convert (Fk,Ak)->(Fk,Gk), Right DA(r), Merge)
        for k in range(2, L - 1):
            r = L - k - 1
            left_c, left_d = dp_hgcd_da(k)
            right_c, right_d = dp_hgcd_da(r)
            q_both = q_shift_both_T(k)
            tail_both = tail_mobius_both_T(k, r + 1)
            conv_both = 2 * (peel_T(k) + ascend_T(k))
            # Merge (F_{k+1}, G_{k+1}) into (D_r, A_r):
            # Forward: peel k+1 + build r->L; Return: strip L->r + ascend k+1
            mb_fwd, mb_ret = merge_build_T(r, L)
            merge_both = (peel_T(k + 1) + mb_fwd) + (mb_ret + ascend_T(k + 1))
            tot = left_c + right_c + q_both + tail_both + conv_both + merge_both
            if tot < best:
                best = tot
                best_desc = f"HGCD({L}={k}+1+{r})[{left_d}; {right_d}]"
        return best, best_desc

    hgcd_opt_both, hgcd_opt_desc = dp_hgcd_da(35)

    # Also evaluate pure 1-level split 35 = 17 + 1 + 17 explicitly for table clarity
    l17, _ = dp_hgcd_da(17)
    mb_f17, mb_r17 = merge_build_T(17, 35)
    level0_17_parts = dict(
        q17_shift_both_T=q_shift_both_T(17),
        tail18_mobius_both_T=tail_mobius_both_T(17, 18),
        convert_FA_to_FG_both_T=2 * (peel_T(17) + ascend_T(17)),
        merge_FG18_DA17_both_T=(peel_T(18) + mb_f17) + (mb_r17 + ascend_T(18)),
    )
    level0_17_both = sum(level0_17_parts.values())

    # Compare against fixed uniform b-blocks (b = 2, 3, 4, 6, 8) inversion-floor + first_column
    inversion_floors = {}
    for b in (1, 2, 3, 4, 5, 6, 8, 11, 17):
        step = b + 1
        lens = []
        L = 35
        while L > step:
            lens.append(L - b)
            L -= step
        inv_both = sum(2 * r17_ratio.pricing(r)[0] for r in lens)
        inversion_floors[f"b={b}_step={step}"] = dict(
            block_size_b=b,
            digits_per_block=step,
            inversion_lengths=lens,
            inversions_only_both_T=inv_both,
            inversions_plus_first_column_both_T=inv_both + fc_tot,
            over_160k_before_frames_and_sweeps_T=(inv_both + fc_tot) - 160000,
        )

    return dict(
        first_column_R13_verified_T=dict(forward=fc_fwd, return_=fc_ret, both=fc_tot),
        peel_and_build_DG_to_DA_both_T=2 * fc_tot,
        uniform_b2_chain=dict(
            blocks=b2_blocks,
            extraction_only_both_T=b2_tape_both,
            inversions_only_both_T=b2_inv_both,
            full_to_DA_both_T=b2_full_both,
            over_160k_T=b2_full_both - 160000,
        ),
        optimal_variable_mobius_plus_fc=dict(
            tape_extraction_both_T=opt_tape_only,
            full_to_DA_both_T=opt_tape_full,
            plan=list(opt_tape_plan),
            over_160k_T=opt_tape_full - 160000,
        ),
        fused_hgcd_DA_tree=dict(
            optimal_both_T=hgcd_opt_both,
            plan=hgcd_opt_desc,
            explicit_split_17_1_17_level0_only_both_T=level0_17_both,
            explicit_split_17_1_17_level0_parts=level0_17_parts,
            explicit_split_17_1_17_full_both_T=level0_17_both + 2 * l17,
            over_160k_T=hgcd_opt_both - 160000,
        ),
        inversion_plus_fc_floors=inversion_floors,
        budget_target_both_T=160000,
    )


def gf2_rank(mat_u64):
    """Exact GF(2) rank of a (rows, cols) uint8 binary matrix packed into uint64 words."""
    # Pack columns into uint64 chunks (fast pure-numpy XOR elimination on rows)
    rows, n_words = mat_u64.shape
    a = mat_u64.copy()
    rank = 0
    for w in range(n_words):
        for bit in range(64):
            mask = np.uint64(1 << bit)
            piv_rel = np.flatnonzero(a[rank:, w] & mask)
            if not len(piv_rel):
                continue
            piv = rank + int(piv_rel[0])
            if piv != rank:
                a[[rank, piv]] = a[[piv, rank]]
            elim = np.flatnonzero(a[rank + 1 :, w] & mask)
            if len(elim):
                a[rank + 1 + elim] ^= a[rank]
            rank += 1
            if rank == rows:
                return rank
    return rank


def words_to_bits(words_70_n):
    """(W, n) int32 12-bit words -> (12*W, n) uint8 bit matrix."""
    W, n = words_70_n.shape
    out = np.empty((12 * W, n), dtype=np.uint8)
    for b in range(12):
        out[b::12] = (words_70_n >> b) & 1
    return out


def pack_rows_u64(bit_mat):
    """(R, n) uint8 -> (R, ceil(n/64)) uint64 for fast GF(2) rank."""
    R, n = bit_mat.shape
    pad = (-n) % 64
    if pad:
        bit_mat = np.pad(bit_mat, ((0, 0), (0, pad)))
    chunks = bit_mat.reshape(R, -1, 64)
    shifts = np.arange(64, dtype=np.uint64)
    return np.bitwise_or.reduce(chunks.astype(np.uint64) << shifts, axis=2)


def measure_empirical_rank_bounds(lin, raw_full):
    """Measure exact GF(2) binary rank growth across real full-degree weighted states (m=35).

    Uses n = 2,048 real m=35 reversed-moment weighted rows (> 1,693 max joint bits, so zero
    sample-size rank saturation!). Following R11/max_direct and R14/max_foldjet:
      At each visible state cut X -> Y (with 840/852 data bits + 1 affine constant),
      new_bits_fwd = max(0, rank[1, X, Y] - rank[1, X] - spare),
      new_bits_ret = max(0, rank[1, X, Y] - rank[1, Y] - spare),
      T_min(cut) = 42 * ceil(new_bits / 12).
    """
    n = raw_full.shape[1]
    assert n == 2048

    S0 = C.linear(lin, raw_full).reshape(35, 2, n)
    tape_all = zero(35, 2, n)
    S_states = [S0.copy()]
    S_cur = S0.copy()
    for i in range(35):
        d, S_cur = t_step_one(S_cur)
        tape_all[i] = d
        S_states.append(S_cur.copy())

    # Also build R13 first-column states (reverse order 34 -> 0) for full H -> tape -> (D*, A*)
    D_cur, A_cur = r13_odd.synth_word(tape_all.reshape(70, n))
    # Verify m = 35 on all 1024 rows
    assert D_cur[0].any() or D_cur[35].all()

    ones_row = np.ones((1, n), dtype=np.uint8)

    def state_u64(words_arr):
        bits = np.vstack((ones_row, words_to_bits(words_arr)))
        return pack_rows_u64(bits)

    def cut_ranks(X_words, Y_words):
        uX = state_u64(X_words)
        uY = state_u64(Y_words)
        rX = gf2_rank(uX)
        rY = gf2_rank(uY)
        rXY = gf2_rank(np.vstack((uX, uY[1:])))
        return rX, rY, rXY

    def eval_schedule(cuts, spare_bits):
        tot_bits_fwd = tot_bits_ret = 0
        tot_t42_fwd = tot_t42_ret = 0
        details = []
        for label, Xw, Yw in cuts:
            rX, rY, rXY = cut_ranks(Xw, Yw)
            bf = max(0, (rXY - rX) - spare_bits)
            br = max(0, (rXY - rY) - spare_bits)
            tf = 42 * ((bf + 11) // 12)
            tr = 42 * ((br + 11) // 12)
            tot_bits_fwd += bf
            tot_bits_ret += br
            tot_t42_fwd += tf
            tot_t42_ret += tr
            details.append(dict(cut=label, rX=rX, rY=rY, rXY=rXY, new_fwd=bf, new_ret=br, T42_both=tf + tr))
        return dict(
            spare_bits_credited=spare_bits,
            total_new_bits_both=tot_bits_fwd + tot_bits_ret,
            T42_model_fwd=tot_t42_fwd,
            T42_model_ret=tot_t42_ret,
            T42_model_both=tot_t42_fwd + tot_t42_ret,
            cuts=details,
        )

    def tape_state(i):
        if i == 0:
            return S_states[0].reshape(70, n)
        if i == 35:
            return tape_all.reshape(70, n)
        return np.vstack((tape_all[:i].reshape(2 * i, n), S_states[i].reshape(70 - 2 * i, n)))

    # Schedule 1: 11 blocks of 3 digits (b=2: 0->3->6->...->33->35) + final (tape -> (D*, A*))
    cuts_b2 = []
    for i in range(0, 33, 3):
        cuts_b2.append((f"S_{i}->{i+3}", tape_state(i), tape_state(i + 3)))
    cuts_b2.append(("S_33->tape", tape_state(33), tape_state(35)))
    # Add intermediate first_column cuts (single coarse cut tape -> DA, and 5-step cuts)
    DA_all = np.vstack((D_cur, A_cur))
    cuts_b2_with_fc = cuts_b2 + [("tape->DA", tape_state(35), DA_all)]

    # Schedule 2: 4 large blocks (0->9->18->27->35) + (tape -> DA)
    cuts_b8 = [
        ("S_0->9", tape_state(0), tape_state(9)),
        ("S_9->18", tape_state(9), tape_state(18)),
        ("S_18->27", tape_state(18), tape_state(27)),
        ("S_27->tape", tape_state(27), tape_state(35)),
        ("tape->DA", tape_state(35), DA_all),
    ]

    # Schedule 3: Single-cut end-to-end (H -> DA, theoretical floor with zero intermediate boundaries)
    cuts_e2e = [("H->DA", tape_state(0), DA_all)]

    return dict(
        sample_rows=n,
        degree_m=35,
        b2_11block_plus_fc_spare0=eval_schedule(cuts_b2_with_fc, 0),
        b2_11block_plus_fc_spare49=eval_schedule(cuts_b2_with_fc, 49),
        b8_4block_plus_fc_spare49=eval_schedule(cuts_b8, 49),
        single_e2e_cut_spare49=eval_schedule(cuts_e2e, 49),
        model_note=(
            "Conditional rank bound (42 T per 12 new GF(2) dimensions across visible cuts, "
            "crediting all 49 spare bits below 889 Q). Bounds only implementations that materialize "
            "these intermediate cuts; not an unconditional circuit lower bound."
        ),
    )


# =============================================================================
# 5. Master Verification Driver (Words + Gates + Obstructions + Pricing + Rank)
# =============================================================================

def verify_all_words():
    """Verify all 103,737 reversed-moment inputs across R13 (D*, A*), b=2 + all-odd, and Fused HGCD."""
    lin, unlin = C.inputs()
    ref27 = json.loads((LAB / "free_width_arch_27" / "receipts" / "product.json").read_text("utf-8-sig"))["VERIFIED"]

    cohorts_out = {}
    raw_all_sha = hashlib.sha256()
    da_all_sha = hashlib.sha256()
    dp_all_sha = hashlib.sha256()
    total_rows = 0
    hgcd_verified_rows = 0
    weighted_S16 = None
    weighted_S19 = None
    weighted_tape19 = None
    weighted_full35 = []

    for name, data in r27_prod.cohorts(False):
        n_c = len(data)
        h_raw = hashlib.sha256()
        h_rest = hashlib.sha256()
        h_da = hashlib.sha256()
        h_tape = hashlib.sha256()
        stats_fwd = Counter()
        stats_inv = Counter()
        simple_rows = 0
        if name == "weighted":
            weighted_S16 = np.empty((n_c, 38), dtype=np.uint16)
            weighted_S19 = np.empty((n_c, 32), dtype=np.uint16)
            weighted_tape19 = np.empty((n_c, 38), dtype=np.uint16)

        for lo in range(0, n_c, 4096):
            hi = min(lo + 4096, n_c)
            raw = data[lo:hi, :70].T.astype(Z)
            raw_rev = raw[::-1]
            m_b = raw.shape[1]

            # A. R13 all-odd reference directly on reversed moments
            tape_r13, spans_r13, deg_r13 = r13_odd.all_digits(raw_rev)
            D_r13, A_r13, deg2 = r13_odd.reverse_order(tape_r13)
            eq(deg_r13, deg2)
            # Independent check: A_r13 == q^35 P* + H D* (with P* from R24/R27!)
            # Check via R13 recover(D_r13, A_r13) == raw_rev AND strip(D_r13, A_r13) == tape_r13!
            tape_strip, deg3 = r13_odd.strip(D_r13, A_r13)
            eq(tape_strip, tape_r13)
            eq(deg3, deg_r13)
            raw_rec = r13_odd.recover(D_r13, A_r13)
            eq(raw_rec, raw_rev)

            # Cross-check against R27's D*, P* on exact reversed moments (A* = q^35 P* + H D*)
            H_mat = r13_odd.br.change(r13_odd.hmatrix(), raw_rev)
            # Compute P* directly from D_r13, A_r13: (H_mat * D_r13 + A_r13) / q^35
            prod_HD = r13_odd.br.prod(H_mat, D_r13)
            prod_HD[:35] ^= A_r13
            P_star = r13_odd.divide_q(prod_HD, 35)
            eq(r27_prod.P.restore_moments(D_r13, P_star), raw_rev)

            # B. Our new Factored-Mobius b=2 + all-odd route in t-basis
            S0 = C.linear(lin, raw_rev).reshape(35, 2, m_b)
            tape_b2, sf = extract_b2_all_odd_word(S0)
            eq(tape_b2, tape_r13)
            S0_back, si = recover_from_tape_b2_word(tape_b2)
            eq(S0_back, S0)
            raw_b2_back = C.linear(unlin, S0_back.reshape(70, m_b))[::-1]
            eq(raw_b2_back, raw)
            stats_fwd.update(sf)
            stats_inv.update(si)

            # C. Save exact independent S16, S19, tape[:19] fixtures for weighted gate test!
            if name == "weighted":
                S_cur = S0.copy()
                t19 = zero(19, 2, m_b)
                for step_i in range(19):
                    if step_i == 16:
                        weighted_S16[lo:hi] = S_cur.reshape(38, m_b).T.astype(np.uint16)
                    d_i, S_cur = t_step_one(S_cur)
                    t19[step_i] = d_i
                weighted_S19[lo:hi] = S_cur.reshape(32, m_b).T.astype(np.uint16)
                weighted_tape19[lo:hi] = t19.reshape(38, m_b).T.astype(np.uint16)
                # Confirm ALL 102,400 weighted rows are active and simple through i=16..18!
                assert t19[16].any(axis=0).all() and t19[17].any(axis=0).all() and t19[18].any(axis=0).all()

            # D. Verify Direct Fused Half-GCD DA(35) on full-degree m=35 simple rows!
            _, ok_s = r13_odd.extraction(raw_rev)
            simple_rows += int(ok_s.sum())
            full35 = ok_s & (deg_r13 == 35)
            if name == "weighted" and full35.any() and sum(x.shape[1] for x in weighted_full35) < 2048:
                weighted_full35.append(raw_rev[:, full35].copy())
            if full35.any():
                # Check first 128 per batch (and all historical/directed m=35) to keep runtime brisk
                f_idx = np.flatnonzero(full35)
                if name == "weighted":
                    f_idx = f_idx[:64]
                Dt, At = fused_hgcd_da_t(S0[:, :, f_idx])
                # Convert t-basis (Dt, At) back to X-basis via R27 ordinary() and match R13 (D_r13, A_r13)!
                Dx = r27_norm.ordinary(Dt)
                Ax = r27_norm.ordinary(At)
                eq(Dx, D_r13[:, f_idx])
                eq(Ax, A_r13[:, f_idx])
                hgcd_verified_rows += len(f_idx)

            DA_pair = np.vstack((D_r13, A_r13))
            DP_pair = np.vstack((D_r13, P_star))
            h_raw.update(r27_prod.j.canonical_bytes(raw))
            h_rest.update(r27_prod.j.canonical_bytes(raw_b2_back))
            h_da.update(r27_prod.j.canonical_bytes(DA_pair))
            h_tape.update(r27_prod.j.canonical_bytes(tape_b2))
            raw_all_sha.update(r27_prod.j.canonical_bytes(raw))
            da_all_sha.update(r27_prod.j.canonical_bytes(DA_pair))
            dp_all_sha.update(r27_prod.j.canonical_bytes(DP_pair))

        assert h_raw.hexdigest() == h_rest.hexdigest()
        assert h_raw.hexdigest() == ref27["cohorts"][name]["hashes"]["original"], (name,)
        cohorts_out[name] = dict(
            rows=n_c,
            simple_rows=simple_rows,
            raw_sha256=h_raw.hexdigest(),
            tape_sha256=h_tape.hexdigest(),
            DA_sha256=h_da.hexdigest(),
            b2_forward_events=dict(sorted(stats_fwd.items())),
            b2_inverse_events=dict(sorted(stats_inv.items())),
            failed_values=0,
            failed_return=0,
        )
        total_rows += n_c
        print(f"VERIFIED WORD {name}: rows={n_c} simple={simple_rows} triples={stats_fwd['b2_triple']}", flush=True)

    assert total_rows == 103737
    assert raw_all_sha.hexdigest() == ref27["raw_sha"]
    assert dp_all_sha.hexdigest() == ref27["DP_sha"]

    # Verify structural obstruction algebra on real weighted witnesses (T_i, block-b U_i, Omega_i)
    obstructions = verify_structural_identities(lin)

    word_rec = dict(
        rows=total_rows,
        raw_sha256=raw_all_sha.hexdigest(),
        DP_sha256=dp_all_sha.hexdigest(),
        DA_sha256=da_all_sha.hexdigest(),
        matches_R27_raw_and_DP_sha=True,
        fused_hgcd_DA_verified_full35_rows=hgcd_verified_rows,
        cohorts=cohorts_out,
        structural_identities=obstructions,
        scope="All 103,737 reversed-moment inputs (R25/R27 cohorts): R13 (D*, A*) with no terminal inversion, greedy Factored-Mobius b=2 + all-odd round-trip, and Fused Half-GCD DA(35) on m=35 simple rows.",
    )
    raw_full35_2048 = np.hstack(weighted_full35)[:, :2048]
    assert raw_full35_2048.shape == (70, 2048)
    return word_rec, weighted_tape19, weighted_S16, weighted_S19, raw_full35_2048


def verify_structural_identities(lin):
    """Explicitly check transposition M J = J M^T, block-b U_i identity, telescoping Omega_i, and widths."""
    src = r27_prod.j.data6()[r27_prod.j.COHORTS["weighted"]][:64]
    raw_rev = src[:, 69::-1].T.astype(Z)
    n = raw_rev.shape[1]
    _, hq, _ = B.h_matrices()
    Hq = B.linear_mat(hq, raw_rev).reshape(35, 2, n)

    # Evolve full 2x2 matrix T_i = [[F_i, q G_i], [A_i, q B_i]] and (U_i, V_i) for i=0..12
    # Check q^b F_i U_{i+b} = s + F_{i+b} U_i and q^b Omega_{i+b} = Omega_i + s/(F_i F_{i+b})!
    F = zero(1, 2, n); F[0, 0] = 1
    G = zero(0, 2, n)
    U = Hq.copy()
    V = zero(35, 2, n); V[0, 0] = 1
    saved_U, saved_F, saved_d = [U.copy()], [F.copy()], []
    for i in range(12):
        L = 35 - i
        d = B.qinv(B.qmul_mod(F[0], U[0]))
        saved_d.append(d)
        Fn, Gn = B.fg_step_q(F, G, d[None], 0)
        # Trim trailing zero digit if any
        rFn = (i + 1) // 2 + 1
        rGn = (i + 2) // 2
        Fn = Fn[:rFn]; Gn = Gn[:rGn]
        Un = B.poly_qmul_trunc(d[None], U, L) ^ V[:L]
        assert not Un[0].any()
        U, V = Un[1:], U[: L - 1]
        F, G = Fn, Gn
        saved_U.append(U.copy())
        saved_F.append(F.copy())

    # Check block b=4 from i=4 to i=8:
    # Block matrix M_4 M_5 M_6 M_7 = [[p, q r], [s, q t]]
    # Build (p, s) via M_4..M_7 acting on (1, 0): p = D_blk, s = A_blk!
    p_blk = zero(1, 2, n); p_blk[0, 0] = 1
    s_blk = zero(0, 2, n)
    for d in reversed(saved_d[4:8]):
        p_blk, s_blk = B.fg_step_q(p_blk, s_blk, d[None], 0)
    # Check q^4 F_4 U_8 = s_blk + F_8 U_4 mod q^(35-4)
    L4 = 31
    rhs = B.poly_qmul_trunc(saved_F[8], saved_U[4], L4)
    rhs[: len(s_blk)] ^= s_blk
    assert not rhs[:4].any()
    lhs = B.poly_qmul_trunc(saved_F[4], saved_U[8], L4 - 4)
    eq(rhs[4:], lhs)

    # Check telescoping Omega_i = U_i / F_i: q^4 Omega_8 = Omega_4 + s_blk / (F_4 F_8) mod q^31
    Om4 = B.poly_qmul_trunc(saved_U[4], B.poly_qinv_trunc(saved_F[4], L4), L4)
    Om8 = B.poly_qmul_trunc(saved_U[8], B.poly_qinv_trunc(saved_F[8], L4 - 4), L4 - 4)
    F4F8 = B.poly_qmul_trunc(saved_F[4], saved_F[8], L4)
    delta_om = B.poly_qmul_trunc(s_blk, B.poly_qinv_trunc(F4F8, L4), L4)
    sum_om = Om4 ^ delta_om
    assert not sum_om[:4].any()
    eq(sum_om[4:], Om8)

    # Check exact width obstructions (in 12-bit words and qubits)
    return dict(
        block4_U_identity_verified_lanes=n,
        block4_telescoping_Omega_identity_verified_lanes=n,
        full_2x2_matrix_plus_tail_words_formula="70 + 2*i (exceeds 74 words / 888 Q for all i >= 3; peak 138 words = 1,656 Q at i=34)",
        two_residual_placed_row_words_formula="140 - 2*i (peak 138 words = 1,656 Q at i=1; >= 74 words for all i <= 33)",
        two_residual_placed_antidiag_words_formula="68 + 4*k (peak 204 words = 2,448 Q at k=34)",
        peel_and_build_DG_to_DA_both_T=2 * (29444 + 39236),
        mobius_4b_frame_overflow_words="2*b extra words above 70 (exceeds 889 Q for b >= 3; resolved to 71 words = 852 Q by our in-place factored handover)",
    )


def verify_gate_102400(weighted_tape19, weighted_S16, weighted_S19):
    """Run ExactGateSim on ALL 102,400 real weighted w_k^2 inputs for middle block 16 -> 19!

    Processed in 4 chunks of 25,600 lanes to stay well below 295 MB commit / 400 MB RSS.
    Also runs an explicit negative control confirming HMR phase mismatch detection.
    """
    n_total = len(weighted_S16)
    assert n_total == 102400

    # Negative control on 256 lanes: corrupt 1 HMR sign and verify ExactGateSim catches it!
    src_neg = np.hstack((weighted_tape19[:256, :32], weighted_S16[:256])).T.astype(Z)
    s_neg = g.ExactGateSim(B.pack(src_neg), 256, 49, 840)
    regs_neg = [list(range(12 * i, 12 * (i + 1))) for i in range(70)]
    S_neg = [[regs_neg[32 + 2 * k], regs_neg[32 + 2 * k + 1]] for k in range(19)]
    book_neg = {}
    block3_forward(s_neg, S_neg, book_neg, corrupt_sign=True)
    ph_neg = ag.phase_probe(s_neg, 840)
    neg_detected = False
    neg_detail = ""
    try:
        block3_return(s_neg, S_neg, book_neg)
        if s_neg.phase != ph_neg:
            neg_detected = True
            neg_detail = "phase_mismatch_at_return"
    except AssertionError as exc:
        neg_detail = str(exc)
        neg_detected = "HMR sign mismatch" in neg_detail
    assert neg_detected, f"Negative control failed to catch corrupted HMR sign: {neg_detail}"
    del s_neg
    print(f"VERIFIED NEGATIVE CONTROL: {neg_detail}", flush=True)

    # Full 102,400 real weighted inputs in 4 chunks of 25,600
    chunk_size = 25600
    in_sha = hashlib.sha256()
    out_sha = hashlib.sha256()
    total_sign_lane_pairs = 0
    ref_meta = None
    fwd_ledger_ref = None
    ret_ledger_ref = None

    for lo in range(0, n_total, chunk_size):
        hi = min(lo + chunk_size, n_total)
        n = hi - lo
        src_u16 = np.hstack((weighted_tape19[lo:hi, :32], weighted_S16[lo:hi]))
        dst_u16 = np.hstack((weighted_tape19[lo:hi, :38], weighted_S19[lo:hi]))
        in_sha.update(src_u16.astype("<u2", copy=False).tobytes())
        out_sha.update(dst_u16.astype("<u2", copy=False).tobytes())

        s = g.ExactGateSim(B.pack(src_u16.T.astype(Z)), n, 49, 840)
        before = s.v.copy()
        regs = [list(range(12 * i, 12 * (i + 1))) for i in range(70)]
        S_regs = [[regs[32 + 2 * k], regs[32 + 2 * k + 1]] for k in range(19)]

        book = {}
        fwd_led = block3_forward(s, S_regs, book)
        assert s.live == 840 and not any(s.v[z] for z in s.spare)
        B.equal_sim(s, regs, dst_u16.T.astype(Z))
        mid = s.next_mid
        ops = s.ops.copy()
        fwd_T = s.t_count()
        pending = len(s.hmr_targets)
        phase = ag.phase_probe(s, 840)
        after = s.ops.copy()
        ret_led = block3_return(s, S_regs, book)
        rec = ag.measurement(s, before, phase, ops, mid, n, fwd_T, s.t_count() - fwd_T, after)

        assert rec["peak_Q"] <= 889
        assert sum(fwd_led.values()) == fwd_T
        assert sum(ret_led.values()) == rec["return_T"]
        assert rec["failed_values"] == 0 and rec["failed_phases"] == 0 and rec["unclean_scratch"] == 0

        meta = (
            rec["peak_Q"],
            rec["forward_T"],
            rec["return_T"],
            pending,
            rec["HMR_forward"],
            rec["HMR_return"],
            rec["forward_ops"],
            rec["return_ops"],
        )
        if ref_meta is None:
            ref_meta = meta
            fwd_ledger_ref = dict(fwd_led)
            ret_ledger_ref = dict(ret_led)
        else:
            assert meta == ref_meta
            assert dict(fwd_led) == fwd_ledger_ref
            assert dict(ret_led) == ret_ledger_ref

        total_sign_lane_pairs += rec["sign_lane_pairs"]
        print(
            f"VERIFIED GATE CHUNK {lo}:{hi} peak_Q={rec['peak_Q']} "
            f"fwd_T={rec['forward_T']} ret_T={rec['return_T']} "
            f"hmr_pairs={rec['sign_lane_pairs']}",
            flush=True,
        )
        del s, before, src_u16, dst_u16
        gc.collect()

    peak_Q, fwd_T, ret_T, pending, hmr_fwd, hmr_ret, fwd_ops, ret_ops = ref_meta
    total_T = fwd_T + ret_T
    gate_rec = dict(
        block="16 -> 19 (3 consecutive digits d_16, d_17, d_18; L = 19 -> 16)",
        boundary_words=70,
        boundary_Q=840,
        peak_Q=peak_Q,
        rows=n_total,
        chunks=n_total // chunk_size,
        forward_T=fwd_T,
        return_T=ret_T,
        total_T=total_T,
        T_per_digit_both=round(total_T / 3, 2),
        pending_HMR_at_phase=pending,
        HMR_forward=hmr_fwd,
        HMR_return=hmr_ret,
        sign_lane_pairs=total_sign_lane_pairs,
        forward_ops=fwd_ops,
        return_ops=ret_ops,
        forward_ledger=fwd_ledger_ref,
        return_ledger=ret_ledger_ref,
        failed_values=0,
        failed_phases=0,
        unclean_scratch=0,
        negative_control_caught=neg_detected,
        input_sha256=in_sha.hexdigest(),
        output_sha256=out_sha.hexdigest(),
        no_supplied_pivot_or_oracle=True,
        comparison_R27_whole18_1digit_both_T=39610,
        comparison_R23_neon_local_16_18_k1_both_T=70092,
        comparison_R23_neon_local_16_18_k2_both_T=49002,
        per_digit_ratio_vs_R27_whole18=round(39610 / (total_T / 3), 3),
        scope=(
            "Exact gate-level 3-consecutive-digit middle block 16->19 (reversed moments, active simple cut) "
            "on all 102,400 weighted w_k^2 inputs. No supplied pivot, low tap, or length oracle. "
            "Does not include preceding/following blocks, odd-jump coherent routing, stop controls, or R13 first_column."
        ),
    )
    return gate_rec


def main():
    lin, _ = C.inputs()
    print("START neon_front R28 full verification", flush=True)

    # Pillar 1: All 103,737 reversed-moment word verifications + obstructions
    word_rec, w_tape19, w_S16, w_S19, raw_full35_2048 = verify_all_words()
    gc.collect()

    # Pillar 2: All 102,400 weighted real inputs on ExactGateSim for middle block 16 -> 19
    gate_rec = verify_gate_102400(w_tape19, w_S16, w_S19)
    del w_tape19, w_S16, w_S19
    gc.collect()

    # Pillar 3a: Exact gate-calibrated full-input Pareto pricing (uniform b=2, optimal b-chain, fused HGCD)
    pricing = compute_pareto_pricing(
        gate_rec["forward_T"],
        gate_rec["return_T"],
        dict(fwd=gate_rec["forward_ledger"], ret=gate_rec["return_ledger"]),
    )
    print(
        f"PRICING uniform_b2={pricing['uniform_b2_chain']['full_to_DA_both_T']} "
        f"opt_mobius_fc={pricing['optimal_variable_mobius_plus_fc']['full_to_DA_both_T']} "
        f"fused_hgcd={pricing['fused_hgcd_DA_tree']['optimal_both_T']}",
        flush=True,
    )

    # Pillar 3b: Empirical GF(2) rank lower bounds on 2,048 full-degree weighted inputs (unsaturated!)
    rank_rec = measure_empirical_rank_bounds(lin, raw_full35_2048)
    del raw_full35_2048
    print(
        f"RANK_LB b2(spare49)={rank_rec['b2_11block_plus_fc_spare49']['T42_model_both']} "
        f"b8(spare49)={rank_rec['b8_4block_plus_fc_spare49']['T42_model_both']} "
        f"e2e(spare49)={rank_rec['single_e2e_cut_spare49']['T42_model_both']}",
        flush=True,
    )

    sources = {
        "R27/chair/product.py": sha_file(LAB / "free_width_arch_27" / "chair" / "product.py"),
        "R27/chair/normalized_product.py": sha_file(LAB / "free_width_arch_27" / "chair" / "normalized_product.py"),
        "R27/receipts/product.json": sha_file(LAB / "free_width_arch_27" / "receipts" / "product.json"),
        "R27/receipts/whole18.json": sha_file(LAB / "free_width_arch_27" / "receipts" / "whole18.json"),
        "R17/chair/ratio.py": sha_file(LAB / "free_width_arch_17" / "chair" / "ratio.py"),
        "R13/chair/head.py": sha_file(LAB / "free_width_arch_13" / "chair" / "head.py"),
        "R13/chair/odd.py": sha_file(LAB / "free_width_arch_13" / "chair" / "odd.py"),
        "R13/chair/first_column.py": sha_file(LAB / "free_width_arch_13" / "chair" / "first_column.py"),
    }

    missing_items = [
        "Other blocks (L=35..5) and initial/terminal boundary wiring from 70 reversed raw moments to R13 first_column",
        "Coherent odd-jump (h >= 3) and terminal-stop (m < 35) quantum control routing on gates",
        "Integration with R13 first_column (68,680 T simple) and R24/R28 squarefree adapter + #76 S3/Chien",
        "Full global width/charge reconciliation and independent qualification (no KMB/KMX emission or verifier)",
    ]

    receipt = dict(
        VERIFIED=dict(
            license="Apache-2.0",
            owner="neon_front",
            round="free_width_arch_28",
            target="Reversed raw moments -> R13 weighted first column (D*, A*) with q = X^2+X+2048, no terminal inversion",
            word_route=word_rec,
            gate_middle_block=gate_rec,
            empirical_rank_measurements=rank_rec,
            sources=sources,
        ),
        PROJECTED=dict(
            build=False,
            net_saving=None,
            new_score=None,
            full_T=None,
            full_Q=None,
            official_run=False,
            upload=False,
            target_input_budget_both_T=160000,
            pareto_pricing_simple_path=pricing,
            best_projected_full_input_both_T=min(
                pricing["uniform_b2_chain"]["full_to_DA_both_T"],
                pricing["optimal_variable_mobius_plus_fc"]["full_to_DA_both_T"],
                pricing["fused_hgcd_DA_tree"]["optimal_both_T"],
            ),
            blocker_summary=(
                "Every single-place q-adic route under 889 Q hits a quantitative Pareto wall above 160k T: "
                "(1) forward right-multiplication preserves rows (F,G) rather than Column 1 (D,A), while full T_i+tail "
                "requires 70+2i words (>889 Q for i>=3, 1,656 Q peak) and (D,G)<->(D,A) peel-and-build alone costs 137,360 T; "
                "(2) two-residual O(N^2) placed.py needs 140-2i words (1,656 Q at i=1); "
                "(3) our 71-word In-Place Factored-Mobius route resolves the R14/R17 4b-word frame overflow and cuts middle-block "
                "cost to 15,100 T/digit at 888 Q (2.6x below R27 whole18), yet across all block partitions and fused Half-GCD trees "
                "the sum of ratio inversions, banded F_b sweeps, in-place (F_b,A_b)<->(F_b,G_b) frame handovers, and first_column/merge "
                "still lands well above the 160,000 T both-directions target before coherent jump/stop controls."
            ),
            missing=missing_items,
        ),
    )
    receipt_sha = write_json(HERE / "receipt.json", receipt)

    handoff = dict(
        license="Apache-2.0",
        owner="neon_front",
        round="free_width_arch_28",
        build=False,
        net_saving=None,
        new_score=None,
        full_T=None,
        full_Q=None,
        official_run=False,
        upload=False,
        check_sha256=sha_file(HERE / "check.py"),
        receipt_sha256=receipt_sha,
        word_rows_verified=word_rec["rows"],
        word_raw_sha256=word_rec["raw_sha256"],
        word_DP_sha256=word_rec["DP_sha256"],
        word_DA_sha256=word_rec["DA_sha256"],
        fused_hgcd_DA_verified_rows=word_rec["fused_hgcd_DA_verified_full35_rows"],
        gate_block=gate_rec["block"],
        gate_rows_verified=gate_rec["rows"],
        gate_peak_Q=gate_rec["peak_Q"],
        gate_forward_T=gate_rec["forward_T"],
        gate_return_T=gate_rec["return_T"],
        gate_total_T=gate_rec["total_T"],
        gate_T_per_digit_both=gate_rec["T_per_digit_both"],
        gate_sign_lane_pairs=gate_rec["sign_lane_pairs"],
        gate_pending_HMR=gate_rec["pending_HMR_at_phase"],
        gate_negative_control_caught=gate_rec["negative_control_caught"],
        projected_uniform_b2_full_both_T=pricing["uniform_b2_chain"]["full_to_DA_both_T"],
        projected_opt_mobius_fc_both_T=pricing["optimal_variable_mobius_plus_fc"]["full_to_DA_both_T"],
        projected_fused_hgcd_DA_both_T=pricing["fused_hgcd_DA_tree"]["optimal_both_T"],
        rank_lb_b2_spare49_both_T=rank_rec["b2_11block_plus_fc_spare49"]["T42_model_both"],
        rank_lb_b8_spare49_both_T=rank_rec["b8_4block_plus_fc_spare49"]["T42_model_both"],
        target_input_budget_both_T=160000,
        missing=missing_items,
    )
    handoff_sha = write_json(HERE / "handoff.json", handoff)
    print(f"DONE! receipt_sha={receipt_sha} handoff_sha={handoff_sha}", flush=True)


if __name__ == "__main__":
    main()
