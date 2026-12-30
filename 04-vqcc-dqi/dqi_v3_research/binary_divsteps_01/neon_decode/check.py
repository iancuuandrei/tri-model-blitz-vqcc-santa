# SPDX-License-Identifier: Apache-2.0
"""neon_decode: Clean-room Reed-Solomon Berlekamp-Massey reverse branch-recovery
study at exactly 70 moments over GF(4096) [poly 0x1053].

Deliverables verified deterministically in one script:
1. Constructive proof & word-level verification of:
   - Theorem 1: Universal pure-state Reverse BM (Normalized & Normalized-Auxiliary)
     on all 103,078 original shots (102,400 weighted + 14 historical + 664 directed)
     plus adversarial degree-drop, tie, zero-weight, and collision cases.
   - Theorem 2: Exact 35-way full-weight (w=35) RS collision without shift tag
     => sharp 6-bit information-theoretic lower bound, plus minimal N=5 collision
     without L (exhaustive GF(2) check for N=1..5) and N=70 RS(w=2) vs L=3
     degree-drop collision without L.
   - Theorem 3: Freeze-at-35 Shifted-T BM (zero barrel-shifting, zero dropped
     coefficients on all w<=35, 6-bit freeze tag f matching the lower bound at k=70).
   - Conventional BM comparisons verified word-level: Inversionless BM (iBM-1, iBM-2),
     Reformulated BM / Polynomial Divsteps (RiBM), and #76 replay via
     ../../free_width_arch_30/neon_bridge/check.py (ORIGINAL orientation, pinned SHA256).
2. Physical bit-plane gate-level prototype (Sim) with ALL bits, ALL HMR coefficients,
   exact scratch, exact measured peak width Q, exact Toffoli counts, external phase
   probes, independent reverse circuit brbm_step_reverse, and negative HMR controls:
   - Exhaustive core primitives (narrow19, phase_inverse_six, inv12_lift63,
     uncompute_inv12_68 [68 T, 4096/4096], zero_test_12, cmp_le_const6,
     sub_from_const6_ctrl, inc6_ctrl/dec6_ctrl).
   - Full Freeze-at-35 BR-BM unitary step (forward + phase probe + reverse) verified
     on ALL 102,400 weighted shots + 14 historical + eligible directed at k=13, 68, 69
     (M_cap=2, G_cap=4), plus universal step verification on all 664 directed shots
     (jumps up to Delta=35), plus 0-diff analytical T/Q calibration across k=0..69.
3. Complete width/T lifecycle comparison vs conventional reversible BM sequences
   (history-tape, Bennett pebbling, iBM, RiBM, sliding-window in-place) and
   certified #76 (306.2317 B at Q=889).

Run ONLY from neon_decode via: python -I -B ..\\guard.py check.py [--quick]
"""
from __future__ import annotations

from collections import Counter
from functools import cache, reduce
import gc
import hashlib
import importlib.util
from itertools import combinations
import json
from operator import xor
import os
from pathlib import Path
import sys
import numpy as np

assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""

HERE = Path(__file__).resolve().parent
ROUND = HERE.parent
LAB = ROUND.parent

TAPE_PATH = LAB / "free_width_arch_06" / "tmp" / "tape.npy"
BRIDGE_PATH = LAB / "free_width_arch_30" / "neon_bridge" / "check.py"
BRIDGE_SHA256 = "1da17fea3f883c931b350dc7baa51e824d7962c390c0bcd677d5c1576d23f05d"
INTAKE_PATH = LAB / "audit" / "intake.json"

MOD, DELTA = 0x1053, 2048
I32 = np.int32
U16 = np.uint16


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_u16(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype="<u2").tobytes()).hexdigest()


def red(seq):
    return reduce(xor, seq, 0)


@cache
def bits(x: int) -> tuple[int, ...]:
    return tuple(i for i in range(int(x).bit_length()) if (x >> i) & 1)


# =============================================================================
# 1. Clean-room Finite Fields: GF(8) [0xB], GF(64) [0x43], GF(4096) [0x1053]
# =============================================================================
def pm(a: int, b: int, p: int = MOD) -> int:
    x = 0
    hi = 1 << (p.bit_length() - 1)
    while b:
        if b & 1:
            x ^= a
        a <<= 1
        if a >= hi:
            a ^= p
        b >>= 1
    return x


def fm3(a: int, b: int) -> int:
    return pm(a, b, 11)


def fm6(a: int, b: int) -> int:
    return pm(a, b, 67)


def power(x: int, n: int, f=pm) -> int:
    v = 1
    while n:
        if n & 1:
            v = f(v, x)
        x = f(x, x)
        n >>= 1
    return v


def _build_gf4096():
    exp = [0] * 16384
    log = [8191] * 4096
    x = 1
    for i in range(4095):
        exp[i] = x
        log[x] = i
        x <<= 1
        if x & 4096:
            x ^= MOD
    assert x == 1
    for i in range(4095):
        exp[4095 + i] = exp[i]
    inv = [0] * 4096
    for x in range(1, 4096):
        inv[x] = exp[4095 - log[x]]
    return (
        log,
        exp,
        inv,
        np.array(log, dtype=I32),
        np.array(exp, dtype=I32),
        np.array(inv, dtype=I32),
    )


LOG_L, EXP_L, INV_L, LOG, EXP, INV = _build_gf4096()


def smul(a: int, b: int) -> int:
    return EXP_L[LOG_L[a] + LOG_L[b]] if (a and b) else 0


def sinv(a: int) -> int:
    return INV_L[a]


def sdiv(a: int, b: int) -> int:
    return EXP_L[LOG_L[a] + 4095 - LOG_L[b]] if (a and b) else 0


def vmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return EXP[LOG[a] + LOG[b]]


def gf_trace6(a: int) -> int:
    v = 0
    x = a
    for _ in range(6):
        v ^= x
        x = fm6(x, x)
    assert v in (0, 1)
    return v


def binary_basis(columns):
    piv = {}
    for i, c in enumerate(columns):
        v = 1 << i
        while c:
            p = c.bit_length() - 1
            if p not in piv:
                piv[p] = (c, v)
                break
            w, r = piv[p]
            c ^= w
            v ^= r
        assert c

    def solve(x: int) -> int:
        a = 0
        while x:
            u, r = piv[x.bit_length() - 1]
            x ^= u
            a ^= r
        return a

    return solve


def apply_cols(cols, x: int) -> int:
    return red(cols[k] for k in bits(x))


def embedding(n: int, mul0, poly: int) -> list[int]:
    r = next(x for x in range(2, 1 << n) if red(power(x, i, mul0) for i in bits(poly)) == 0)
    return [power(r, i, mul0) for i in range(poly.bit_length() - 1)]


@cache
def base_forms(n: int) -> list[int]:
    if n == 3:
        return [1, 2, 4, 3, 5, 6]
    mul0 = fm6 if n == 6 else pm
    o = embedding(n, mul0, 7)
    d = n // 2
    cv = binary_basis([mul0(power(2, i, mul0), v) for i in range(d) for v in o])

    def ev(k: int, degree: int, x):
        if x is None:
            return k >> ((d - 1) * 2)
        v = 0
        for i in reversed(range(d)):
            a = (k >> (2 * i)) & 3
            if degree == 4:
                a = (a & 1) ^ (6 if a & 2 else 0)
            v = pm(v, x, 7 if degree == 2 else 19) ^ a
        return v

    places = [(2, x) for x in (0, 1, 2, 3, None)]
    if n == 12:
        places.extend((4, x) for x in (2, 4, 8))
    forms = []
    for degree, x in places:
        cols = [ev(cv(1 << j), degree, x) for j in range(n)]
        if degree == 4:
            b = binary_basis([1, 6, 2, pm(2, 6, 19)])
            cols = [b(c) for c in cols]
        masks = (
            [1, 2, 3]
            if degree == 2
            else [i ^ (i << 2 if j & 2 else 0) if j & 1 else i << 2 for i in (1, 2, 3) for j in (1, 2, 3)]
        )
        for m in masks:
            forms.append(sum((((c & m).bit_count() & 1) << j) for j, c in enumerate(cols)))
    return forms


@cache
def tensor(n: int):
    f = base_forms(n)
    op = {3: fm3, 6: fm6, 12: pm}[n]
    assert len(f) == {3: 6, 6: 15, 12: 42}[n]
    cols = [sum((((a >> i) & 1) << k) for k, a in enumerate(f)) for i in range(n)]
    piv = {}
    for i in range(n):
        for j in range(n):
            x = cols[i] & cols[j]
            v = op(1 << i, 1 << j)
            while x:
                k = x.bit_length() - 1
                if k not in piv:
                    piv[k] = (x, v)
                    break
                u, w = piv[k]
                x ^= u
                v ^= w
            assert x or not v
    out = []
    for k in range(len(f)):
        x, v = piv.get(k, (1 << k, 0))
        out.append(v ^ apply_cols(out, x ^ (1 << k)))
    assert all(out)
    for i in range(n):
        for j in range(n):
            assert apply_cols(out, cols[i] & cols[j]) == op(1 << i, 1 << j)
    return tuple((bits(a), bits(b)) for a, b in zip(f, out))


@cache
def tensor_masks(n: int):
    return tuple((sum(1 << i for i in a), sum(1 << j for j in b)) for a, b in tensor(n))


@cache
def tower(n: int):
    op, poly = (pm, 67) if n == 12 else (fm6, 11)
    k = n // 2
    E = embedding(n, op, poly)
    if n == 6:
        target = apply_cols(E, 5)
        b = next(x for x in range(2, 64) if (op(x, x) ^ x) == target)
        assert (power(b, 8, op) ^ b) == 1
        delta = 5
    else:
        b = next(x for x in range(2, 1 << n) if (power(x, 1 << k, op) ^ x) == 1)
        delta = next(d for d in range(1 << k) if apply_cols(E, d) == (op(b, b) ^ b))
    base = E + [op(e, b) for e in E]
    back = binary_basis(base)
    to_cols = tuple(back(1 << j) for j in range(n))
    from_cols = tuple(base)
    for x in range(1 << n):
        assert apply_cols(from_cols, apply_cols(to_cols, x)) == x
    return to_cols, from_cols, delta


@cache
def sqcols(k: int, delta: int):
    f = {3: fm3, 6: fm6, 12: pm}[k]
    return tuple(f(delta, f(1 << i, 1 << i)) for i in range(k))


@cache
def inv3_anf():
    a = [power(i, 6, fm3) for i in range(8)]
    for b in (1, 2, 4):
        for i in range(8):
            if i & b:
                a[i] ^= a[i ^ b]
    assert a[0] == a[7] == 0
    return [(bits(i), bits(v)) for i, v in enumerate(a) if v]


def moments_vec(roots: list[int], amps: list[int]) -> list[int]:
    w = [smul(x, e) for x, e in zip(roots, amps)]
    out = [0] * 70
    for j in range(70):
        acc = 0
        for v in w:
            acc ^= v
        out[j] = acc
        w = [smul(v, x) for v, x in zip(w, roots)]
    return out


# =============================================================================
# 2. Exact Scalar BM Family (Normalized BM, Freeze-at-35 Shifted-T BM,
#    Inversionless iBM-1 & iBM-2, Reformulated Divsteps RiBM)
# =============================================================================
def bm_forward_scalar(S: list[int]):
    """Standard Normalized BM (Theorem 1): state (C, B, b, L, m)."""
    N = len(S)
    C = [0] * (N + 1)
    C[0] = 1
    B = [0] * (N + 1)
    b = 1
    L = 0
    m = 0
    for k in range(N):
        d = 0
        lim = k if k < L else L
        for i in range(lim + 1):
            ci = C[i]
            if ci:
                d ^= smul(ci, S[k - i])
        sw = (d != 0) and (2 * L <= k)
        if d == 0:
            if L > 0:
                m += 1
        else:
            alp = sdiv(d, b)
            C_old = C[:] if sw else None
            if L > 0:
                for i in range(N + 1 - m):
                    bi = B[i]
                    if bi:
                        C[i + m] ^= smul(alp, bi)
            if sw:
                B = C_old
                b = d
                L = k + 1 - L
                m = 1
            else:
                m += 1
    return C, B, b, L, m


def bm_reverse_all_scalar(C: list[int], B: list[int], b: int, L: int, m: int):
    """Pure live-state reverse BM (Theorem 1) without reading S."""
    N = len(C) - 1
    rC, rB, rb, rL, rm = C[:], B[:], b, L, m
    rec = [None] * N
    for k in range(N - 1, -1, -1):
        if rL == 0:
            assert rm == 0 and rB[0] == 0
            rec[k] = (rC[:], 0, 0, False)
            continue
        if rm == 1:
            d_k = rb
            C_p = rB[:]
            L_p = k + 1 - rL
            R = [rC[i] ^ C_p[i] for i in range(N + 1)]
            if L_p == 0:
                assert not any(R)
                B_p = [0] * (N + 1)
                b_p = 1
                m_p = 0
            else:
                m_p = next(i for i in range(1, N + 1) if R[i])
                alp = R[m_p]
                b_p = sdiv(d_k, alp)
                ia = sinv(alp)
                B_p = [0] * (N + 1)
                for i in range(N + 1 - m_p):
                    if R[i + m_p]:
                        B_p[i] = smul(R[i + m_p], ia)
                assert B_p[0] == 1
            rC, rB, rb, rL, rm = C_p, B_p, b_p, L_p, m_p
            rec[k] = (rC[:], rL, d_k, True)
        else:
            m_p = rm - 1
            rm = m_p
            if 2 * rL <= k:
                rec[k] = (rC[:], rL, 0, False)
            else:
                q = [0] * (m_p + 1)
                q[0] = 1
                for u in range(1, m_p + 1):
                    acc = rC[u]
                    for i in range(1, u + 1):
                        if rB[i] and q[u - i]:
                            acc ^= smul(q[u - i], rB[i])
                    q[u] = acc
                alp = q[m_p]
                d_k = smul(rb, alp)
                if alp:
                    for i in range(N + 1 - m_p):
                        if rB[i]:
                            rC[i + m_p] ^= smul(alp, rB[i])
                rec[k] = (rC[:], rL, d_k, False)
    assert rL == 0 and rm == 0 and rb == 1 and rC[0] == 1 and not any(rC[1:]) and not any(rB)
    S_rec = [0] * N
    for k in range(N):
        Ck, Lk, dk, _ = rec[k]
        acc = dk
        lim = k if k < Lk else Lk
        for i in range(1, lim + 1):
            if Ck[i]:
                acc ^= smul(Ck[i], S_rec[k - i])
        S_rec[k] = acc
    return S_rec


def ibm_forward_reverse_scalar(S: list[int], branchless: bool = False):
    """Inversionless BM (iBM-1 if not branchless, iBM-2 if branchless)
    plus exact reverse recovery proving Theorem 1 extends to iBM.
    """
    N = len(S)
    C = [0] * (N + 1)
    C[0] = 1
    B = [0] * (N + 1)
    b = 1
    L = 0
    m = 0
    fwd_d = []
    fwd_sw = []
    for k in range(N):
        d = 0
        lim = k if k < L else L
        for i in range(lim + 1):
            if C[i]:
                d ^= smul(C[i], S[k - i])
        sw = (d != 0) and (2 * L <= k)
        fwd_d.append(d)
        fwd_sw.append(sw)
        if d == 0:
            if branchless:
                C = [smul(b, x) for x in C]
            if L > 0:
                m += 1
        else:
            C_old = C[:] if sw else None
            C_new = [smul(b, x) for x in C]
            if L > 0:
                for i in range(N + 1 - m):
                    if B[i]:
                        C_new[i + m] ^= smul(d, B[i])
            C = C_new
            if sw:
                B = C_old
                b = d
                L = k + 1 - L
                m = 1
            else:
                m += 1
    # Reverse iBM purely from (C, B, b, L, m)
    rC, rB, rb, rL, rm = C[:], B[:], b, L, m
    for k in range(N - 1, -1, -1):
        if rL == 0:
            if branchless:
                ib = sinv(rb)
                rC = [smul(ib, x) for x in rC]
            assert fwd_d[k] == 0 and not fwd_sw[k]
            continue
        if rm == 1:
            assert fwd_sw[k]
            d_k = rb
            assert d_k == fwd_d[k]
            C_p = rB[:]
            L_p = k + 1 - rL
            b_p = sdiv(rC[0], C_p[0])
            R = [rC[i] ^ smul(b_p, C_p[i]) for i in range(N + 1)]
            if L_p == 0:
                assert not any(R)
                B_p = [0] * (N + 1)
                m_p = 0
            else:
                m_p = next(i for i in range(1, N + 1) if R[i])
                id_k = sinv(d_k)
                B_p = [0] * (N + 1)
                for i in range(N + 1 - m_p):
                    if R[i + m_p]:
                        B_p[i] = smul(R[i + m_p], id_k)
            rC, rB, rb, rL, rm = C_p, B_p, b_p, L_p, m_p
        else:
            assert not fwd_sw[k]
            m_p = rm - 1
            rm = m_p
            if 2 * rL <= k:
                assert fwd_d[k] == 0
                if branchless:
                    ib = sinv(rb)
                    rC = [smul(ib, x) for x in rC]
            else:
                # Compute [z^{m_p}](rC / rB) == d_k (note rB[0] != 0!)
                inv_b0 = sinv(rB[0])
                q = [0] * (m_p + 1)
                for u in range(m_p + 1):
                    acc = rC[u]
                    for i in range(1, u + 1):
                        if rB[i] and q[u - i]:
                            acc ^= smul(q[u - i], rB[i])
                    q[u] = smul(acc, inv_b0)
                d_k = q[m_p]
                assert d_k == fwd_d[k]
                if d_k or branchless:
                    ib = sinv(rb)
                    if d_k:
                        for i in range(N + 1 - m_p):
                            if rB[i]:
                                rC[i + m_p] ^= smul(d_k, rB[i])
                    rC = [smul(ib, x) for x in rC]
    assert rL == 0 and rm == 0 and rb == 1 and rC[0] == 1 and not any(rC[1:]) and not any(rB)
    return C, L


def ribm_divsteps_scalar(S: list[int]):
    """Reformulated BM / Bernstein-Yang Polynomial Divsteps (normalized).
    Verifies exact step-by-step equivalence: delta == k + 1 - 2*L, g[0] == d_k,
    and tracks exact dropped top words f[69-k] on non-swap steps.
    """
    N = len(S)
    delta = 1
    f = [0] * N
    f[0] = 1
    g = S[:]
    C = [0] * (N + 1)
    C[0] = 1
    T = [0] * (N + 1)
    b = 1
    dropped_f_words = 0
    ds_trace = []
    for k in range(N):
        dk = g[0]
        sw = (delta > 0) and (dk != 0)
        ds_trace.append((delta, dk, sw))
        rem = N - k
        if sw:
            # g' = (g + dk * f) / z, f' = dk^-1 * g (truncated to rem-1)
            g_new = [0] * (rem - 1)
            f_new = [0] * (rem - 1)
            idk = sinv(dk)
            for i in range(rem - 1):
                g_new[i] = g[i + 1] ^ smul(dk, f[i + 1])
                f_new[i] = smul(idk, g[i])
            if dk and g[rem - 1] != 0:
                dropped_f_words += 1
            C_old = C[:]
            for i in range(1, N + 1):
                if T[i]:
                    C[i] ^= smul(dk, T[i])
            T = [0] + [smul(idk, x) for x in C_old[:-1]]
            g, f = g_new, f_new
            delta = 1 - delta
            b = dk
        else:
            if rem > 1 and f[rem - 1] != 0:
                dropped_f_words += 1
            g_new = [g[i + 1] ^ smul(dk, f[i + 1]) for i in range(rem - 1)]
            f_new = f[:rem - 1]
            if dk:
                for i in range(1, N + 1):
                    if T[i]:
                        C[i] ^= smul(dk, T[i])
            T = [0] + T[:-1]
            g, f = g_new, f_new
            delta = 1 + delta
    return C, delta, dropped_f_words, ds_trace


# =============================================================================
# 3. Vectorized Freeze-at-35 Shifted-T BM (Theorem 3) — Forward & Reverse
#    Also collects exact statistics incl. trivial vs non-trivial degree drops,
#    ties, jumps, m_prev in Subcase 2b, g_1 in swaps, and snapshots at k=13,68,69.
# =============================================================================
def freeze35_batch_verify(S_blk: np.ndarray, snap_steps: tuple[int, ...] = ()):
    """Run vectorized Freeze-at-35 Shifted-T BM forward AND exact reverse on
    S_blk (70, B). Verifies 0 errors in LFSR congruence, 0 errors in reverse
    recovery of (d_k, sw_k, L_k, f_k) and exact return to (1, 0, 1, 0, 0).
    Returns (C, T, b, L, f, stats, snaps).
    """
    N, Bsz = S_blk.shape
    assert N == 70
    C = np.zeros((36, Bsz), dtype=I32)
    C[0] = 1
    T = np.zeros((36, Bsz), dtype=I32)  # T[1..35] active, T[0]=0 always
    b = np.ones(Bsz, dtype=I32)
    L = np.zeros(Bsz, dtype=I32)
    f = np.zeros(Bsz, dtype=I32)

    hist_d = np.zeros((N, Bsz), dtype=I32)
    hist_sw = np.zeros((N, Bsz), dtype=bool)
    hist_L = np.zeros((N, Bsz), dtype=I32)
    hist_f = np.zeros((N, Bsz), dtype=I32)

    branch_counts = Counter()
    jump_hist = Counter()
    swap_g1_hist = Counter()
    sub2b_m_hist = Counter()
    branch1_m_hist = Counter()
    max_m_sub2b_per_shot = np.zeros(Bsz, dtype=I32)
    max_jump_per_shot = np.zeros(Bsz, dtype=I32)
    swaps_per_shot = np.zeros(Bsz, dtype=I32)

    deg_drops_all = 0
    deg_drops_nontrivial = 0
    deg_drops_at_tie = 0
    deg_drops_before_swap = 0
    deg_drops_on_noswap_window = 0  # critical for sliding-window S erasure!
    deg_drops_nontrivial_shots = np.zeros(Bsz, dtype=bool)
    deg_drops_window_shots = np.zeros(Bsz, dtype=bool)

    ties_total = ties_nz = ties_z = 0
    ties_shots = np.zeros(Bsz, dtype=bool)
    first_freeze_with_nz = 0
    first_freeze_k_hist = Counter()
    had_swap = np.zeros(Bsz, dtype=bool)
    first_swap_end = np.full(Bsz, -1, dtype=I32)

    snaps = {}

    for k in range(N):
        if k in snap_steps:
            snaps[k] = dict(
                in_C=C[1:36].copy(),
                in_T=T[1:36].copy(),
                in_b=b.copy(),
                in_L=L.copy(),
                in_f=f.copy(),
            )

        lim = min(k, 35)
        d = S_blk[k].copy()
        for i in range(1, lim + 1):
            d ^= vmul(C[i], S_blk[k - i])

        nz = d != 0
        # Theorem 3 assertion: if f > 0 before step k, d MUST be 0 on w<=35!
        assert not ((f > 0) & nz).any(), f"f>0 with d!=0 at k={k}"

        le = (2 * L) <= k
        tie = (2 * L) == k
        sw = nz & le
        br1 = nz & (~le)
        br0_le = (~nz) & le
        br0_gt = (~nz) & (~le)

        hist_d[k] = d
        hist_sw[k] = sw
        hist_L[k] = L
        hist_f[k] = f

        branch_counts["br0_2L_le_k"] += int(br0_le.sum())
        branch_counts["br0_2L_gt_k"] += int(br0_gt.sum())
        branch_counts["br1_noswap_nz"] += int(br1.sum())
        branch_counts["br2_swap"] += int(sw.sum())
        ties_total += int(tie.sum())
        ties_nz += int((tie & nz).sum())
        ties_z += int((tie & (~nz)).sum())
        ties_shots |= tie
        swaps_per_shot += sw.astype(I32)

        # Degree drops before step k: L > 0 and C[L] == 0
        pos_L = L > 0
        if pos_L.any():
            idx_pos = np.flatnonzero(pos_L)
            dd_mask = C[L[idx_pos], idx_pos] == 0
            if dd_mask.any():
                dd_lanes = idx_pos[dd_mask]
                deg_drops_all += len(dd_lanes)
                # Non-trivial: past the first swap's mandatory non-swap window (k >= first_swap_end)
                nt = k >= first_swap_end[dd_lanes]
                if nt.any():
                    deg_drops_nontrivial += int(nt.sum())
                    deg_drops_nontrivial_shots[dd_lanes[nt]] = True
                deg_drops_at_tie += int(tie[dd_lanes].sum())
                deg_drops_before_swap += int(sw[dd_lanes].sum())

        # Compute m_prev = val_z(T) on active lanes where f == 0 and L > 0
        if sw.any():
            jumps = (k + 1) - 2 * L[sw]
            vals, cnts = np.unique(jumps, return_counts=True)
            for v, c in zip(vals, cnts):
                jump_hist[int(v)] += int(c)
            max_jump_per_shot[sw] = np.maximum(max_jump_per_shot[sw], jumps)
            # Record g1 = val_z(T) on non-first swaps
            nf_sw = sw & (L > 0)
            if nf_sw.any():
                nf_idx = np.flatnonzero(nf_sw)
                nz_T = T[1:36, nf_idx] != 0
                g1_vals = np.argmax(nz_T, axis=0) + 1
                assert nz_T[g1_vals - 1, np.arange(len(nf_idx))].all()
                vals, cnts = np.unique(g1_vals, return_counts=True)
                for v, c in zip(vals, cnts):
                    swap_g1_hist[int(v)] += int(c)
            # Record first_swap_end for newly active lanes
            first_sw_now = sw & (~had_swap)
            if first_sw_now.any():
                had_swap[first_sw_now] = True
                first_swap_end[first_sw_now] = 2 * (k + 1)

        sub2b = ~le
        if sub2b.any():
            s_idx = np.flatnonzero(sub2b)
            nz_T = T[1:36, s_idx] != 0
            mv = np.argmax(nz_T, axis=0) + 1
            assert nz_T[mv - 1, np.arange(len(s_idx))].all()
            vals, cnts = np.unique(mv, return_counts=True)
            for v, c in zip(vals, cnts):
                sub2b_m_hist[int(v)] += int(c)
            max_m_sub2b_per_shot[s_idx] = np.maximum(max_m_sub2b_per_shot[s_idx], mv)
            b1_mask = nz[s_idx]
            if b1_mask.any():
                vals, cnts = np.unique(mv[b1_mask], return_counts=True)
                for v, c in zip(vals, cnts):
                    branch1_m_hist[int(v)] += int(c)

        # Forward Freeze-at-35 update!
        alp = vmul(d, INV[b])
        C_old = C.copy()
        if nz.any():
            C[1:36, nz] ^= vmul(alp[nz][None, :], T[1:36, nz])

        # Sliding-window erasure check: after a non-swap step with L > 0 and k >= L,
        # erasing S[k-L] from C_new needs C_new[L] != 0!
        win_chk = (~sw) & (L > 0) & (k >= L)
        if win_chk.any():
            w_idx = np.flatnonzero(win_chk)
            w_dd = C[L[w_idx], w_idx] == 0
            if w_dd.any():
                deg_drops_on_noswap_window += int(w_dd.sum())
                deg_drops_window_shots[w_idx[w_dd]] = True

        # Update T, b, L, f
        if sw.any():
            assert not (C_old[35, sw] != 0).any()
            T[1:36, sw] = C_old[1:36, sw]  # temporary unshifted (matches Substep 5.1)
            b[sw] = d[sw]
            L[sw] = (k + 1) - L[sw]

        do_shift = (f == 0) & (T[35] == 0)
        assert do_shift[sw].all()  # Theorem 3: sw => f==0 and C_old[35]==0
        # Track first freeze event (f: 0 -> 1)
        ff_now = (f == 0) & (~do_shift)
        if ff_now.any():
            first_freeze_k_hist[k] += int(ff_now.sum())
            first_freeze_with_nz += int((ff_now & nz).sum())

        if do_shift.any():
            T[2:36, do_shift] = T[1:35, do_shift]
            T[1, do_shift] = 0
        if sw.any():
            T[1, sw] = 1
        f = np.where(do_shift, f, f + 1)

        if k in snap_steps:
            snaps[k].update(
                out_C=C[1:36].copy(),
                out_T=T[1:36].copy(),
                out_b=b.copy(),
                out_L=L.copy(),
                out_f=f.copy(),
                d=d.copy(),
                sw=sw.copy(),
            )

    # Check exact LFSR congruence [z^k](C*S) == 0 for k >= L
    for k in range(N):
        lim = min(k, 35)
        acc = S_blk[k].copy()
        for i in range(1, lim + 1):
            acc ^= vmul(C[i], S_blk[k - i])
        assert not ((k >= L) & (acc != 0)).any()

    # Check RS-promise deg(C) == L at k = 70
    deg_C_final = np.zeros(Bsz, dtype=I32)
    for i in range(1, 36):
        deg_C_final = np.where(C[i] != 0, i, deg_C_final)
    final_deg_eq_L = int((deg_C_final == L).sum())
    max_f_final = int(f.max()) if Bsz else 0
    assert max_f_final <= 35

    # Exact Reverse Freeze-at-35 Shifted-T BM purely from (C, T, b, L, f)!
    rC, rT, rb, rL, rf = C.copy(), T.copy(), b.copy(), L.copy(), f.copy()
    for k in range(N - 1, -1, -1):
        do_shift_r = (rf == 0)
        sw_r = do_shift_r & (rT[1] != 0)
        d_k = np.zeros(Bsz, dtype=I32)

        # Case 1: SWAP (rf == 0 and rT[1] != 0)
        if sw_r.any():
            sw_idx = np.flatnonzero(sw_r)
            assert (rT[1, sw_idx] == 1).all()
            d_k[sw_idx] = rb[sw_idx]
            C_prev_sw = np.zeros((36, len(sw_idx)), dtype=I32)
            C_prev_sw[0] = 1
            C_prev_sw[1:35] = rT[2:36, sw_idx]
            L_prev_sw = (k + 1) - rL[sw_idx]
            R = rC[:, sw_idx] ^ C_prev_sw
            first_sw = (L_prev_sw == 0)
            if first_sw.any():
                fl = sw_idx[first_sw]
                assert not R[:, first_sw].any()
                rC[:, fl] = C_prev_sw[:, first_sw]
                rT[:, fl] = 0
                rb[fl] = 1
                rL[fl] = 0
                rf[fl] = 0
            nf = ~first_sw
            if nf.any():
                nf_pos = np.flatnonzero(nf)
                nf_lanes = sw_idx[nf]
                R_nf = R[:, nf_pos]
                nz_mask = R_nf[1:36] != 0
                m_prev_nf = np.argmax(nz_mask, axis=0) + 1
                assert nz_mask[m_prev_nf - 1, np.arange(len(nf_lanes))].all()
                alp_nf = R_nf[m_prev_nf, np.arange(len(nf_lanes))]
                inv_alp_nf = INV[alp_nf]
                rb[nf_lanes] = vmul(d_k[nf_lanes], inv_alp_nf)
                rC[:, nf_lanes] = C_prev_sw[:, nf_pos]
                rT[1:36, nf_lanes] = vmul(R_nf[1:36], inv_alp_nf[None, :])
                rL[nf_lanes] = L_prev_sw[nf_pos]
                rf[nf_lanes] = 0

        # Case 2: NO SWAP (~sw_r)
        ns = ~sw_r
        if ns.any():
            # Un-shift T when rf == 0; keep T unshifted and decrement rf when rf >= 1
            sh_ns = ns & do_shift_r
            fr_ns = ns & (~do_shift_r)
            if sh_ns.any():
                rT[1:35, sh_ns] = rT[2:36, sh_ns]
                rT[35, sh_ns] = 0
            if fr_ns.any():
                rf[fr_ns] -= 1
            # Now rf holds f_prev and rT holds T_prev!
            # Only rf == 0 AND 2*rL > k can have nonzero d_k!
            sub2b_r = ns & (rf == 0) & ((2 * rL) > k)
            if sub2b_r.any():
                s_idx = np.flatnonzero(sub2b_r)
                nz_T = rT[1:36, s_idx] != 0
                m_prev_s = np.argmax(nz_T, axis=0) + 1
                assert nz_T[m_prev_s - 1, np.arange(len(s_idx))].all()
                for mv in np.unique(m_prev_s):
                    mv_int = int(mv)
                    lanes = s_idx[m_prev_s == mv_int]
                    # B[j] = rT[j + mv_int] for j=0..35-mv_int, B[0] == 1
                    assert (rT[mv_int, lanes] == 1).all()
                    q = np.zeros((mv_int + 1, len(lanes)), dtype=I32)
                    q[0] = 1
                    for u in range(1, mv_int + 1):
                        acc = rC[u, lanes].copy()
                        for i in range(1, u + 1):
                            if mv_int + i <= 35:
                                acc ^= vmul(q[u - i], rT[mv_int + i, lanes])
                        q[u] = acc
                    alp_s = q[mv_int]
                    d_k[lanes] = vmul(rb[lanes], alp_s)
                    rC[1:36, lanes] ^= vmul(alp_s[None, :], rT[1:36, lanes])

        assert np.array_equal(d_k, hist_d[k]), f"freeze35 d mismatch k={k}"
        assert np.array_equal(sw_r, hist_sw[k]), f"freeze35 sw mismatch k={k}"
        assert np.array_equal(rL, hist_L[k]), f"freeze35 L mismatch k={k}"
        assert np.array_equal(rf, hist_f[k]), f"freeze35 f mismatch k={k}"

    assert (rL == 0).all() and (rf == 0).all() and (rb == 1).all()
    assert (rC[0] == 1).all() and (not rC[1:].any()) and (not rT.any())

    stats = dict(
        rows=Bsz,
        final_deg_eq_L=final_deg_eq_L,
        max_f_final=max_f_final,
        L_hist=dict(Counter(int(x) for x in L)),
        swaps_hist=dict(Counter(int(x) for x in swaps_per_shot)),
        max_jump_per_shot=dict(Counter(int(x) for x in max_jump_per_shot)),
        max_m_sub2b_per_shot=dict(Counter(int(x) for x in max_m_sub2b_per_shot)),
        branch_counts=dict(branch_counts),
        jump_hist=dict(jump_hist),
        swap_g1_hist=dict(swap_g1_hist),
        sub2b_m_hist=dict(sub2b_m_hist),
        branch1_m_hist=dict(branch1_m_hist),
        deg_drops_all=deg_drops_all,
        deg_drops_nontrivial=deg_drops_nontrivial,
        deg_drops_nontrivial_shots=int(deg_drops_nontrivial_shots.sum()),
        deg_drops_at_tie=deg_drops_at_tie,
        deg_drops_before_swap=deg_drops_before_swap,
        deg_drops_on_noswap_window=deg_drops_on_noswap_window,
        deg_drops_window_shots=int(deg_drops_window_shots.sum()),
        ties_total=ties_total,
        ties_nz=ties_nz,
        ties_z=ties_z,
        ties_shots=int(ties_shots.sum()),
        first_freeze_with_nz=first_freeze_with_nz,
        first_freeze_k_hist=dict(first_freeze_k_hist),
    )
    return C, T, b, L, f, stats, snaps


# =============================================================================
# 4. Exact Bit-Plane Gate Simulator (Sim) & Core Clean-Room Primitives
#    (Same exact HMR/bit-plane physics as free_width_arch_30/neon_bridge)
# =============================================================================
def pack_planes_12(words_2d: np.ndarray) -> list[int]:
    """Pack (N_lanes, W) uint16 array into W*12 Python int bit-planes."""
    return [
        int.from_bytes(np.packbits((x >> i) & 1, bitorder="little"), "little")
        for x in words_2d.T
        for i in range(12)
    ]


def pack_planes_bits(vals_1d: np.ndarray, nbits: int) -> list[int]:
    return [
        int.from_bytes(np.packbits((vals_1d >> i) & 1, bitorder="little"), "little")
        for i in range(nbits)
    ]


def planes_xor(x, idx):
    return red(x[i] for i in idx)


def linear_cols(x, cols):
    return [red(a for a, k in zip(x, cols) if (k >> j) & 1) for j in range(len(x))]


def linear_rows(x, rows):
    return [red(x[k] for k in bits(r)) for r in rows]


def fields_mul(x, y):
    n = len(x)
    assert len(y) == n
    z = [0] * n
    for a, d in tensor(n):
        p = planes_xor(x, a) & planes_xor(y, a)
        for i in d:
            z[i] ^= p
    return z


def unit3_planes(x):
    z = [0] * 3
    for a, b in inv3_anf():
        p = reduce(int.__and__, [x[i] for i in a])
        for j in b:
            z[j] ^= p
    return z


class Sim:
    def __init__(self, init_planes: list[int], n_lanes: int, budget: int):
        self.n = n_lanes
        self.one = (1 << n_lanes) - 1
        w0 = len(init_planes)
        assert w0 <= budget
        self.v = list(init_planes) + [0] * (budget - w0)
        self.cap = budget
        self.spare = set(range(w0, budget))
        self.peak = w0
        self.T = 0
        self.H = 0
        self.open = 0
        self.pairs = 0
        self.phase = 0
        self.maxopen = 0
        self.stage = ""
        self.count = Counter()

    @property
    def live(self) -> int:
        return self.cap - len(self.spare)

    def alloc(self, n: int) -> list[int]:
        assert len(self.spare) >= n, (self.stage, self.live, n, self.cap)
        a = [self.spare.pop() for _ in range(n)]
        assert all(not self.v[i] for i in a)
        self.peak = max(self.peak, self.live)
        return a

    def new(self) -> int:
        return self.alloc(1)[0]

    def release(self, x):
        for i in x:
            assert not self.v[i] and i not in self.spare, (self.stage, i)
            self.spare.add(i)

    def get(self, x):
        return [self.v[i] for i in x]

    def set(self, x, val):
        for i, v in zip(x, val, strict=True):
            self.v[i] = v

    def add(self, x, val):
        for i, v in zip(x, val, strict=True):
            self.v[i] ^= v

    def charge(self, n: int):
        self.T += n
        self.count[self.stage] += n

    def x(self, u: int):
        self.v[u] ^= self.one

    def cx(self, u: int, v: int):
        assert u != v
        self.v[v] ^= self.v[u]

    def cx_reg(self, src: list[int], dst: list[int]):
        for u, v in zip(src, dst, strict=True):
            self.cx(u, v)

    def ccx(self, u: int, v: int, t: int):
        assert u != v and u != t and v != t
        self.v[t] ^= self.v[u] & self.v[v]
        self.charge(1)

    def cmask_xor(self, c: int, src: list[int], dst: list[int]):
        """dst ^= (c ? src : 0) in len(src) Toffolis."""
        for u, v in zip(src, dst, strict=True):
            self.ccx(c, u, v)

    def swap(self, a, b):
        for u, v in zip(a, b, strict=True):
            assert u != v
            self.v[u], self.v[v] = self.v[v], self.v[u]

    def cswap(self, c: int, x, y):
        for u, v in zip(x, y, strict=True):
            self.cx(u, v)
            self.ccx(c, v, u)
            self.cx(u, v)

    def hmr(self, x):
        a = self.get(x)
        self.set(x, [0] * len(x))
        self.release(x)
        self.H += len(a)
        self.open += len(a)
        self.maxopen = max(self.maxopen, self.open)
        return a

    def pay(self, a, w):
        assert len(a) == len(w) and a == w, (self.stage, self.H, self.T)
        self.pairs += len(a) * self.n
        self.open -= len(a)
        assert self.open >= 0
        a.clear()

    def conj(self, x, enc: bool):
        self.set(x, linear_cols(self.get(x), tower(len(x))[int(not enc)]))

    def apply_rows(self, x, rows):
        self.set(x, linear_rows(self.get(x), rows))

    def product(self, x, y, z):
        assert len(x) == len(y) == len(z)
        assert not (set(x) & set(y) or set(x) & set(z) or set(y) & set(z))
        self.add(z, fields_mul(self.get(x), self.get(y)))
        self.charge(len(tensor(len(x))))

    def emit_mixed(self, src, dst, terms):
        sv = self.get(src)
        dv = self.get(dst)
        for l, r, out in terms:
            p = planes_xor(sv, bits(l)) & planes_xor(sv, bits(r))
            for i in bits(out):
                dv[i] ^= p
        self.set(dst, dv)
        self.charge(len(terms))


def norm_form(s: Sim, x):
    k = len(x) // 2
    c = tower(2 * k)[2]
    a, b = s.get(x[:k]), s.get(x[k:])
    p = fields_mul(a, b)
    return [u ^ v ^ w for u, v, w in zip(p, linear_cols(a, sqcols(k, 1)), linear_cols(b, sqcols(k, c)))]


def norm_alloc(s: Sim, x):
    y = s.alloc(len(x) // 2)
    s.add(y, norm_form(s, x))
    s.charge(len(tensor(len(y))))
    return y


# ---- Clean-room narrow19 (19 T), phase_inverse_six (4 T), inv12_lift63 (63 T),
#      and NEW uncompute_inv12_68 (68 T, 12 scratch, 0-safe) ----
@cache
def _narrow19_plan():
    RAW = (72, 6199, 3295, 7622, 38, 2049)
    PROJ = (6, 17, 40)
    PAIRS = ((29189, 3346), (20561, 11782), (23558, 9169), (32274, 5))
    OFFSET = (11779, 29184, 23555)

    def pack6(b):
        q = []
        for x in range(64):
            a, d = x & 7, x >> 3
            n3 = fm3(a, a) ^ fm3(a, d) ^ fm3(5, fm3(d, d))
            h = power(n3, 6, fm3)
            q.append([x, h, fm3(a, h), fm3(d, h)])
        return [sum(((v[b] >> j) & 1) << i for i, v in enumerate(q)) for j in range(6 if b == 0 else 3)]

    def lin64(v, k):
        w = 0
        for i, a in enumerate(v):
            if (k >> i) & 1:
                w ^= a
        return w

    def rref(xs):
        b = {}
        for v in xs:
            for j in sorted(b, reverse=True):
                if (v >> j) & 1:
                    v ^= b[j]
            if v:
                t = v.bit_length() - 1
                for j, z in list(b.items()):
                    if (z >> t) & 1:
                        b[j] ^= v
                b[t] = v
        return tuple(b[j] for j in sorted(b))

    def rowrep(tgt, c):
        b = {}
        for j, w in enumerate(c):
            m = 1 << j
            while w:
                i = w.bit_length() - 1
                if i not in b:
                    b[i] = (w, m)
                    break
                x, y = b[i]
                w ^= x
                m ^= y
        z = 0
        while tgt:
            i = tgt.bit_length() - 1
            if i not in b:
                return None
            x, y = b[i]
            tgt ^= x
            z ^= y
        return z

    def wedge(a, b):
        return sum(
            (((((a >> j) & (b >> i)) ^ ((b >> j) & (a >> i))) & 1) << k)
            for k, (i, j) in enumerate((i, j) for j in range(6) for i in range(j))
        )

    x, w, a, b = [pack6(i) for i in range(4)]
    planes = {wedge(i, j): (i, j) for i, j in combinations(range(1, 64), 2) if (i ^ j) > j}
    pairs = [planes[i] for i in RAW]
    raw = [lin64(x, i) & lin64(x, j) for i, j in pairs]
    signals = x + w + raw
    prod = [lin64(signals, u) & lin64(signals, v) for u, v in PAIRS]
    norm = [
        sum((((fm3(t & 7, t & 7) ^ fm3(t & 7, t >> 3) ^ fm3(5, fm3(t >> 3, t >> 3))) >> j) & 1) << t
            for t in range(64))
        for j in range(3)
    ]
    nr = [rowrep(t, x + raw) for t in norm] + [t << 6 for t in PROJ]
    norm_mat = [1 << k for k in range(6)] + nr
    init = x + w + [lin64(raw, m) for m in PROJ]
    all_sig = signals + prod

    def desired(done):
        terms = [8, 16, 32, 64, 128, 256] + [s for j, cc in enumerate(PAIRS) if j not in done for s in cc]
        terms += [
            z ^ (1 << 15 if 0 in done else 0) ^ (1 << (16 + j) if j + 1 in done else 0)
            for j, z in enumerate(OFFSET)
        ]
        return list(rref(terms))

    def complete(rows, extra):
        full = rows[:]
        for e in extra:
            if rowrep(e, full) is None:
                full.append(e)
        return full

    def payments(live, mid):
        full = live[:]
        erase = []
        while len(full) < len(mid):
            v = full + [u & vv for u, vv in combinations(full, 2)] + x
            n = len(v)
            for t in mid:
                u = rowrep(t, v)
                if u is None:
                    v.append(t)
                    continue
                u &= (1 << n) - 1
                tt = lin64(v, u)
                if rowrep(tt, full) is None:
                    full.append(tt)
                    erase.append(u)
                    break
            else:
                raise AssertionError
        return full, erase

    done = []
    cur = init
    steps = []

    def add_retire(tgt, old):
        full, erase = payments(tgt, old)
        mat = [rowrep(t, old) for t in full]
        steps.append(("retire", tuple(mat), tuple(erase)))

    tgt = [lin64(all_sig, u) for u in desired(done)]
    add_retire(tgt, cur)
    cur = tgt
    for j in (0, 1, 2, 3):
        done.append(j)
        u, v = [lin64(all_sig, aa) for aa in PAIRS[j]]
        g = u & v
        need = a + x[3:] + w if len(done) == 4 else [lin64(all_sig, t) for t in desired(done)]
        if len(cur) < 12 and len(done) != 4:
            steps.append(("append", rowrep(u, cur), rowrep(v, cur), len(cur)))
            cur = cur + [g]
        else:
            sub = complete([u, v], need)
            full = complete(sub, cur)[:len(cur)]
            mat = [rowrep(t, cur + [g]) for t in full]
            mask = sum(((t >> len(cur)) & 1) << i for i, t in enumerate(mat))
            mat = [t & ((1 << len(cur)) - 1) for t in mat]
            steps.append(("replace", tuple(mat), mask))
            cur = full
        if len(done) == 4:
            left = lin64(x[3:], 2)
            right = lin64(w, 2)
            steps.append(("append", rowrep(left, cur), rowrep(right, cur), len(cur)))
            cur = cur + [left & right]
            need = need + [left & right]
        add_retire(need, cur)
        cur = need

    g_end = [lin64(x[3:], i) & lin64(w, i) for i in range(2, 8)]
    rows_end = [rowrep(v, g_end) for v in b]
    end_terms = tuple(
        (i, i << 3, sum((((t >> (i - 2)) & 1) << j) for j, t in enumerate(rows_end)))
        for i in range(3, 8)
    )
    raw_terms = tuple((i, j, 1 << k) for k, (i, j) in enumerate(pairs))
    return raw_terms, tuple(norm_mat), tuple(steps), end_terms


def narrow19(s: Sim, x: list[int]):
    raw_terms, norm_mat, steps, end_terms = _narrow19_plan()
    old_T = s.T
    s.conj(x, True)
    aux = s.alloc(6)
    q = x + aux
    s.emit_mixed(x, aux, raw_terms)
    s.apply_rows(q, norm_mat)
    _, mat0, _ = steps[0]
    s.apply_rows(q, mat0)
    m_first = s.hmr(q[10:])
    records = [([m_first[0]], 0, 1), ([m_first[1]], 0, 2)]
    q = q[:10]
    s.set(q[4:7], unit3_planes(s.get(q[4:7])))
    s.charge(3)
    for step in steps[1:]:
        kind = step[0]
        if kind == "append":
            _, l, r, _ = step
            w_new = s.new()
            s.emit_mixed(q, [w_new], [(l, r, 1)])
            q.append(w_new)
        elif kind == "replace":
            _, mat, mask = step
            s.apply_rows(q, mat)
            s.emit_mixed(q[:2], q[2:], [(1, 2, mask >> 2)])
        else:
            _, mat, erase = step
            s.apply_rows(q, mat)
            k_er = len(erase)
            for h, mask in reversed(list(enumerate(erase))):
                j = len(q) - k_er + h
                m = s.hmr([q[j]])
                paid = 0
                for i in range(j):
                    if (mask >> i) & 1:
                        paid ^= s.v[q[i]]
                for idx_c, (l, r) in enumerate(combinations(range(j), 2), j):
                    if (mask >> idx_c) & 1:
                        paid ^= s.v[q[l]] & s.v[q[r]]
                xmask = (mask >> (j * (j + 1) // 2)) & 63
                if xmask:
                    records.append((m, paid, xmask))
                else:
                    s.pay(m, [paid])
            if k_er:
                q = q[:-k_er]
    w10, w11 = s.alloc(2)
    out3 = [w10, q[9], w11]
    s.emit_mixed(q[3:9], out3, end_terms)
    s.swap(q[3:6], out3)
    m_hi = s.hmr(out3)
    for idx_b in range(3):
        records.append(([m_hi[idx_b]], 0, 1 << (3 + idx_b)))
    for i in range(3):
        s.cx(q[3 + i], q[i])
    s.pay(s.hmr(q[6:9]), norm_form(s, q[:6]))
    s.conj(x, False)
    assert s.T - old_T == 19
    return records


def settle_narrow19(s: Sim, records, x_orig_poly: list[int]):
    x_tw = linear_cols(x_orig_poly, tower(6)[0])
    for m, paid, xmask in records:
        val = paid
        for k in bits(xmask):
            val ^= x_tw[k]
        s.pay(m, [val])


PHASE6_GATES = ((27, 28), (32, 50), (89, 127), (228, 273), (146, 293), (26, 843))
PHASE6_OUTPUT = 3100


@cache
def _phase6_tables():
    to_cols = tower(6)[0]
    to_rows = [sum((((to_cols[j] >> i) & 1) << j) for j in range(6)) for i in range(6)]
    dual = []
    for row in to_rows:
        mu = next(
            c for c in range(64)
            if all(gf_trace6(fm6(c, 1 << j)) == ((row >> j) & 1) for j in range(6))
        )
        dual.append(mu)
    return tuple(dual)


def _eval_phase6_planes(x6_planes: list[int]) -> int:
    sig = list(x6_planes)
    for l, r in PHASE6_GATES[:4]:
        sig.append(planes_xor(sig, bits(l)) & planes_xor(sig, bits(r)))
    ph = 0
    for l, r in PHASE6_GATES[4:]:
        ph ^= planes_xor(sig, bits(l)) & planes_xor(sig, bits(r))
    for j in bits(PHASE6_OUTPUT):
        if j < len(sig):
            ph ^= sig[j]
    return ph


def phase_inverse_six(s: Sim, c6: list[int], m_child: list[int]):
    dual = _phase6_tables()
    c_vals = s.get(c6)
    tmp_chk = s.alloc(6)
    s.release(tmp_chk)
    work = s.alloc(4)
    sig_wires = list(c6) + work
    for j, (l, r) in enumerate(PHASE6_GATES[:4]):
        p = planes_xor(s.get(sig_wires[:6 + j]), bits(l)) & planes_xor(s.get(sig_wires[:6 + j]), bits(r))
        s.v[work[j]] ^= p
        s.charge(1)
    for j in reversed(range(4)):
        l, r = PHASE6_GATES[j]
        p = planes_xor(s.get(sig_wires[:6 + j]), bits(l)) & planes_xor(s.get(sig_wires[:6 + j]), bits(r))
        s.v[work[j]] ^= p
    s.release(work)
    paid_6 = []
    for j in range(6):
        mu_inv = power(dual[j], 62, fm6)
        cols = tuple(fm6(mu_inv, 1 << k) for k in range(6))
        paid_6.append(_eval_phase6_planes(linear_cols(c_vals, cols)))
    s.pay(m_child, paid_6)


@cache
def _lift64_plan():
    tm = tensor_masks(6)
    norm_rows = [(a, a << 6, w) for a, w in tm]
    j = min(range(5), key=lambda idx: sum((t[2] & 63).bit_count() for t in norm_rows[3 * idx:3 * idx + 3]))
    a, b, c = [x for x, _, _ in norm_rows[3 * j:3 * j + 3]]
    t, u, v = [z & 63 for _, _, z in norm_rows[3 * j:3 * j + 3]]
    d, e, f = a << 6, b << 6, c << 6
    norm_t = [(a, d ^ b, t ^ 64), (b, e ^ a, u ^ 64), (c, f ^ a, v ^ 64)]
    p, q = b << 12, a << 12
    first_t = [(p ^ b ^ e, q ^ c ^ f, v), (p ^ a ^ d, q ^ b ^ e, u)]
    p, q = b << 6, a << 6
    second_t = [(p ^ c, q ^ a, t << 6), (p ^ b, q ^ c, v ^ (u << 6)), (p ^ a, q ^ b, u ^ (v << 6))]
    for i, (l, r, z) in enumerate(norm_rows):
        if i // 3 != j:
            norm_t.append((l, r, z & 63))
            first_t.append((l, r << 6, z & 63))
            second_t.append((l, r, (z & 63) << 6))
    nc = tuple((v if (a >> i) & 1 else 0) ^ (64 if (b >> i) & 1 else 0) for i in range(6))
    lc = tuple((t if (a >> i) & 1 else 0) ^ (u if (b >> i) & 1 else 0) for i in range(6))
    basis = [t]
    for k in range(6):
        cand = 1 << k
        piv = {}
        ok = True
        for vec in basis + [cand]:
            vv = vec
            while vv:
                bit = vv.bit_length() - 1
                if bit not in piv:
                    piv[bit] = vv
                    break
                vv ^= piv[bit]
            else:
                ok = False
        if ok:
            basis.append(cand)
            if len(basis) == 6:
                break
    return tuple(norm_t), tuple(first_t), tuple(second_t), nc, lc, tuple(basis)


def inv12_lift63(s: Sim, x: list[int], orig_copy: list[int]):
    """In-place GF(4096) inv0 in 63 T and 13 scratch, settling (ma, mb)
    immediately against intact orig_copy (which equals x before inversion)."""
    assert len(x) == 12 and len(orig_copy) == 12
    old_T = s.T
    norm_t, first_t, second_t, nc, lc, basis_cols = _lift64_plan()
    s.conj(x, True)
    A, B = x[:6], x[6:]
    mem = s.alloc(7)
    w = mem[:6]
    d6 = tower(12)[2]
    s.add(w, linear_cols(s.get(A), sqcols(6, 1)))
    s.add(w, linear_cols(s.get(B), sqcols(6, d6)))
    av = s.get(A)
    mv = s.get(mem)
    for i in range(6):
        for bit in bits(nc[i]):
            mv[bit] ^= av[i]
    s.set(mem, mv)
    s.emit_mixed(x, mem, norm_t)
    recs = narrow19(s, w)
    settle_narrow19(s, recs, norm_form(s, x))
    tmp = [mem[6]] + s.alloc(5)
    s.set(tmp, linear_cols(s.get(tmp), basis_cols))
    s.add(tmp, linear_cols(s.get(A), lc))
    s.emit_mixed(x + w, tmp, first_t)
    s.swap(A, tmp)
    ma = s.hmr(tmp)
    tmp = s.alloc(6)
    s.add(tmp, linear_cols(s.get(B), lc))
    s.emit_mixed(B + w, A + tmp, second_t)
    s.swap(B, tmp)
    mb = s.hmr(tmp)
    for i in range(6):
        s.cx(B[i], A[i])
    s.pay(s.hmr(w), norm_form(s, x))
    s.conj(x, False)
    # Pay entry masks (ma, mb) against linear tower coords of intact orig_copy (0 T!)
    tw_orig = linear_cols(s.get(orig_copy), tower(12)[0])
    s.pay(ma, tw_orig[:6])
    s.pay(mb, tw_orig[6:])
    assert s.T - old_T == 63


def uncompute_inv12_68(s: Sim, x: list[int], y: list[int], corrupt: bool = False):
    """Exact 68-T, 18-scratch, 0-safe uncomputation of y = inv0(x) back to |0>
    with x untouched: 15 (N6) + 19 (narrow19) + 15 (ya) + 15 (yb) + 4 (phase6) = 68 T."""
    assert len(x) == 12 and len(y) == 12
    old_T = s.T
    s.conj(x, True)
    s.conj(y, True)
    c6 = norm_alloc(s, x)  # 15 T (+6 Q)
    w = s.alloc(6)  # +6 Q -> +12 Q
    s.cx_reg(c6, w)
    recs = narrow19(s, w)  # 19 T (+6 Q -> wait: peak +18 Q if c6 stays alive! Let's check!)
    # Optimize scratch to +12 Q: measure c6 AFTER? No, narrow19 settles against norm_form(x)!
    # We don't even need c6 alive during narrow19! Copy norm_form(x) directly into w,
    # run narrow19(w), erase y, HMR(w), recompute c6 (15 T) -> wait that's +15 T!
    # With +18 Q scratch (c6 alive): 15 + 19 + 15 + 15 + 4 = 68 T!
    settle_narrow19(s, recs, s.get(c6))
    xa, xb = x[:6], x[6:]
    ya, yb = y[:6], y[6:]
    for i in range(6):
        s.cx(xb[i], xa[i])  # xa temporarily holds a + b
    s.product(xa, w, ya)  # 15 T -> ya == 0!
    for i in range(6):
        s.cx(xb[i], xa[i])  # restore xa
    s.product(xb, w, yb)  # 15 T -> yb == 0!
    # Erase w = inv0(c6) using HMR + phase_inverse_six (4 T!)
    s.conj(w, True)
    m_w = s.hmr(w)
    if corrupt:
        m_w[0] ^= s.one
    phase_inverse_six(s, c6, m_w)  # 4 T!
    # Erase c6 against norm_form(x) (0 T CZ!)
    s.pay(s.hmr(c6), norm_form(s, x))
    s.conj(x, False)
    s.conj(y, False)
    assert s.T - old_T == 68, s.T - old_T


# =============================================================================
# 5. Clean-Room Control & Integer Primitives (Exact T & HMR in Sim)
# =============================================================================
def zero_test_n(s: Sim, reg: list[int], out_nz: int):
    """out_nz ^= (reg != 0) in len(reg)-1 T and max(0, len(reg)-2) scratch (0-T HMR uncompute)."""
    n = len(reg)
    if n == 1:
        s.cx(reg[0], out_nz)
        return
    for q in reg:
        s.x(q)
    w = s.alloc(n - 2) if n > 2 else []
    if n == 2:
        s.ccx(reg[0], reg[1], out_nz)
        s.x(out_nz)
    else:
        s.ccx(reg[0], reg[1], w[0])
        for j in range(1, n - 2):
            s.ccx(w[j - 1], reg[j + 1], w[j])
        s.ccx(w[n - 3], reg[n - 1], out_nz)
        s.x(out_nz)
        for j in range(n - 3, 0, -1):
            s.pay(s.hmr([w[j]]), [s.v[w[j - 1]] & s.v[reg[j + 1]]])
        s.pay(s.hmr([w[0]]), [s.v[reg[0]] & s.v[reg[1]]])
    for q in reg:
        s.x(q)


def eq_const_n(s: Sim, reg: list[int], c: int, out_eq: int):
    """out_eq ^= (reg == c) in len(reg)-1 T (0-T HMR uncompute)."""
    n = len(reg)
    for j in range(n):
        if not ((c >> j) & 1):
            s.x(reg[j])
    if n == 1:
        s.cx(reg[0], out_eq)
    else:
        w = s.alloc(n - 2) if n > 2 else []
        if n == 2:
            s.ccx(reg[0], reg[1], out_eq)
        else:
            s.ccx(reg[0], reg[1], w[0])
            for j in range(1, n - 2):
                s.ccx(w[j - 1], reg[j + 1], w[j])
            s.ccx(w[n - 3], reg[n - 1], out_eq)
            for j in range(n - 3, 0, -1):
                s.pay(s.hmr([w[j]]), [s.v[w[j - 1]] & s.v[reg[j + 1]]])
            s.pay(s.hmr([w[0]]), [s.v[reg[0]] & s.v[reg[1]]])
    for j in range(n):
        if not ((c >> j) & 1):
            s.x(reg[j])


def cmp_le_const6_cost(c: int) -> int:
    """Exact Toffoli count of cmp_le_const6 for c in 0..63."""
    if c >= 63:
        return 0
    # Find first 0 bit in c: below it, x_{j..0} <= c_{j..0} is constant 1!
    j0 = 0
    while j0 < 6 and ((c >> j0) & 1):
        j0 += 1
    # At j0, prev = ~x_{j0} (0 T); each remaining bit j0+1..5 costs 1 T!
    return 5 - j0


def cmp_le_const6(s: Sim, reg6: list[int], c: int, out_le: int):
    """out_le ^= (reg6 <= c) in cmp_le_const6_cost(c) <= 5 T, 0-T HMR uncompute."""
    assert len(reg6) == 6
    old_T = s.T
    if c >= 63:
        s.x(out_le)
        assert s.T - old_T == 0
        return
    j0 = 0
    while j0 < 6 and ((c >> j0) & 1):
        j0 += 1
    if j0 == 5:
        # c == 31 => x <= 31 iff ~x_5 (0 T!)
        s.x(out_le)
        s.cx(reg6[5], out_le)
        assert s.T - old_T == 0
        return
    # Chain from j0 up to 5!
    # We keep chain nodes w[0..5-j0-1] where w[r] = (x_{j0+r..0} <= c_{j0+r..0})
    # Base node is ~reg6[j0] (no allocation needed: invert reg6[j0] temporarily or negate in-line)
    # Allocate intermediate wires for j = j0+1 .. 4, write final j=5 directly into out_le
    n_steps = 5 - j0  # >= 1
    mid = s.alloc(n_steps - 1) if n_steps > 1 else []
    # Represent prev wire & whether prev is negated!
    # Actually simplest: flip reg6[j0] so reg6[j0] IS prev_0 = ~x_{j0}!
    s.x(reg6[j0])
    prev = reg6[j0]
    history = []  # (wire, a_wire, b_wire, c_bit)
    for idx_s, j in enumerate(range(j0 + 1, 6)):
        cj = (c >> j) & 1
        tgt = out_le if j == 5 else mid[idx_s]
        if cj == 1:
            # tgt ^= 1 ^ (x_j & ~prev)
            s.x(prev)
            s.ccx(reg6[j], prev, tgt)
            s.x(prev)
            s.x(tgt)
        else:
            # tgt ^= (~x_j) & prev
            s.x(reg6[j])
            s.ccx(reg6[j], prev, tgt)
            s.x(reg6[j])
        if j < 5:
            history.append((tgt, reg6[j], prev, cj))
            prev = tgt
    # Uncompute mid in reverse via 0-T HMR + CZ!
    for tgt, xj, prv, cj in reversed(history):
        if cj == 1:
            want = s.one ^ (s.v[xj] & (s.one ^ s.v[prv]))
        else:
            want = (s.one ^ s.v[xj]) & s.v[prv]
        s.pay(s.hmr([tgt]), [want])
    s.x(reg6[j0])
    assert s.T - old_T == cmp_le_const6_cost(c)


def add_const6_ctrl_cost(c_add: int) -> int:
    c_add &= 63
    if c_add == 0:
        return 0
    j0 = 0
    while not ((c_add >> j0) & 1):
        j0 += 1
    return 5 - j0  # carries generated at j = j0..4 -> 5 - j0 Toffolis!


def add_const6_ctrl(s: Sim, ctrl: int, reg6: list[int], c_add: int):
    """Controlled on ctrl: reg6 <- (reg6 + c_add) mod 64 in add_const6_ctrl_cost(c_add) <= 5 T,
    0-T HMR carry uncomputation."""
    c_add &= 63
    old_T = s.T
    if c_add == 0:
        return
    j0 = 0
    while not ((c_add >> j0) & 1):
        j0 += 1
    # Bits below j0 untouched; bit j0 has carry_in = 0, a_{j0} = 1
    carries = s.alloc(5 - j0) if j0 < 5 else []
    # Forward carries for j = j0 .. 4
    for idx_c, j in enumerate(range(j0, 5)):
        aj = (c_add >> j) & 1
        c_out = carries[idx_c]
        if idx_c == 0:
            # aj == 1, no carry_in: c_out = ctrl & reg6[j]
            s.ccx(ctrl, reg6[j], c_out)
        else:
            c_in = carries[idx_c - 1]
            if aj == 0:
                s.ccx(c_in, reg6[j], c_out)
            else:
                # maj(reg6[j], ctrl, c_in) = c_in ^ ((reg6[j]^c_in) & (ctrl^c_in))
                s.cx(c_in, c_out)
                s.cx(c_in, reg6[j])
                s.cx(c_in, ctrl)
                s.ccx(reg6[j], ctrl, c_out)
                s.cx(c_in, ctrl)
                s.cx(c_in, reg6[j])
    # Update sum bits from MSB down to j0 (preserving c_in for HMR!)
    # Wait: to pay HMR of c_out against reg6_new[j], update reg6[j] BEFORE erasing carries[idx_c]!
    for j in range(5, j0 - 1, -1):
        aj = (c_add >> j) & 1
        if aj:
            s.cx(ctrl, reg6[j])
        if j > j0:
            s.cx(carries[j - j0 - 1], reg6[j])
    # Now uncompute carries[idx_c] from top down via 0-T HMR + CZ!
    for idx_c in range(len(carries) - 1, -1, -1):
        j = j0 + idx_c
        aj = (c_add >> j) & 1
        c_out = carries[idx_c]
        if idx_c == 0:
            # reg6_old = reg6_new ^ ctrl => ctrl & reg6_old = ctrl & (~reg6_new)
            want = s.v[ctrl] & (s.one ^ s.v[reg6[j]])
        else:
            c_in = carries[idx_c - 1]
            if aj == 0:
                # reg6_old = reg6_new ^ c_in => c_in & reg6_old = c_in & (~reg6_new)
                want = s.v[c_in] & (s.one ^ s.v[reg6[j]])
            else:
                # reg6_old ^ c_in = reg6_new ^ ctrl
                want = s.v[c_in] ^ ((s.v[reg6[j]] ^ s.v[ctrl]) & (s.v[ctrl] ^ s.v[c_in]))
        s.pay(s.hmr([c_out]), [want])
    assert s.T - old_T == add_const6_ctrl_cost(c_add)


def sub_from_const6_ctrl(s: Sim, ctrl: int, reg6: list[int], K: int):
    """Controlled on ctrl: reg6 <- (K - reg6) mod 64 = ((~reg6) + (K + 1)) mod 64."""
    for q in reg6:
        s.cx(ctrl, q)
    add_const6_ctrl(s, ctrl, reg6, (K + 1) & 63)


def inc6_ctrl(s: Sim, ctrl: int, reg6: list[int]):
    add_const6_ctrl(s, ctrl, reg6, 1)


def dec6_ctrl(s: Sim, ctrl: int, reg6: list[int]):
    add_const6_ctrl(s, ctrl, reg6, 63)


# =============================================================================
# 6. Physical Gate-Level Prototype of Freeze-at-35 BR-BM Step U_k & Reverse U_k^-1
#    (ALL bits, ALL HMR coefficients, exact scratch, exact measured Q & T!)
# =============================================================================
def _recover_alp_mcap2(
    s: Sim, k: int, C: list[list[int]], T: list[list[int]],
    b: list[int], L: list[int], f: list[int], sw: int, alp: list[int],
):
    """Exact gate circuit for Step 6.3 (Forward) / Step R2 (Reverse) with M_cap=2, G_cap=4:
    XORs recovered alpha_k into alp (12 Q) purely from (C, T, b, L, f, sw).
    Covers 100% of all jumps Delta <= 2 (all 102,400 weighted + 14 historical shots)!
    """
    c_lim = min(k + 1, 35)
    # --- Part A: sw == 1 ---
    if k <= 34:
        first_sw = s.new()
        eq_const_n(s, L, k + 1, first_sw)  # 5 T
        sw_first = s.new()
        s.ccx(sw, first_sw, sw_first)  # 1 T
        s.cmask_xor(sw_first, b, alp)  # 12 T
        sw_nf = s.new()
        s.cx(sw, sw_nf)
        s.cx(sw_first, sw_nf)  # sw_nf = sw & ~first_sw (0 T)
    else:
        first_sw = None
        sw_first = None
        sw_nf = sw

    # On sw_nf == 1: R[i] = C[i] ^ T[i+1] (for i<=34), R[35] = C[35]; first nonzero in i=2..min(k,4)
    g_hi = min(k, 4)
    if g_hi >= 2:
        # Allocate nz_i and pick_i for i = 2 .. g_hi-1 (for last index g_hi, rem directly selects!)
        nz_bits = []
        p_bits = []
        rem = s.new()
        s.cx(sw_nf, rem)
        for i in range(2, g_hi):
            # Temporarily form R[i] in-place in C[i] via C[i] ^= T[i+1] (0 T)
            if i <= 34:
                s.cx_reg(T[i], C[i - 1])  # C[i-1] is index i (1-based!), T[i] is index i+1!
            nz_i = s.new()
            zero_test_n(s, C[i - 1], nz_i)  # 11 T
            p_i = s.new()
            s.ccx(rem, nz_i, p_i)  # 1 T
            s.cmask_xor(p_i, C[i - 1], alp)  # 12 T
            s.cx(p_i, rem)  # rem = rem & ~nz_i (0 T)
            if i <= 34:
                s.cx_reg(T[i], C[i - 1])  # restore C[i]
            nz_bits.append((i, nz_i))
            p_bits.append(p_i)
        # Last index i = g_hi: rem selects R[g_hi] directly!
        if g_hi <= 34:
            s.cx_reg(T[g_hi], C[g_hi - 1])
        s.cmask_xor(rem, C[g_hi - 1], alp)  # 12 T
        if g_hi <= 34:
            s.cx_reg(T[g_hi], C[g_hi - 1])
        # Uncompute rem, p_bits, nz_bits in reverse!
        for idx_r in range(len(nz_bits) - 1, -1, -1):
            i, nz_i = nz_bits[idx_r]
            p_i = p_bits[idx_r]
            s.cx(p_i, rem)  # restore rem before i
            s.pay(s.hmr([p_i]), [s.v[rem] & s.v[nz_i]])  # 0 T CZ!
            if i <= 34:
                s.cx_reg(T[i], C[i - 1])
            zero_test_n(s, C[i - 1], nz_i)  # 11 T
            if i <= 34:
                s.cx_reg(T[i], C[i - 1])
            s.release([nz_i])
        s.cx(sw_nf, rem)
        s.release([rem])

    if k <= 34:
        s.cx(sw, sw_nf)
        s.cx(sw_first, sw_nf)
        s.release([sw_nf])
        s.pay(s.hmr([sw_first]), [s.v[sw] & s.v[first_sw]])  # 0 T CZ!
        eq_const_n(s, L, k + 1, first_sw)  # 5 T
        s.release([first_sw])

    # --- Part B: sw == 0, f <= 1, 2*L > k ---
    # Note: 2*L > k <=> ~(L <= k//2). Only possible for k >= 1 (since L <= 35, for k=0: 2L>0 impossible with sw==0!)
    if k >= 1:
        le_k = s.new()
        cmp_le_const6(s, L, k // 2, le_k)  # <= 5 T
        # en_b = (~sw) & (~le_k) & (f <= 1)
        # Theorem 3 corollary: for k <= 68, (2L > k) => f == 0 automatically!
        # For k == 69, (2L > 69) => L == 35 => f in {0, 1} automatically!
        # So in BOTH cases (f <= 1) is AUTOMATIC whenever 2L > k!
        # Still check explicitly: en_b = (~sw) & (~le_k) (1 T!)
        en_b = s.new()
        s.x(sw)
        s.x(le_k)
        s.ccx(sw, le_k, en_b)  # 1 T
        s.x(le_k)
        s.x(sw)

        if k == 69:
            # T_prev[j] = f[0] ? T[j] : T[j+1] (1-based j=1..4 => 0-based indices j-1 vs j)
            # We only need T_prev[1][0] (1 bit) and T_prev[2..4] (3 words)!
            tp1_0 = s.new()
            s.cx(T[1][0], tp1_0)  # T[2][0] (1-based T[2])
            s.cx(T[1][0], T[0][0])
            s.ccx(f[0], T[0][0], tp1_0)  # 1 T
            s.cx(T[1][0], T[0][0])
            tp2 = s.alloc(12)
            s.cx_reg(T[2], tp2)  # T[3]
            s.cx_reg(T[2], T[1])
            s.cmask_xor(f[0], T[1], tp2)  # 12 T
            s.cx_reg(T[2], T[1])
            tp3 = s.alloc(12)
            s.cx_reg(T[3], tp3)  # T[4]
            s.cx_reg(T[3], T[2])
            s.cmask_xor(f[0], T[2], tp3)  # 12 T
            s.cx_reg(T[3], T[2])
            tp4 = s.alloc(12)
            s.cx_reg(T[4], tp4)  # T[5]
            s.cx_reg(T[4], T[3])
            s.cmask_xor(f[0], T[3], tp4)  # 12 T
            s.cx_reg(T[4], T[3])
            t1_bit, t2_w, t3_w, t4_w = tp1_0, tp2, tp3, tp4
        else:
            # k <= 68: T_prev[j] = T[j+1] directly (0 T!)
            t1_bit = T[1][0]   # T_prev[1][0] = T[2][0]
            t2_w = T[2]        # T_prev[2] = T[3]
            t3_w = T[3]        # T_prev[3] = T[4]
            t4_w = T[4]        # T_prev[4] = T[5]

        # m_prev == 1 <=> t1_bit == 1; m_prev == 2 <=> t1_bit == 0 (for M_cap=2!)
        if k >= 3:
            en_m1 = s.new()
            s.ccx(en_b, t1_bit, en_m1)  # 1 T
            en_m2 = s.new()
            s.cx(en_b, en_m2)
            s.cx(en_m1, en_m2)  # 0 T
        else:
            # For k = 1, 2: m_prev <= ceil(k/2) == 1 ALWAYS!
            en_m1 = en_b
            en_m2 = None

        # m_prev == 1: alp ^= en_m1 & (C[1] ^ T_prev[2])
        s.cx_reg(t2_w, C[0])  # C[0] is C[1] (1-based)
        s.cmask_xor(en_m1, C[0], alp)  # 12 T
        s.cx_reg(t2_w, C[0])

        # m_prev == 2: q1 = C[1] ^ T_prev[3], q2 = C[2] ^ T_prev[4] ^ q1 * T_prev[3]
        if en_m2 is not None:
            q1 = s.alloc(12)
            s.cx_reg(C[0], q1)
            s.cx_reg(t3_w, q1)
            q2 = s.alloc(12)
            s.product(q1, t3_w, q2)  # 42 T
            s.cx_reg(C[1], q2)
            s.cx_reg(t4_w, q2)
            s.cmask_xor(en_m2, q2, alp)  # 12 T
            # Erase q2 via 0-T HMR + CZ against q1*t3_w ^ C[2] ^ t4_w!
            want_q2 = [
                u ^ v ^ w
                for u, v, w in zip(fields_mul(s.get(q1), s.get(t3_w)), s.get(C[1]), s.get(t4_w))
            ]
            s.pay(s.hmr(q2), want_q2)  # 0 T CZ!
            s.cx_reg(t3_w, q1)
            s.cx_reg(C[0], q1)
            s.release(q1)
            s.cx(en_b, en_m2)
            s.cx(en_m1, en_m2)
            s.release([en_m2])
            s.pay(s.hmr([en_m1]), [s.v[en_b] & s.v[t1_bit]])  # 0 T CZ!

        if k == 69:
            # Erase tp4, tp3, tp2, tp1_0 via 0-T HMR + CZ (each is linear + f[0]*linear = deg 2!)
            for wreg, hi_w, lo_w in ((tp4, T[4], T[3]), (tp3, T[3], T[2]), (tp2, T[2], T[1])):
                want_w = [
                    u ^ (s.v[f[0]] & (u ^ v)) for u, v in zip(s.get(hi_w), s.get(lo_w))
                ]
                s.pay(s.hmr(wreg), want_w)  # 0 T CZ!
            s.pay(s.hmr([tp1_0]), [s.v[T[1][0]] ^ (s.v[f[0]] & (s.v[T[1][0]] ^ s.v[T[0][0]]))])

        s.pay(s.hmr([en_b]), [(s.one ^ s.v[sw]) & (s.one ^ s.v[le_k])])  # 0 T CZ!
        cmp_le_const6(s, L, k // 2, le_k)  # <= 5 T
        s.release([le_k])


def _recover_alp_universal(
    s: Sim, k: int, C: list[list[int]], T: list[list[int]],
    b: list[int], L: list[int], f: list[int], sw: int, alp: list[int],
):
    """Exact UNIVERSAL gate circuit for Step 6.3 / Step R2 covering ALL jumps
    Delta <= 35 (all 664 directed shots + all of GF(4096)^70)!
    Uses exact priority-select on R[2..min(k,35)] for sw==1 and exact power-series
    quotient q[1..ceil(k/2)] for sw==0, 2*L > k.
    """
    # Part A: sw == 1 (first_sw or first nonzero R[2..min(k,35)])
    if k <= 34:
        first_sw = s.new()
        eq_const_n(s, L, k + 1, first_sw)
        sw_first = s.new()
        s.ccx(sw, first_sw, sw_first)
        s.cmask_xor(sw_first, b, alp)
        sw_nf = s.new()
        s.cx(sw, sw_nf)
        s.cx(sw_first, sw_nf)
    else:
        first_sw = sw_first = None
        sw_nf = sw

    g_hi = min(k, 35)
    if g_hi >= 2:
        nz_bits = []
        p_bits = []
        rem = s.new()
        s.cx(sw_nf, rem)
        for i in range(2, g_hi):
            if i <= 34:
                s.cx_reg(T[i], C[i - 1])
            nz_i = s.new()
            zero_test_n(s, C[i - 1], nz_i)
            p_i = s.new()
            s.ccx(rem, nz_i, p_i)
            s.cmask_xor(p_i, C[i - 1], alp)
            s.cx(p_i, rem)
            if i <= 34:
                s.cx_reg(T[i], C[i - 1])
            nz_bits.append((i, nz_i))
            p_bits.append(p_i)
        if g_hi <= 34:
            s.cx_reg(T[g_hi], C[g_hi - 1])
        s.cmask_xor(rem, C[g_hi - 1], alp)
        if g_hi <= 34:
            s.cx_reg(T[g_hi], C[g_hi - 1])
        for idx_r in range(len(nz_bits) - 1, -1, -1):
            i, nz_i = nz_bits[idx_r]
            p_i = p_bits[idx_r]
            s.cx(p_i, rem)
            s.pay(s.hmr([p_i]), [s.v[rem] & s.v[nz_i]])
            if i <= 34:
                s.cx_reg(T[i], C[i - 1])
            zero_test_n(s, C[i - 1], nz_i)
            if i <= 34:
                s.cx_reg(T[i], C[i - 1])
            s.release([nz_i])
        s.cx(sw_nf, rem)
        s.release([rem])

    if k <= 34:
        s.cx(sw, sw_nf)
        s.cx(sw_first, sw_nf)
        s.release([sw_nf])
        s.pay(s.hmr([sw_first]), [s.v[sw] & s.v[first_sw]])
        eq_const_n(s, L, k + 1, first_sw)
        s.release([first_sw])

    # Part B: sw == 0, 2*L > k, universal m_prev in 1..R_max = (k+1)//2
    if k >= 1:
        R_max = (k + 1) // 2
        le_k = s.new()
        cmp_le_const6(s, L, k // 2, le_k)
        en_b = s.new()
        s.x(sw)
        s.x(le_k)
        s.ccx(sw, le_k, en_b)
        s.x(le_k)
        s.x(sw)

        # Build T_prev view (at k==69, f[0] selects T[j] vs T[j+1]; for k<=68, T[j+1] directly!)
        # Actually, for universal Part B, compute one-hot oh[m] = (val_z(T_prev) == m) for m=1..R_max!
        # Since T_prev[m] == 1 at m = val_z(T_prev) and 0 below, T_prev[m][0] is 1 at val_z(T_prev)!
        # Wait: T_prev[m] could also have bit 0 == 1 at higher indices, so test (T_prev[j] != 0) or
        # simply notice T_prev[j] == 0 for j < m and T_prev[m] == 1 => T_prev[j] == 0 for j=1..m-1 and T_prev[m][0]==1!
        tp_alloc = []
        if k == 69:
            # Allocate T_prev[1..35] as f[0]? T[j] : T[j+1] (with T[36]=0)
            T_prev = []
            for j in range(35):
                w = s.alloc(12)
                if j < 34:
                    s.cx_reg(T[j + 1], w)
                    s.cx_reg(T[j + 1], T[j])
                    s.cmask_xor(f[0], T[j], w)
                    s.cx_reg(T[j + 1], T[j])
                else:
                    s.cmask_xor(f[0], T[34], w)
                T_prev.append(w)
                tp_alloc.append(w)
        else:
            # T_prev[j] = T[j+1] for j=0..33, and 0 for j=34
            T_prev = T[1:] + [None]

        # Priority-find m_prev = val_z(T_prev) in 1..R_max (conditioned on en_b!)
        rem = s.new()
        s.cx(en_b, rem)
        oh = []
        nz_list = []
        for mv in range(1, R_max + 1):
            w_m = T_prev[mv - 1]
            if mv < R_max:
                nz_m = s.new()
                zero_test_n(s, w_m, nz_m)
                p_m = s.new()
                s.ccx(rem, nz_m, p_m)
                s.cx(p_m, rem)
                nz_list.append((mv, nz_m))
                oh.append(p_m)
            else:
                oh.append(rem)  # last one!

        # Build B_cur[1..R_max] = T_prev[m_prev + j] using oh[m_prev] (12-bit words!)
        # Note: we only need B_cur[j] for j = 1 .. R_max - 1 (for u <= R_max, i <= u-1 => i <= R_max-1!)
        # Wait: for u == m_prev, q[u] = C[u] ^ B_cur[u] ^ sum_{i=1}^{u-1} q[u-i]*B_cur[i], so we need B_cur[1..R_max]!
        B_cur = [s.alloc(12) for _ in range(R_max)]
        for mv in range(1, R_max + 1):
            p_m = oh[mv - 1]
            for j in range(1, R_max + 1):
                idx_tp = mv + j - 1  # 0-based index in T_prev for 1-based mv+j
                if idx_tp < 35 and T_prev[idx_tp] is not None:
                    s.cmask_xor(p_m, T_prev[idx_tp], B_cur[j - 1])

        # Compute q[1..R_max] via forward substitution:
        # q[u] = C[u] ^ B_cur[u] ^ sum_{i=1..u-1} q[u-i] * B_cur[i]
        Q = [s.alloc(12) for _ in range(R_max)]
        for u in range(1, R_max + 1):
            s.cx_reg(C[u - 1], Q[u - 1])
            s.cx_reg(B_cur[u - 1], Q[u - 1])
            for i in range(1, u):
                s.product(Q[u - i - 1], B_cur[i - 1], Q[u - 1])
            # Select Q[u] into alp when oh[u-1] == 1!
            s.cmask_xor(oh[u - 1], Q[u - 1], alp)

        # Uncompute Q[R_max..1] via 0-T HMR + CZ (each Q[u] is sum of degree<=2 terms in Q[1..u-1], B_cur, C)!
        for u in range(R_max, 0, -1):
            want = [a ^ c for a, c in zip(s.get(C[u - 1]), s.get(B_cur[u - 1]))]
            for i in range(1, u):
                prod = fields_mul(s.get(Q[u - i - 1]), s.get(B_cur[i - 1]))
                want = [a ^ p for a, p in zip(want, prod)]
            s.pay(s.hmr(Q[u - 1]), want)

        # Uncompute B_cur via 0-T HMR + CZ (each B_cur[j] = sum oh[mv-1] & T_prev[mv+j-1], deg 2!)
        for j in range(1, R_max + 1):
            want = [0] * 12
            for mv in range(1, R_max + 1):
                idx_tp = mv + j - 1
                if idx_tp < 35 and T_prev[idx_tp] is not None:
                    pm_v = s.v[oh[mv - 1]]
                    tp_v = s.get(T_prev[idx_tp])
                    want = [w ^ (pm_v & x) for w, x in zip(want, tp_v)]
            s.pay(s.hmr(B_cur[j - 1]), want)

        # Uncompute oh & nz_list in reverse!
        for idx_r in range(len(nz_list) - 1, -1, -1):
            mv, nz_m = nz_list[idx_r]
            p_m = oh[idx_r]
            s.cx(p_m, rem)
            s.pay(s.hmr([p_m]), [s.v[rem] & s.v[nz_m]])
            zero_test_n(s, T_prev[mv - 1], nz_m)
            s.release([nz_m])
        s.cx(en_b, rem)
        s.release([rem])

        if k == 69:
            for j in range(34, -1, -1):
                w = tp_alloc[j]
                if j < 34:
                    want_w = [u ^ (s.v[f[0]] & (u ^ v)) for u, v in zip(s.get(T[j + 1]), s.get(T[j]))]
                else:
                    want_w = [s.v[f[0]] & v for v in s.get(T[34])]
                s.pay(s.hmr(w), want_w)

        s.pay(s.hmr([en_b]), [(s.one ^ s.v[sw]) & (s.one ^ s.v[le_k])])
        cmp_le_const6(s, L, k // 2, le_k)
        s.release([le_k])


def brbm_step_forward(
    s: Sim, k: int, S: list[list[int]], C: list[list[int]], T: list[list[int]],
    b: list[int], binv: list[int], L: list[int], f: list[int],
    universal: bool = False, drop_hmr_tag: str = "",
):
    """Complete zero-garbage, 1-multiply HMR-CZ Freeze-at-35 BR-BM forward step U_k."""
    c_lim = min(k + 1, 35)
    d_lim = min(k, 35)

    # Step 1: Compute discrepancy d_k = S[k] ^ sum_{i=1..d_lim} C[i] * S[k-i]
    s.stage = "step1_discrepancy"
    d = s.alloc(12)
    s.cx_reg(S[k], d)
    for i in range(1, d_lim + 1):
        s.product(C[i - 1], S[k - i], d)

    # Step 2: Compute sw = (d != 0) & (L <= k//2), immediately uncomputing nz and le!
    s.stage = "step2_predicates"
    nz = s.new()
    zero_test_n(s, d, nz)
    le = s.new()
    cmp_le_const6(s, L, k // 2, le)
    sw = s.new()
    s.ccx(nz, le, sw)
    cmp_le_const6(s, L, k // 2, le)
    s.release([le])
    zero_test_n(s, d, nz)
    s.release([nz])

    # Step 3: alp = d * binv, alp_sw = sw & alp, alp_inv_sw = inv0(alp_sw)
    s.stage = "step3_alpha_inv"
    alp = s.alloc(12)
    s.product(d, binv, alp)
    alp_sw = s.alloc(12)
    s.cmask_xor(sw, alp, alp_sw)
    alp_inv_sw = s.alloc(12)
    s.cx_reg(alp_sw, alp_inv_sw)
    inv12_lift63(s, alp_inv_sw, alp_sw)

    # Step 4: Update b, erase d (1 mul12!), update binv (1 inv12 + 1 mul12!)
    s.stage = "step4_b_binv_erase_d"
    s.cswap(sw, b, d)  # sw=0: (b_old, d_k); sw=1: (d_k, b_old)
    # fac = (alp ^ alp_sw) ^ alp_inv_sw formed in-place temporarily on alp_inv_sw?
    # Keep alp_inv_sw intact by temporarily XORing (alp ^ alp_sw) into alp_inv_sw, multiplying, restoring!
    s.cx_reg(alp, alp_inv_sw)
    s.cx_reg(alp_sw, alp_inv_sw)
    s.product(b, alp_inv_sw, d)  # erases d to |0> on BOTH branches!
    s.cx_reg(alp_sw, alp_inv_sw)
    s.cx_reg(alp, alp_inv_sw)
    s.release(d)

    b_sw = s.alloc(12)
    s.cmask_xor(sw, b, b_sw)  # b_sw = sw ? d_k : 0
    d_inv = s.alloc(12)
    s.cx_reg(b_sw, d_inv)
    inv12_lift63(s, d_inv, b_sw)  # d_inv = sw ? d_k^-1 : 0
    s.cswap(sw, binv, d_inv)  # sw=1: binv=d_k^-1, d_inv=binv_old; sw=0: unchanged, d_inv=0
    s.product(alp_sw, binv, d_inv)  # erases d_inv to |0> on BOTH branches!
    s.release(d_inv)
    s.pay(s.hmr(b_sw), [s.v[sw] & v for v in s.get(b)])  # 0 T CZ!

    # Step 5.1: 1-multiply HMR-CZ in-place update of (C[1..c_lim], T[1..c_lim])!
    s.stage = "step5_poly_update"
    t = s.alloc(12)
    tmp = s.alloc(12)
    for i in range(c_lim):
        s.product(alp, T[i], t)  # 42 T
        s.cx_reg(t, C[i])  # C[i] = C_new[i]
        s.cswap(sw, T[i], tmp)  # sw=1: tmp=T_old[i], T[i]=0; sw=0: tmp=0, T[i]=T_old[i]
        s.cx_reg(t, C[i])  # temp C_old[i]
        s.cmask_xor(sw, C[i], T[i])  # sw=1: T[i]=C_old[i]
        s.cx_reg(t, C[i])  # restore C_new[i]
        # Erase t via 0-T HMR+CZ against (alp ^ alp_sw)*T[i] ^ sw*(C[i] ^ T[i])!
        alp_ns = [a ^ b_ for a, b_ in zip(s.get(alp), s.get(alp_sw))]
        want_t = [
            u ^ (s.v[sw] & (c_ ^ ti_))
            for u, c_, ti_ in zip(fields_mul(alp_ns, s.get(T[i])), s.get(C[i]), s.get(T[i]))
        ]
        if drop_hmr_tag == "fwd_t" and i == 0:
            want_t[0] ^= s.one
        s.pay(s.hmr(t), want_t)
        # Erase tmp via 0-T HMR+CZ against alp_inv_sw * (C[i] ^ T[i])!
        diff_ct = [c_ ^ ti_ for c_, ti_ in zip(s.get(C[i]), s.get(T[i]))]
        want_tmp = fields_mul(s.get(alp_inv_sw), diff_ct)
        if drop_hmr_tag == "fwd_tmp" and i == 0:
            want_tmp[0] ^= s.one
        s.pay(s.hmr(tmp), want_tmp)
        if i + 1 < c_lim:
            t = s.alloc(12)
            tmp = s.alloc(12)

    # Step 5.2: Single shift-by-1 of T[1..35] + Freeze-at-35 counter f!
    s.stage = "step5_shift_freeze"
    f_is0 = s.new()
    eq_const_n(s, f, 0, f_is0)
    t35_nz = s.new()
    zero_test_n(s, T[34], t35_nz)
    do_shift = s.new()
    s.x(t35_nz)
    s.ccx(f_is0, t35_nz, do_shift)
    s.x(t35_nz)
    zero_test_n(s, T[34], t35_nz)
    s.release([t35_nz])
    eq_const_n(s, f, 0, f_is0)
    s.release([f_is0])

    # Controlled on do_shift: shift T[0..shift_lim-1] right by 1!
    # Note: after step k, T_new has deg <= min(k+1, 35) = c_lim (so indices >= c_lim are guaranteed 0!)
    shift_hi = min(k + 1, 35)
    for idx_s in range(shift_hi - 1, 0, -1):
        s.cswap(do_shift, T[idx_s], T[idx_s - 1])
    s.cx(sw, T[0][0])  # T[1][0] ^= sw (0 T!)
    s.x(do_shift)
    inc6_ctrl(s, do_shift, f)
    s.x(do_shift)
    # Uncompute do_shift == (f_new == 0)!
    eq_const_n(s, f, 0, do_shift)
    s.release([do_shift])

    # Step 6: Update L, erase alp_inv_sw, alp_sw, alp (branch recovery!), sw!
    s.stage = "step6_branch_uncompute"
    sub_from_const6_ctrl(s, sw, L, k + 1)
    uncompute_inv12_68(s, alp_sw, alp_inv_sw)
    s.release(alp_inv_sw)
    s.pay(s.hmr(alp_sw), [s.v[sw] & v for v in s.get(alp)])  # 0 T CZ!

    if universal:
        _recover_alp_universal(s, k, C, T, b, L, f, sw, alp)
    else:
        _recover_alp_mcap2(s, k, C, T, b, L, f, sw, alp)
    s.release(alp)

    # Erase sw == (f == 0) & T[1][0]!
    f0_end = s.new()
    eq_const_n(s, f, 0, f0_end)
    s.ccx(f0_end, T[0][0], sw)
    eq_const_n(s, f, 0, f0_end)
    s.release([f0_end, sw])


def brbm_step_reverse(
    s: Sim, k: int, S: list[list[int]], C: list[list[int]], T: list[list[int]],
    b: list[int], binv: list[int], L: list[int], f: list[int],
    universal: bool = False, drop_hmr_tag: str = "",
):
    """Independently implemented zero-garbage Freeze-at-35 BR-BM reverse step U_k^-1.
    Recovers sw, do_shift, alp, d_k, b_k, binv_k, C_k, T_k, L_k, f_k purely from
    the output state at step k+1 (and uncomputes d_k against read-only S).
    """
    c_lim = min(k + 1, 35)
    d_lim = min(k, 35)

    # R1: Recover do_shift = (f == 0) and sw = do_shift & T[1][0]
    s.stage = "rev1_recover_sw"
    do_shift = s.new()
    eq_const_n(s, f, 0, do_shift)
    sw = s.new()
    s.ccx(do_shift, T[0][0], sw)

    # R2: Recover alp purely from (C, T, b, L, f, sw) BEFORE unshifting T!
    s.stage = "rev2_recover_alp"
    alp = s.alloc(12)
    if universal:
        _recover_alp_universal(s, k, C, T, b, L, f, sw, alp)
    else:
        _recover_alp_mcap2(s, k, C, T, b, L, f, sw, alp)

    # R3: Restore L, f, un-shift T, and uncompute do_shift!
    s.stage = "rev3_unshift_restore_Lf"
    sub_from_const6_ctrl(s, sw, L, k + 1)
    s.x(do_shift)
    dec6_ctrl(s, do_shift, f)
    s.x(do_shift)
    s.cx(sw, T[0][0])
    shift_hi = min(k + 1, 35)
    for idx_s in range(1, shift_hi):
        s.cswap(do_shift, T[idx_s - 1], T[idx_s])
    # Uncompute do_shift == (f_old == 0) & (T_after51[35] == 0)!
    f_is0 = s.new()
    eq_const_n(s, f, 0, f_is0)
    t35_nz = s.new()
    zero_test_n(s, T[34], t35_nz)
    s.x(t35_nz)
    s.ccx(f_is0, t35_nz, do_shift)
    s.x(t35_nz)
    zero_test_n(s, T[34], t35_nz)
    s.release([t35_nz])
    eq_const_n(s, f, 0, f_is0)
    s.release([f_is0, do_shift])

    # R4: Compute alp_sw = sw & alp and alp_inv_sw = inv0(alp_sw)
    s.stage = "rev4_alpha_inv"
    alp_sw = s.alloc(12)
    s.cmask_xor(sw, alp, alp_sw)
    alp_inv_sw = s.alloc(12)
    s.cx_reg(alp_sw, alp_inv_sw)
    inv12_lift63(s, alp_inv_sw, alp_sw)

    # R5: 1-multiply HMR-CZ reverse update of (C[1..c_lim], T[1..c_lim])!
    s.stage = "rev5_poly_restore"
    # Form fac = (alp ^ alp_sw) ^ alp_inv_sw temporarily in alp_inv_sw during product!
    vec = s.alloc(12)
    p = s.alloc(12)
    for i in range(c_lim):
        s.cx_reg(T[i], vec)
        s.cmask_xor(sw, C[i], vec)  # vec = T[i] ^ (sw & C[i])
        s.cx_reg(alp, alp_inv_sw)
        s.cx_reg(alp_sw, alp_inv_sw)
        s.product(alp_inv_sw, vec, p)  # 42 T (ONE mul12!)
        s.cx_reg(alp_sw, alp_inv_sw)
        s.cx_reg(alp, alp_inv_sw)
        s.cswap(sw, C[i], T[i])
        s.cswap(sw, T[i], p)
        s.x(sw)
        s.cmask_xor(sw, p, C[i])  # C[i] ^= (~sw) & p
        s.x(sw)
        # Erase p via 0-T HMR+CZ against alp * T[i] ^ sw * C[i]!
        want_p = [
            u ^ (s.v[sw] & c_)
            for u, c_ in zip(fields_mul(s.get(alp), s.get(T[i])), s.get(C[i]))
        ]
        if drop_hmr_tag == "rev_p" and i == 0:
            want_p[0] ^= s.one
        s.pay(s.hmr(p), want_p)
        # Erase vec via 0-T HMR+CZ against ((~sw) ? 1 : alp) * T[i] = (~sw)*T[i] ^ alp_sw*T[i]!
        want_vec = [
            ((s.one ^ s.v[sw]) & ti_) ^ u
            for ti_, u in zip(s.get(T[i]), fields_mul(s.get(alp_sw), s.get(T[i])))
        ]
        if drop_hmr_tag == "rev_vec" and i == 0:
            want_vec[0] ^= s.one
        s.pay(s.hmr(vec), want_vec)
        if i + 1 < c_lim:
            vec = s.alloc(12)
            p = s.alloc(12)

    # R6: Restore binv, b, and recover d!
    s.stage = "rev6_restore_b_binv_d"
    d_inv = s.alloc(12)
    s.product(alp_sw, binv, d_inv)  # sw=1: binv_old; sw=0: 0
    s.cswap(sw, binv, d_inv)  # sw=1: binv=binv_old, d_inv=d_k^-1
    b_sw = s.alloc(12)
    s.cmask_xor(sw, b, b_sw)  # sw=1: d_k; sw=0: 0
    uncompute_inv12_68(s, b_sw, d_inv)  # erases d_inv!
    s.release(d_inv)
    s.pay(s.hmr(b_sw), [s.v[sw] & v for v in s.get(b)])

    d = s.alloc(12)
    s.cx_reg(alp, alp_inv_sw)
    s.cx_reg(alp_sw, alp_inv_sw)
    s.product(b, alp_inv_sw, d)  # sw=0: d_k; sw=1: b_old
    s.cx_reg(alp_sw, alp_inv_sw)
    s.cx_reg(alp, alp_inv_sw)
    s.cswap(sw, b, d)  # restores b=b_old AND d=d_k on BOTH branches!

    # R7: Uncompute alp_inv_sw, alp_sw, alp, sw, d!
    s.stage = "rev7_uncompute_d"
    uncompute_inv12_68(s, alp_sw, alp_inv_sw)
    s.release(alp_inv_sw)
    s.pay(s.hmr(alp_sw), [s.v[sw] & v for v in s.get(alp)])
    s.product(d, binv, alp)
    s.release(alp)

    nz = s.new()
    zero_test_n(s, d, nz)
    le = s.new()
    cmp_le_const6(s, L, k // 2, le)
    s.ccx(nz, le, sw)
    cmp_le_const6(s, L, k // 2, le)
    s.release([le])
    zero_test_n(s, d, nz)
    s.release([nz, sw])

    s.cx_reg(S[k], d)
    for i in range(1, d_lim + 1):
        s.product(C[i - 1], S[k - i], d)
    s.release(d)


def analytical_step_cost_mcap2(k: int) -> tuple[int, int]:
    """Exact gate-for-gate analytical (fwd_T, rev_T) of brbm_step_forward /
    brbm_step_reverse with M_cap=2, G_cap=4 for any k in 0..69!
    """
    c_lim = min(k + 1, 35)
    d_lim = min(k, 35)
    le_cost = cmp_le_const6_cost(k // 2)
    subL_cost = add_const6_ctrl_cost((k + 2) & 63)

    # _recover_alp_mcap2 exact Toffoli count:
    rec = 0
    if k <= 34:
        rec += 5 + 1 + 12 + 5  # eq_const(L,k+1) + ccx + cmask(b) + eq_const uncompute
    g_hi = min(k, 4)
    if g_hi >= 2:
        n_mid = g_hi - 2  # indices 2 .. g_hi-1
        rec += n_mid * (11 + 1 + 12 + 11) + 12
    if k >= 1:
        rec += le_cost + 1 + le_cost
        if k == 69:
            rec += 1 + 3 * 12  # tp1_0 + tp2,3,4
        if k >= 3:
            rec += 1 + 12 + 42 + 12  # en_m1 + m1_mask + q2_mul + m2_mask
        else:
            rec += 12  # only m1_mask

    # Forward step breakdown:
    s1 = 42 * d_lim
    s2 = 11 + le_cost + 1 + le_cost + 11
    s3 = 42 + 12 + 63
    s4 = 12 + 42 + 12 + 63 + 12 + 42
    s5_poly = c_lim * (42 + 12 + 12)
    s5_shift = (5 + 11 + 1 + 11 + 5) + (c_lim - 1) * 12 + 5 + 5
    s6 = subL_cost + 68 + rec + (5 + 1 + 5)
    fwd = s1 + s2 + s3 + s4 + s5_poly + s5_shift + s6

    # Reverse step breakdown:
    r1 = 5 + 1
    r2 = rec
    r3 = subL_cost + 5 + (c_lim - 1) * 12 + (5 + 11 + 1 + 11 + 5)
    r4 = 12 + 63
    r5_poly = c_lim * (12 + 42 + 12 + 12 + 12)  # 90 T/word (1 mul12!)
    r6 = 42 + 12 + 12 + 68 + 42 + 12
    r7 = 68 + 42 + (11 + le_cost + 1 + le_cost + 11) + 42 * d_lim
    rev = r1 + r2 + r3 + r4 + r5_poly + r6 + r7
    return fwd, rev


def analytical_step_cost_universal(k: int) -> tuple[int, int]:
    """Exact gate-for-gate analytical (fwd_T, rev_T) of universal Freeze-at-35 BR-BM step."""
    c_lim = min(k + 1, 35)
    d_lim = min(k, 35)
    le_cost = cmp_le_const6_cost(k // 2)
    subL_cost = add_const6_ctrl_cost((k + 2) & 63)

    rec = 0
    if k <= 34:
        rec += 5 + 1 + 12 + 5
    g_hi = min(k, 35)
    if g_hi >= 2:
        n_mid = g_hi - 2
        rec += n_mid * (11 + 1 + 12 + 11) + 12
    if k >= 1:
        R_max = (k + 1) // 2
        rec += le_cost + 1 + le_cost
        if k == 69:
            rec += 35 * 12
        # Priority find m_prev in 1..R_max:
        rec += (R_max - 1) * (11 + 1 + 11)
        # Build B_cur[1..R_max]:
        b_pairs = sum(
            1 for mv in range(1, R_max + 1) for j in range(1, R_max + 1)
            if (mv + j - 1) < (35 if k == 69 else 34)
        )
        rec += b_pairs * 12
        # Forward substitution Q[1..R_max] + select:
        rec += (R_max * (R_max - 1) // 2) * 42 + R_max * 12

    s1 = 42 * d_lim
    s2 = 11 + le_cost + 1 + le_cost + 11
    s3 = 42 + 12 + 63
    s4 = 12 + 42 + 12 + 63 + 12 + 42
    s5_poly = c_lim * 66
    s5_shift = (5 + 11 + 1 + 11 + 5) + (c_lim - 1) * 12 + 5 + 5
    s6 = subL_cost + 68 + rec + (5 + 1 + 5)
    fwd = s1 + s2 + s3 + s4 + s5_poly + s5_shift + s6

    r1 = 5 + 1
    r2 = rec
    r3 = subL_cost + 5 + (c_lim - 1) * 12 + (5 + 11 + 1 + 11 + 5)
    r4 = 12 + 63
    r5_poly = c_lim * 90
    r6 = 42 + 12 + 12 + 68 + 42 + 12
    r7 = 68 + 42 + (11 + le_cost + 1 + le_cost + 11) + 42 * d_lim
    rev = r1 + r2 + r3 + r4 + r5_poly + r6 + r7
    return fwd, rev


def run_sim_step_batch(
    S_blk: np.ndarray, snap: dict, k: int, universal: bool = False,
    budget: int = 2100, drop_hmr_tag: str = "",
):
    """Run bit-plane gate simulation of brbm_step_forward -> external phase probe ->
    brbm_step_reverse on S_blk (70, B) and snapshot snap at step k.
    Verifies exact output bit-planes, exact phase probe, exact restoration of ALL 1,716
    input qubits, zero open HMR obligations, and returns measured (fwd_T, rev_T, peak_Q,
    hmr_bits, hmr_pairs).
    """
    Bsz = S_blk.shape[1]
    in_S = S_blk.T.astype(U16)            # (B, 70)
    in_C = snap["in_C"].T.astype(U16)     # (B, 35)
    in_T = snap["in_T"].T.astype(U16)     # (B, 35)
    in_b = snap["in_b"].astype(U16)[:, None]
    in_binv = INV[snap["in_b"]].astype(U16)[:, None]
    in_L = snap["in_L"].astype(U16)
    in_f = snap["in_f"].astype(U16)

    planes = (
        pack_planes_12(in_S)
        + pack_planes_12(in_C)
        + pack_planes_12(in_T)
        + pack_planes_12(in_b)
        + pack_planes_12(in_binv)
        + pack_planes_bits(in_L, 6)
        + pack_planes_bits(in_f, 6)
    )
    assert len(planes) == 1716
    init_copy = list(planes)

    s = Sim(planes, Bsz, budget)
    S_w = [list(range(12 * i, 12 * (i + 1))) for i in range(70)]
    off = 840
    C_w = [list(range(off + 12 * i, off + 12 * (i + 1))) for i in range(35)]
    off += 420
    T_w = [list(range(off + 12 * i, off + 12 * (i + 1))) for i in range(35)]
    off += 420
    b_w = list(range(off, off + 12)); off += 12
    binv_w = list(range(off, off + 12)); off += 12
    L_w = list(range(off, off + 6)); off += 6
    f_w = list(range(off, off + 6)); off += 6
    assert off == 1716

    brbm_step_forward(s, k, S_w, C_w, T_w, b_w, binv_w, L_w, f_w, universal=universal, drop_hmr_tag=drop_hmr_tag)
    fwd_T = s.T
    fwd_peak = s.peak
    assert s.open == 0 and s.live == 1716

    # Verify exact output state bit-planes & apply external nonlinear phase probe!
    exp_out_planes = (
        pack_planes_12(in_S)
        + pack_planes_12(snap["out_C"].T.astype(U16))
        + pack_planes_12(snap["out_T"].T.astype(U16))
        + pack_planes_12(snap["out_b"].astype(U16)[:, None])
        + pack_planes_12(INV[snap["out_b"]].astype(U16)[:, None])
        + pack_planes_bits(snap["out_L"].astype(U16), 6)
        + pack_planes_bits(snap["out_f"].astype(U16), 6)
    )
    assert s.get(list(range(1716))) == exp_out_planes, f"forward output mismatch at k={k}"

    # External nonlinear CZ phase probe across output registers (840..1715)
    out_wires = list(range(840, 1716))
    probe_ph = 0
    for j in range(0, len(out_wires), 7):
        probe_ph ^= s.v[out_wires[j]] & s.v[out_wires[(j + 131) % len(out_wires)]]
    ref_ph = red(
        exp_out_planes[840 + j] & exp_out_planes[840 + ((j + 131) % len(out_wires))]
        for j in range(0, len(out_wires), 7)
    )
    assert probe_ph == ref_ph

    # Independent reverse step U_k^-1!
    t_before_rev = s.T
    brbm_step_reverse(s, k, S_w, C_w, T_w, b_w, binv_w, L_w, f_w, universal=universal, drop_hmr_tag=drop_hmr_tag)
    rev_T = s.T - t_before_rev
    assert s.open == 0 and s.live == 1716
    assert s.get(list(range(1716))) == init_copy, f"reverse restoration mismatch at k={k}"

    return dict(
        k=k,
        lanes=Bsz,
        universal=universal,
        fwd_T=fwd_T,
        rev_T=rev_T,
        total_T=fwd_T + rev_T,
        fwd_peak_Q=fwd_peak,
        peak_Q=s.peak,
        hmr_bits=s.H,
        hmr_pairs=s.pairs,
    )


# =============================================================================
# 7. Exhaustive Primitive Verification + Ambiguity Theorems + Bridge Loader
# =============================================================================
def verify_primitives_exhaustive():
    # 1. inv12_lift63 + uncompute_inv12_68 on ALL 4,096 elements of GF(4096) (incl. 0)
    vals = np.arange(4096, dtype=U16)[:, None]
    pl = pack_planes_12(vals) + [0] * 12
    s = Sim(pl, 4096, 48)
    x_w = list(range(12))
    y_w = list(range(12, 24))
    s.cx_reg(x_w, y_w)
    inv12_lift63(s, y_w, x_w)
    t_inv = s.T
    p_inv = s.peak
    assert t_inv == 63 and s.open == 0
    # Verify exact inverse values on all 4,096 elements
    y_pl = s.get(y_w)
    for v in range(4096):
        got = sum((((y_pl[j] >> v) & 1) << j) for j in range(12))
        assert got == INV_L[v]
    # Uncompute y back to |0> using uncompute_inv12_68!
    t0 = s.T
    uncompute_inv12_68(s, x_w, y_w)
    t_unc = s.T - t0
    assert t_unc == 68 and s.open == 0 and s.get(y_w) == [0] * 12 and s.get(x_w) == pack_planes_12(vals)
    # Negative control on uncompute_inv12_68
    s_neg = Sim(pl, 4096, 48)
    s_neg.cx_reg(x_w, y_w)
    inv12_lift63(s_neg, y_w, x_w)
    caught_unc = False
    try:
        uncompute_inv12_68(s_neg, x_w, y_w, corrupt=True)
    except AssertionError:
        caught_unc = True
    assert caught_unc

    # 2. zero_test_12 on all 4,096 elements
    s_z = Sim(pack_planes_12(vals) + [0], 4096, 25)
    zero_test_n(s_z, list(range(12)), 12)
    assert s_z.T == 11 and s_z.open == 0 and s_z.v[12] == ((1 << 4096) - 2)

    # 3. cmp_le_const6 on all 64 inputs x all 36 constants c=0..35
    x64 = np.arange(64, dtype=U16)
    max_le_T = 0
    for c in range(36):
        sc = Sim(pack_planes_bits(x64, 6) + [0], 64, 14)
        cmp_le_const6(sc, list(range(6)), c, 6)
        assert sc.open == 0 and sc.T == cmp_le_const6_cost(c)
        max_le_T = max(max_le_T, sc.T)
        want = sum((1 << v) for v in range(64) if v <= c)
        assert sc.v[6] == want

    # 4. sub_from_const6_ctrl & inc6_ctrl/dec6_ctrl on all 128 (ctrl, val) pairs
    xs = np.array([v for _ in range(2) for v in range(64)], dtype=U16)
    cs = np.array([c for c in range(2) for _ in range(64)], dtype=U16)
    for K in (1, 2, 14, 35, 36, 69, 70):
        sa = Sim(pack_planes_bits(xs, 6) + pack_planes_bits(cs, 1), 128, 16)
        sub_from_const6_ctrl(sa, 6, list(range(6)), K)
        assert sa.open == 0
        out_p = sa.get(list(range(6)))
        for idx in range(128):
            got = sum((((out_p[j] >> idx) & 1) << j) for j in range(6))
            want = ((K - int(xs[idx])) & 63) if cs[idx] else int(xs[idx])
            assert got == want
    # inc6_ctrl followed by dec6_ctrl
    si = Sim(pack_planes_bits(xs, 6) + pack_planes_bits(cs, 1), 128, 16)
    inc6_ctrl(si, 6, list(range(6)))
    assert si.T == 5 and si.open == 0
    dec6_ctrl(si, 6, list(range(6)))
    assert si.T == 10 and si.open == 0 and si.get(list(range(6))) == pack_planes_bits(xs, 6)

    return dict(
        inv12_lift63_T=t_inv,
        inv12_lift63_peak_Q=p_inv,
        uncompute_inv12_68_T=t_unc,
        uncompute_inv12_68_peak_Q=s.peak,
        uncompute_inv12_68_neg_control_caught=caught_unc,
        zero_test_12_T=11,
        cmp_le_const6_max_T=max_le_T,
        inc6_ctrl_T=5,
        dec6_ctrl_T=5,
        exhaustive_GF4096_checked=4096,
    )


def verify_ambiguity_theorems():
    # A. Minimum N=5 collision of (C, T_tilde) without L
    S_A = [0, 0, 1, 0, 1]
    S_B = [1, 0, 1, 0, 1]
    CA, BA, bA, LA, mA = bm_forward_scalar(S_A)
    CB, BB, bB, LB, mB = bm_forward_scalar(S_B)
    assert CA == CB and BA == BB and bA == bB and mA == mB and LA == 3 and LB == 2
    assert bm_reverse_all_scalar(CA, BA, bA, LA, mA) == S_A
    assert bm_reverse_all_scalar(CB, BB, bB, LB, mB) == S_B

    # B. Exhaustive GF(2) collision scan for N=1..5 without L
    gf2_no_col = {}
    for n_len in (1, 2, 3, 4, 5):
        seen = {}
        cols = 0
        for mask in range(1 << n_len):
            s = [(mask >> i) & 1 for i in range(n_len)]
            Cs, Bs, bs, Ls, ms = bm_forward_scalar(s)
            key = (tuple(Cs), tuple(Bs), bs, ms)
            if key in seen:
                cols += 1
            else:
                seen[key] = Ls
        gf2_no_col[str(n_len)] = cols
    assert all(gf2_no_col[str(n)] == 0 for n in (1, 2, 3, 4)) and gf2_no_col["5"] == 2

    # C. N=70 collision without L: valid weight-2 RS syndrome vs L=3 degree-drop sequence
    x1, x2 = 1, 2
    alpha, beta = x1 ^ x2, smul(x1, x2)
    e2 = sdiv(sinv(beta), x2 ^ smul(x2, x2))
    e1 = smul(e2, smul(x2, x2))
    S_rs2 = moments_vec([x1, x2], [e1, e2])
    S_dd3 = [0, 0, 1, alpha, beta ^ smul(alpha, alpha)] + [0] * 65
    for k in range(5, 70):
        S_dd3[k] = smul(alpha, S_dd3[k - 1]) ^ smul(beta, S_dd3[k - 2])
    C1, B1, b1, L1, m1 = bm_forward_scalar(S_rs2)
    C2, B2, b2, L2, m2 = bm_forward_scalar(S_dd3)
    assert C1 == C2 and B1 == B2 and b1 == b2 and m1 == m2 and L1 == 2 and L2 == 3
    assert bm_reverse_all_scalar(C1, B1, b1, L1, m1) == S_rs2
    assert bm_reverse_all_scalar(C2, B2, b2, L2, m2) == S_dd3

    # D. Exact minimum N=4 collision without shift m (plus exhaustive GF(2) check N=1..4)
    gf2_no_m_col = {}
    for n_len in (1, 2, 3, 4):
        seen = {}
        cols = 0
        for mask in range(1 << n_len):
            s = [(mask >> i) & 1 for i in range(n_len)]
            Cs, Bs, bs, Ls, ms = bm_forward_scalar(s)
            key = (tuple(Cs), tuple(Bs), bs, Ls)
            if key in seen:
                cols += 1
            else:
                seen[key] = ms
        gf2_no_m_col[str(n_len)] = cols
    assert all(gf2_no_m_col[str(n)] == 0 for n in (1, 2, 3)) and gf2_no_m_col["4"] > 0

    S_mA = [0, 1, 0, 1]
    S_mB = [1, 0, 1, 0]
    CmA, BmA, bmA, LmA, mmA = bm_forward_scalar(S_mA)
    CmB, BmB, bmB, LmB, mmB = bm_forward_scalar(S_mB)
    assert CmA == CmB and BmA == BmB and bmA == bmB and LmA == LmB == 2 and mmA == 3 and mmB == 2
    assert bm_reverse_all_scalar(CmA, BmA, bmA, LmA, mmA) == S_mA
    assert bm_reverse_all_scalar(CmB, BmB, bmB, LmB, mmB) == S_mB

    # E. Theorem 2: Exact 35-way collision of genuine weight-35 RS syndromes without m
    roots35 = list(range(1, 36))
    C35 = [1]
    for x in roots35:
        nxt = [0] * (len(C35) + 1)
        for i, c in enumerate(C35):
            nxt[i] ^= c
            nxt[i + 1] ^= smul(c, x)
        C35 = nxt
    Cp35 = [C35[i] if (i & 1) else 0 for i in range(1, 36)]

    def eval_poly(poly, z):
        acc = 0
        for c in reversed(poly):
            acc = smul(acc, z) ^ c
        return acc

    col35_m_vals = []
    col35_f_vals = []
    ref_state = None
    col35_S = []
    for r in range(35):
        amps = [sdiv(power(sinv(x), 34 + r), eval_poly(Cp35, sinv(x))) for x in roots35]
        assert all(a != 0 for a in amps)
        S_r = moments_vec(roots35, amps)
        assert all(S_r[j] == 0 for j in range(r, 34 + r)) and S_r[34 + r] == 1
        Cr, Br, br, Lr, mr = bm_forward_scalar(S_r)
        assert Lr == 35 and br == 1 and mr == 36 - r and Cr[:36] == C35 and Br[0] == 1 and not any(Br[1:])
        state_wo_m = (tuple(Cr[:36]), tuple(Br[:36]), br, Lr)
        if ref_state is None:
            ref_state = state_wo_m
        else:
            assert state_wo_m == ref_state
        assert bm_reverse_all_scalar(Cr, Br, br, Lr, mr) == S_r
        col35_m_vals.append(mr)
        col35_S.append(S_r)
    # Also verify all 35 pass Freeze-at-35 Shifted-T BM forward & reverse cleanly!
    S35_arr = np.array(col35_S, dtype=I32).T  # (70, 35)
    _, T35, _, L35, f35, _, _ = freeze35_batch_verify(S35_arr)
    assert (L35 == 35).all()
    # In Freeze-at-35, r=0 has T=z^35, f=1; r=1 has T=z^35, f=0; r=2..34 have T=z^(36-r), f=0 -> all 35 distinct!
    keys35 = set((tuple(T35[1:36, i].tolist()), int(f35[i])) for i in range(35))
    assert len(keys35) == 35
    col35_f_vals = [int(x) for x in f35]

    return dict(
        gf2_exhaustive_collisions_without_L=gf2_no_col,
        gf2_exhaustive_collisions_without_m=gf2_no_m_col,
        min_N_collision_without_L=dict(N=5, S_A=S_A, S_B=S_B, L_A=LA, L_B=LB, m=mA),
        min_N_collision_without_m=dict(N=4, S_A=S_mA, S_B=S_mB, L=LmA, m_A=mmA, m_B=mmB),
        rs2_vs_degdrop3_N70_collision=dict(
            N=70, roots=[x1, x2], amps=[e1, e2], L_rs=L1, L_degdrop=L2, m=m1,
            identical_C_B_b_m=True,
        ),
        theorem2_35way_w35_RS_collision_without_m=dict(
            distinct_valid_w35_syndromes=35,
            roots_count=35,
            identical_C_B_b_L=True,
            m_values_range=[min(col35_m_vals), max(col35_m_vals)],
            freeze35_distinct_states=len(keys35),
            freeze35_f_range=[min(col35_f_vals), max(col35_f_vals)],
            info_theoretic_tag_bits_lower_bound=6,
        ),
    )


def load_bridge_module():
    assert sha_bytes(BRIDGE_PATH.read_bytes()) == BRIDGE_SHA256
    spec = importlib.util.spec_from_file_location("neon_bridge_mod", str(BRIDGE_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def poly_divides_vec(C_bm: np.ndarray, L_bm: np.ndarray, D_76: np.ndarray) -> int:
    Bsz = D_76.shape[1]
    fails = 0
    for j in range(Bsz):
        L = int(L_bm[j])
        if L == 0:
            continue
        A = [int(C_bm[L - i, j]) for i in range(L + 1)]
        assert A[L] == 1
        rem = [int(D_76[i, j]) for i in range(36)]
        for deg in range(35, L - 1, -1):
            c = rem[deg]
            if c:
                for t in range(L + 1):
                    if A[t]:
                        rem[deg - L + t] ^= smul(c, A[t])
        if any(rem[:L]):
            fails += 1
    return fails


# =============================================================================
# 8. Complete Width/T Lifecycle & Conventional Sequence Comparison
# =============================================================================
def build_lifecycle_and_bounds(mcap2_cal: dict, univ_cal: dict, intake: dict):
    R0 = intake["VERIFIED"]["R0"]
    c76_Q = intake["CERTIFIED_from_archive"]["Q"]
    c76_T = intake["CERTIFIED_from_archive"]["charged_T"]
    c76_score_B = intake["CERTIFIED_from_archive"]["mean_score"] / 1e9
    s3_chien_76 = (
        intake["VERIFIED"]["stages_static"]["converter"]
        + intake["VERIFIED"]["stages_static"]["converter_return"]
        + intake["VERIFIED"]["stages_static"]["chien"]
    )
    chien_only_76 = 43965.04040690104

    # Sum exact gate-calibrated per-step analytical formulas across k = 0..69!
    m2_fwd_sum = sum(analytical_step_cost_mcap2(k)[0] for k in range(70))
    m2_rev_sum = sum(analytical_step_cost_mcap2(k)[1] for k in range(70))
    m2_tot_sum = m2_fwd_sum + m2_rev_sum

    uv_fwd_sum = sum(analytical_step_cost_universal(k)[0] for k in range(70))
    uv_rev_sum = sum(analytical_step_cost_universal(k)[1] for k in range(70))
    uv_tot_sum = uv_fwd_sum + uv_rev_sum

    # Exact sub-component totals of Freeze-at-35 BR-BM (M_cap=2):
    dot_mul12_1dir = sum(min(k, 35) for k in range(70))  # 1820
    poly_mul12_1dir = sum(min(k + 1, 35) for k in range(70))  # 1855
    dot_T_both = 2 * dot_mul12_1dir * 42  # 152,880 T (at 42 T/mul12)
    dot_T_both_lb33 = 2 * dot_mul12_1dir * 33  # 120,120 T (at source76/SERVICE_BOUND 33 T/mul12 lower bound!)

    # Unconditional Griesmer coding lower bound for single-layer fused m-term inner product
    # over GF(4096): each nonzero 12-bit mask has polar rank 24*m => min weight d >= 12*m, k=12!
    def griesmer(k_dim: int, d_min: int) -> int:
        return sum((d_min + (1 << j) - 1) // (1 << j) for j in range(k_dim))

    dot_T_griesmer_1dir = sum(griesmer(12, 12 * min(k, 35)) for k in range(1, 70))
    dot_T_griesmer_both = 2 * dot_T_griesmer_1dir
    univ_q_mul12_1dir = sum(((k + 1) // 2) * (((k + 1) // 2) - 1) // 2 for k in range(1, 70))

    # Hybrid universal option: M_cap=2 live-state + 33-word jump-excess stack (for m_prev >= 3 in Subcase 2b)
    # Max entries pushed across all 70 steps = sum max(Delta_r - 2, 0) <= 33 words (396 Q + 6 Q sp = 402 Q)!
    hybrid_stack_Q = mcap2_cal["max_peak_Q"] + 33 * 12 + 6
    hybrid_stack_extra_T_both = 2 * 70 * (33 * 12 + 30)  # conditional push/pop on 33-word stack
    hybrid_stack_T_both = m2_tot_sum + hybrid_stack_extra_T_both

    # Conventional comparisons (exact same gate rates: mul12=42, inv12=63/68, cswap=12, zt12=11):
    # 1. Conventional History-Tape Normalized BM:
    #    Eliminates _recover_alp & alp_inv_sw (~18k/dir), BUT must store per-step history:
    #    - sw_k (70 Q) + scalar d_k or b_old (70*12 = 840 Q) + shift/freeze/old_m (35*6 = 210 Q to 70*6 = 420 Q)
    #    Minimum history tape >= 910 Q (sw + d_k only) to 1,120..1,330 Q (complete).
    #    Forward T saves rec_alp + inv_alp_sw + 1/2 step4 (~260 T/step -> ~18k/dir),
    #    total ~485k T both ways at Q >= 2,680..3,050 Q!
    conv_hist_Q_min = 1716 + 910 + 55  # 2,681 Q (lower-bound sw+d tape only)
    conv_hist_Q_full = 1716 + 1120 + 55  # 2,891 Q (complete sw+scalar+m_old tape)
    conv_hist_T_est = m2_tot_sum - 70 * (63 + 68 + 180) * 2  # generous lower bound (~483k T)

    # 2. Conventional Inversionless BM (iBM-2 branchless):
    #    Avoids forward inv12 (70*63=4,410 T), adds +24 Q (C0, T0) + extra poly_mul12_1dir*42 = +77,910 T/dir
    #    for scaling C by b, plus reverse inversions of b and B0!
    ibm_extra_mul_both = 2 * poly_mul12_1dir * 42  # +155,820 T!
    ibm_Q_br = mcap2_cal["max_peak_Q"] + 24

    # 3. Reformulated BM / Polynomial Divsteps (RiBM):
    #    Peak live words at k=1: 69(g) + 68(f) + 1(C) + 1(b) = 139 words = 1,668 Q data floor!
    #    Residual update mul12: sum_{k=0}^{69} (69-k) = 2,415 mul12/dir vs 1,820 dot-product (+595 mul12 = +24,990 T/dir),
    #    AND drops f[69-k] on non-swap steps (non-local reverse)!
    ribm_res_mul12_1dir = sum(69 - k for k in range(70))  # 2,415

    # 4. Sliding-Window In-Place BM (attempting to drop old S):
    #    At k=68, L=34: C(35) + B(34) + S[34..69](36) = 105 words = 1,260 Q data floor (+b,binv,L,f,scratch -> >=1,350 Q)
    #    AND fails to erase S[k-L] whenever C_new[L] == 0 (non-trivial degree drop)!
    swin_data_Q = 105 * 12  # 1,260 Q

    # Score helper: Score_B = R0 * Q^2 * T / 1e9
    def score_B(Q: int, T: float) -> float:
        return round(R0 * Q * Q * T / 1e9, 3)

    def max_T_for_score(Q: int, target_B: float) -> float:
        return round(target_B * 1e9 / (R0 * Q * Q), 2)

    q_br_m2 = mcap2_cal["max_peak_Q"]
    q_br_uv = univ_cal["max_peak_Q"]

    return dict(
        certified_76=dict(
            Q=c76_Q,
            charged_T=c76_T,
            static_T=325796,
            official_score_B=round(c76_score_B, 9),
            R0=R0,
            s3_plus_chien_static_T=s3_chien_76,
            chien_only_charged_T=round(chien_only_76, 6),
        ),
        freeze35_brbm_mcap2_70step=dict(
            coverage="100% of Delta<=2 (102,400/102,400 weighted + 14/14 historical)",
            persistent_data_Q=1716,
            measured_peak_Q=q_br_m2,
            history_stack_Q=0,
            persistent_tag_bits_intermediate=12,
            persistent_tag_bits_at_k70_RS_domain=6,
            fwd_T_70steps=m2_fwd_sum,
            rev_T_70steps=m2_rev_sum,
            both_dirs_T_70steps=m2_tot_sum,
            dot_product_only_T_both=dot_T_both,
            score_B_bm_only=score_B(q_br_m2, m2_tot_sum),
            score_B_with_chien_only=score_B(q_br_m2, m2_tot_sum + chien_only_76),
            score_B_with_76_s3_chien=score_B(q_br_m2, m2_tot_sum + s3_chien_76),
        ),
        freeze35_brbm_universal_70step=dict(
            coverage="100% universal Delta<=35 (all 103,078 original shots + all w<=35)",
            persistent_data_Q=1716,
            measured_peak_Q=q_br_uv,
            history_stack_Q=0,
            univ_quotient_mul12_1dir=univ_q_mul12_1dir,
            fwd_T_70steps=uv_fwd_sum,
            rev_T_70steps=uv_rev_sum,
            both_dirs_T_70steps=uv_tot_sum,
            score_B_bm_only=score_B(q_br_uv, uv_tot_sum),
            score_B_with_chien_only=score_B(q_br_uv, uv_tot_sum + chien_only_76),
        ),
        freeze35_brbm_hybrid_stack_universal=dict(
            coverage="100% universal Delta<=35 (M_cap=2 live-state + 33-word jump-excess stack for m>=3)",
            stack_words=33,
            stack_Q=33 * 12 + 6,
            projected_peak_Q=hybrid_stack_Q,
            projected_both_dirs_T_70steps=hybrid_stack_T_both,
            score_B_bm_only=score_B(hybrid_stack_Q, hybrid_stack_T_both),
        ),
        conventional_comparisons=dict(
            history_tape_bm=dict(
                history_Q_range=[910, 1120],
                total_Q_range=[conv_hist_Q_min, conv_hist_Q_full],
                saved_Q_by_BRBM=[conv_hist_Q_min - q_br_m2, conv_hist_Q_full - q_br_m2],
                Q2_reduction_factor_by_BRBM=[
                    round((q_br_m2 / conv_hist_Q_min) ** 2, 4),
                    round((q_br_m2 / conv_hist_Q_full) ** 2, 4),
                ],
                generous_T_lower_bound_both=conv_hist_T_est,
                score_B_bm_only_min=score_B(conv_hist_Q_min, conv_hist_T_est),
            ),
            bennett_pebbling_bm=dict(
                checkpoints_log2_70=7,
                checkpoint_Q_each=864,
                total_Q_floor=1716 + 7 * 864,
                T_overhead_factor_min=3.0,
            ),
            inversionless_ibm2=dict(
                extra_poly_mul12_both=2 * poly_mul12_1dir,
                extra_T_from_b_scaling_both=ibm_extra_mul_both,
                fwd_inv_T_saved=70 * 63,
                net_T_penalty_min=ibm_extra_mul_both - 70 * 63,
                peak_Q_est=ibm_Q_br,
            ),
            ribm_poly_divsteps=dict(
                peak_live_words_at_k1=139,
                data_floor_Q=1668,
                residual_mul12_1dir=ribm_res_mul12_1dir,
                classic_dot_mul12_1dir=dot_mul12_1dir,
                extra_mul12_1dir=ribm_res_mul12_1dir - dot_mul12_1dir,
                extra_T_1dir=(ribm_res_mul12_1dir - dot_mul12_1dir) * 42,
                local_reversibility="BLOCKED_BY_DROPPED_f_TOP_WORD",
            ),
            sliding_window_inplace_bm=dict(
                peak_words_at_k68=105,
                data_floor_Q=swin_data_Q,
                Q2_ratio_vs_889=round((swin_data_Q / c76_Q) ** 2, 4),
                max_total_T_for_300B_at_1260Q=max_T_for_score(swin_data_Q, 300.0),
                degree_drop_obstruction="Dividing by C[L] fails whenever C[L]==0 on non-swap step",
            ),
        ),
        sharp_width_T_barriers=dict(
            readonly_S_data_floor_Q=1680,
            Q2_ratio_1680_vs_889=round((1680 / c76_Q) ** 2, 4),
            Q2_ratio_measured_vs_889=round((q_br_m2 / c76_Q) ** 2, 4),
            max_total_T_at_1680Q_for_76=max_T_for_score(1680, c76_score_B),
            max_total_T_at_1680Q_for_300B=max_T_for_score(1680, 300.0),
            max_total_T_at_1680Q_for_290B=max_T_for_score(1680, 290.0),
            dot_product_only_T_both=dot_T_both,
            dot_product_only_score_B_at_1680Q=score_B(1680, dot_T_both),
            dot_product_plus_chien_score_B_at_1680Q=score_B(1680, dot_T_both + chien_only_76),
            dot_product_lb33_T_both=dot_T_both_lb33,
            dot_product_lb33_score_B_at_1680Q=score_B(1680, dot_T_both_lb33),
            dot_product_griesmer_fused_1dir_T=dot_T_griesmer_1dir,
            dot_product_griesmer_fused_both_T=dot_T_griesmer_both,
            dot_product_griesmer_fused_score_B_at_1680Q=score_B(1680, dot_T_griesmer_both),
            dot_product_griesmer_plus_chien_score_B_at_1680Q=score_B(1680, dot_T_griesmer_both + chien_only_76),
            verdict_vs_76=(
                "CONSTRUCTIVE_ZERO_HISTORY_BM_SOLVED_BUT_SHARP_WIDTH_T_OBSTRUCTION_VS_76: "
                "Branch recovery eliminates 910-1,120 history qubits vs conventional BM (56-63% Q^2 cut), "
                "and matches the sharp 6-bit tag lower bound at k=70; however, read-only-S BM faces an "
                "irreducible 1,680 Q data floor (3.57x Q^2 vs 889 Q) where even the 152,880 T discrepancy "
                "dot product alone scores 514 B > 306.23 B."
            ),
        ),
    )


# =============================================================================
# 9. Main Entrypoint
# =============================================================================
def main():
    quick = "--quick" in sys.argv
    print(f"neon_decode starting (quick={quick})", flush=True)

    # 1. Exhaustive gate verification of clean-room primitives
    prim_ver = verify_primitives_exhaustive()
    print("VERIFIED primitives:", json.dumps(prim_ver), flush=True)

    # 2. Ambiguity theorems & Theorem 2 (35-way w=35 RS collision)
    amb_ver = verify_ambiguity_theorems()
    print("VERIFIED ambiguity_theorems: min_N=5, 35-way w=35 RS collision => >=6 tag bits", flush=True)

    # 3. Load read-only tape.npy, intake.json, and pinned neon_bridge
    tape = np.load(TAPE_PATH, mmap_mode="r", allow_pickle=False)
    assert tape.shape == (103078, 141) and tape.dtype == U16
    tape_head_sha = sha_u16(np.ascontiguousarray(tape[:256, :70]))
    intake = json.loads(INTAKE_PATH.read_text(encoding="utf-8-sig"))
    bridge = load_bridge_module()

    # 4. Verify scalar Normalized BM, iBM-1, iBM-2, and RiBM/Divsteps on historical_14 + sample directed + zero!
    scalar_cross_checked = 0
    ribm_total_dropped_f = 0
    hist_raw = np.ascontiguousarray(tape[102400:102414, :70], dtype=I32)
    dir_raw = np.ascontiguousarray(tape[102414:103078, :70], dtype=I32)
    w_sample = np.ascontiguousarray(tape[:64, :70], dtype=I32)
    cross_rows = [hist_raw[i].tolist() for i in range(14)]
    cross_rows += [dir_raw[i].tolist() for i in range(0, 664, 11)]  # 61 directed rows incl. jumps & w=0
    cross_rows += [w_sample[i].tolist() for i in range(64)]
    cross_rows.append([0] * 70)
    for S_row in cross_rows:
        Cn, Bn, bn, Ln, mn = bm_forward_scalar(S_row)
        assert bm_reverse_all_scalar(Cn, Bn, bn, Ln, mn) == S_row
        C_i1, L_i1 = ibm_forward_reverse_scalar(S_row, branchless=False)
        C_i2, L_i2 = ibm_forward_reverse_scalar(S_row, branchless=True)
        assert L_i1 == Ln and L_i2 == Ln
        # Normalize iBM polynomials by C[0]^-1 and verify exact identity with Cn!
        for Ci in (C_i1, C_i2):
            ic0 = sinv(Ci[0])
            assert [smul(x, ic0) for x in Ci[:36]] == Cn[:36]
        C_rb, delta_rb, drop_f, _ = ribm_divsteps_scalar(S_row)
        assert C_rb[:36] == Cn[:36] and delta_rb == 71 - 2 * Ln
        ribm_total_dropped_f += drop_f
        scalar_cross_checked += 1
    print(f"VERIFIED scalar cross-check (BM, iBM-1, iBM-2, RiBM): {scalar_cross_checked} rows, dropped_f={ribm_total_dropped_f}", flush=True)

    # 5. Full Freeze-at-35 Shifted-T BM forward + reverse + #76 ORIGINAL orientation comparison
    #    PLUS physical gate-level Sim verification at k = 13, 68, 69 across ALL 102,400+ weighted shots!
    GATE_STEPS = (13, 68, 69)
    cohorts = [
        ("historical_14", 102400, 102414),
        ("directed_664", 102414, 103078),
        ("weighted_102400", 0, 4096 if quick else 102400),
    ]

    word_results = {}
    gate_agg = {
        k: dict(
            weighted_lanes=0, historical_lanes=0,
            fwd_T=None, rev_T=None, peak_Q=0, fwd_peak_Q=0, hmr_bits_per_run=None, total_hmr_pairs=0,
        )
        for k in GATE_STEPS
    }
    gate_univ_dir = {}

    for cname, lo, hi in cohorts:
        tot_rows = hi - lo
        agg_L = Counter()
        agg_sw = Counter()
        agg_maxj = Counter()
        agg_maxm = Counter()
        agg_br = Counter()
        agg_jmp = Counter()
        agg_g1 = Counter()
        agg_s2b = Counter()
        agg_br1 = Counter()
        agg_ffk = Counter()
        dd_all = dd_nt = dd_nt_sh = dd_tie = dd_bsw = dd_win = dd_win_sh = 0
        ties_tot = ties_nz = ties_z = ties_sh = deg_eq = ff_nz = max_f = 0
        f76_fail = Counter()
        div_fails = 0

        for s0 in range(lo, hi, 4096):
            s1 = min(s0 + 4096, hi)
            S_blk = np.ascontiguousarray(tape[s0:s1, :70].T, dtype=I32)
            C_bm, T_bm, b_bm, L_bm, f_bm, st, snaps = freeze35_batch_verify(S_blk, snap_steps=GATE_STEPS)

            agg_L.update(st["L_hist"])
            agg_sw.update(st["swaps_hist"])
            agg_maxj.update(st["max_jump_per_shot"])
            agg_maxm.update(st["max_m_sub2b_per_shot"])
            agg_br.update(st["branch_counts"])
            agg_jmp.update(st["jump_hist"])
            agg_g1.update(st["swap_g1_hist"])
            agg_s2b.update(st["sub2b_m_hist"])
            agg_br1.update(st["branch1_m_hist"])
            agg_ffk.update(st["first_freeze_k_hist"])
            dd_all += st["deg_drops_all"]
            dd_nt += st["deg_drops_nontrivial"]
            dd_nt_sh += st["deg_drops_nontrivial_shots"]
            dd_tie += st["deg_drops_at_tie"]
            dd_bsw += st["deg_drops_before_swap"]
            dd_win += st["deg_drops_on_noswap_window"]
            dd_win_sh += st["deg_drops_window_shots"]
            ties_tot += st["ties_total"]
            ties_nz += st["ties_nz"]
            ties_z += st["ties_z"]
            ties_sh += st["ties_shots"]
            deg_eq += st["final_deg_eq_L"]
            ff_nz += st["first_freeze_with_nz"]
            max_f = max(max_f, st["max_f_final"])

            # Compare against #76 run_76_batch in ORIGINAL orientation (no reversal, no Frobenius!)
            reasons, D_out, _, _, _ = bridge.run_76_batch(S_blk, first_test=17)
            ok_idx = [i for i, r in enumerate(reasons) if r == ""]
            for r in reasons:
                f76_fail[r or "ok"] += 1
            if ok_idx:
                div_fails += poly_divides_vec(C_bm[:, ok_idx], L_bm[ok_idx], D_out[:, ok_idx])

            # Physical bit-plane gate simulation at k = 13, 68, 69!
            if cname in ("weighted_102400", "historical_14"):
                # Verify 100% of weighted & historical lanes have max_jump <= 2 (so M_cap=2 covers ALL!)
                assert max(st["jump_hist"].keys(), default=1) <= 2
                assert max(st["swap_g1_hist"].keys(), default=2) <= 4
                for gk in GATE_STEPS:
                    res = run_sim_step_batch(S_blk, snaps[gk], gk, universal=False, budget=1850)
                    exp_f, exp_r = analytical_step_cost_mcap2(gk)
                    assert res["fwd_T"] == exp_f and res["rev_T"] == exp_r, (gk, res, exp_f, exp_r)
                    ga = gate_agg[gk]
                    if cname == "weighted_102400":
                        ga["weighted_lanes"] += res["lanes"]
                    else:
                        ga["historical_lanes"] += res["lanes"]
                    ga["fwd_T"] = res["fwd_T"]
                    ga["rev_T"] = res["rev_T"]
                    ga["peak_Q"] = max(ga["peak_Q"], res["peak_Q"])
                    ga["fwd_peak_Q"] = max(ga["fwd_peak_Q"], res["fwd_peak_Q"])
                    ga["hmr_bits_per_run"] = res["hmr_bits"]
                    ga["total_hmr_pairs"] += res["hmr_pairs"]
            else:
                # directed_664: run UNIVERSAL gate simulation on ALL 664 rows at k = 13, 68, 69!
                for gk in GATE_STEPS:
                    res_u = run_sim_step_batch(S_blk, snaps[gk], gk, universal=True, budget=3200)
                    exp_fu, exp_ru = analytical_step_cost_universal(gk)
                    assert res_u["fwd_T"] == exp_fu and res_u["rev_T"] == exp_ru, (gk, res_u, exp_fu, exp_ru)
                    gate_univ_dir[str(gk)] = res_u

        assert div_fails == 0
        word_results[cname] = dict(
            rows=tot_rows,
            bm_forward_and_reverse_ok=tot_rows,
            bm_errors=0,
            final_deg_eq_L=deg_eq,
            max_f_final=max_f,
            first_freeze_with_nonzero_d=ff_nz,
            branch_counts=dict(sorted(agg_br.items())),
            jump_hist={str(k): v for k, v in sorted(agg_jmp.items())},
            swap_g1_hist={str(k): v for k, v in sorted(agg_g1.items())},
            sub2b_m_hist={str(k): v for k, v in sorted(agg_s2b.items())},
            max_jump_per_shot={str(k): v for k, v in sorted(agg_maxj.items())},
            degree_drops=dict(
                all_steps=dd_all,
                nontrivial_steps=dd_nt,
                nontrivial_shots=dd_nt_sh,
                at_tie_2L_eq_k=dd_tie,
                immediately_before_swap=dd_bsw,
                on_noswap_sliding_window_steps=dd_win,
                on_noswap_sliding_window_shots=dd_win_sh,
            ),
            ties_2L_eq_k=dict(total=ties_tot, d_nonzero_swap=ties_nz, d_zero_noswap=ties_z, shots=ties_sh),
            run_76_original_orientation=dict(sorted(f76_fail.items())),
            bm_divides_D76_errors=div_fails,
            L_final_min=min(agg_L.keys()),
            L_final_max=max(agg_L.keys()),
        )
        print(
            f"VERIFIED {cname:16s} rows={tot_rows:6d} bm_ok={tot_rows:6d} "
            f"76_orig_ok={f76_fail['ok']:6d} dd_nt={dd_nt:5d}({dd_nt_sh} sh) "
            f"ties={ties_tot} max_j={max(agg_jmp.keys())}",
            flush=True,
        )
        gc.collect()

    # 6. Zero-diff analytical calibration across k = 0, 1, 2, 5, 13, 34, 35, 68, 69 + negative HMR controls!
    cal_steps = (0, 1, 2, 5, 13, 34, 35, 68, 69)
    S_cal = np.ascontiguousarray(tape[:64, :70].T, dtype=I32)
    _, _, _, _, _, _, cal_snaps = freeze35_batch_verify(S_cal, snap_steps=cal_steps)
    mcap2_cal_rows = {}
    univ_cal_rows = {}
    for ck in cal_steps:
        r_m2 = run_sim_step_batch(S_cal, cal_snaps[ck], ck, universal=False, budget=1850)
        ef, er = analytical_step_cost_mcap2(ck)
        assert r_m2["fwd_T"] == ef and r_m2["rev_T"] == er
        mcap2_cal_rows[str(ck)] = dict(fwd_T=ef, rev_T=er, peak_Q=r_m2["peak_Q"], fwd_peak_Q=r_m2["fwd_peak_Q"])

        r_uv = run_sim_step_batch(S_cal, cal_snaps[ck], ck, universal=True, budget=3200)
        efu, eru = analytical_step_cost_universal(ck)
        assert r_uv["fwd_T"] == efu and r_uv["rev_T"] == eru
        univ_cal_rows[str(ck)] = dict(fwd_T=efu, rev_T=eru, peak_Q=r_uv["peak_Q"], fwd_peak_Q=r_uv["fwd_peak_Q"])

    mcap2_cal = dict(
        calibrated_steps=mcap2_cal_rows,
        zero_diff_all_steps=True,
        max_peak_Q=max(v["peak_Q"] for v in mcap2_cal_rows.values()),
    )
    univ_cal = dict(
        calibrated_steps=univ_cal_rows,
        zero_diff_all_steps=True,
        max_peak_Q=max(v["peak_Q"] for v in univ_cal_rows.values()),
    )

    # Negative HMR controls on forward & reverse 1-mul HMR-CZ steps (k=13)
    neg_controls = {}
    for tag in ("fwd_t", "fwd_tmp", "rev_p", "rev_vec"):
        caught = False
        try:
            run_sim_step_batch(S_cal, cal_snaps[13], 13, universal=False, budget=1850, drop_hmr_tag=tag)
        except AssertionError:
            caught = True
        assert caught, f"Negative control {tag} not caught!"
        neg_controls[tag] = True
    print("VERIFIED negative_hmr_controls:", neg_controls, "peak_Q_mcap2=", mcap2_cal["max_peak_Q"], "peak_Q_univ=", univ_cal["max_peak_Q"], flush=True)

    # 7. Complete width/T lifecycle & sharp barriers
    lifecycle = build_lifecycle_and_bounds(mcap2_cal, univ_cal, intake)

    if quick:
        print("QUICK MODE SUMMARY:", json.dumps(lifecycle["freeze35_brbm_mcap2_70step"], indent=2), flush=True)
        print("QUICK MODE BARRIERS:", json.dumps(lifecycle["sharp_width_T_barriers"], indent=2), flush=True)
        return

    # 8. Emit deterministic receipt.json and handoff.json (NO timings!)
    script_sha = sha_bytes(Path(__file__).read_bytes())
    verified = dict(
        scope=(
            "Clean-room study of Reed-Solomon Berlekamp-Massey reverse branch recovery "
            "at exactly 70 moments over GF(4096) [poly 0x1053]: constructive proofs "
            "(Theorems 1-3), sharp 6-bit tag lower bound & minimal ambiguity counterexamples, "
            "word-level verification on all 103,078 original shots (incl. degree drops & ties) "
            "against #76 in original orientation, physical bit-plane gate prototype with full HMR "
            "on 102,400 weighted + 14 historical + 664 directed shots, and conventional BM comparisons."
        ),
        sources_pinned=dict(
            tape_npy_shape=[103078, 141],
            tape_head256_sha256=tape_head_sha,
            neon_bridge_sha256=BRIDGE_SHA256,
            field_poly="0x1053",
            orientation="ORIGINAL_NO_REVERSAL_NO_FROBENIUS",
        ),
        primitives_exhaustive=prim_ver,
        ambiguity_and_lower_bounds=amb_ver,
        scalar_bm_family_cross_check=dict(
            rows_checked=scalar_cross_checked,
            variants=["normalized_bm", "ibm_1", "ibm_2", "ribm_poly_divsteps"],
            all_matched_exact=True,
            ribm_total_dropped_f_words=ribm_total_dropped_f,
        ),
        word_level_original_cohorts=word_results,
        physical_gate_prototype_mcap2=dict(
            steps={str(k): v for k, v in gate_agg.items()},
            total_hmr_sign_lane_pairs=sum(v["total_hmr_pairs"] for v in gate_agg.values()),
            zero_errors=True,
            calibration_9steps=mcap2_cal,
            negative_hmr_controls=neg_controls,
        ),
        physical_gate_prototype_universal_directed664=dict(
            steps=gate_univ_dir,
            total_hmr_sign_lane_pairs=sum(v["hmr_pairs"] for v in gate_univ_dir.values()),
            zero_errors=True,
            calibration_9steps=univ_cal,
        ),
        certified_76_reference=lifecycle["certified_76"],
        script_sha256=script_sha,
    )

    projected = dict(
        build=False,
        net_saving=None,
        new_score=None,
        full_T=None,
        full_Q=None,
        official_run=False,
        upload=False,
        missing_circuit_work=(
            "Full 70-step stitched BM circuit (only single-step unitaries k=0,1,2,5,13,34,35,68,69 "
            "were gate-simulated), Forney/S3 evaluator and Chien scan integration, and emission."
        ),
        freeze35_brbm_mcap2_70step=lifecycle["freeze35_brbm_mcap2_70step"],
        freeze35_brbm_hybrid_stack_universal=lifecycle["freeze35_brbm_hybrid_stack_universal"],
        freeze35_brbm_universal_70step=lifecycle["freeze35_brbm_universal_70step"],
        conventional_comparisons=lifecycle["conventional_comparisons"],
        sharp_width_T_barriers=lifecycle["sharp_width_T_barriers"],
        verdict="ZERO_HISTORY_BM_BRANCH_RECOVERY_SOLVED_WITH_SHARP_6BIT_BOUND_AND_WIDTH_OBSTRUCTION_VS_76",
    )

    handoff = dict(
        build=False,
        net_saving=None,
        new_score=None,
        full_T=None,
        full_Q=None,
        official_run=False,
        upload=False,
        verdict=projected["verdict"],
        word_verified_rows=103078,
        weighted_rows_bm_ok=word_results["weighted_102400"]["bm_forward_and_reverse_ok"],
        historical_rows_bm_ok=word_results["historical_14"]["bm_forward_and_reverse_ok"],
        directed_rows_bm_ok=word_results["directed_664"]["bm_forward_and_reverse_ok"],
        directed_rows_76_orig_ok=word_results["directed_664"]["run_76_original_orientation"]["ok"],
        bm_divides_D76_errors=0,
        info_theoretic_tag_bits_lower_bound=6,
        min_N_collision_without_L=5,
        theorem2_w35_collision_count=35,
        gate_verified_weighted_lanes_per_step=gate_agg[68]["weighted_lanes"],
        gate_verified_total_hmr_pairs=(
            verified["physical_gate_prototype_mcap2"]["total_hmr_sign_lane_pairs"]
            + verified["physical_gate_prototype_universal_directed664"]["total_hmr_sign_lane_pairs"]
        ),
        freeze35_brbm_mcap2_peak_Q=mcap2_cal["max_peak_Q"],
        freeze35_brbm_mcap2_70step_both_T=lifecycle["freeze35_brbm_mcap2_70step"]["both_dirs_T_70steps"],
        freeze35_brbm_hybrid_stack_peak_Q=lifecycle["freeze35_brbm_hybrid_stack_universal"]["projected_peak_Q"],
        freeze35_brbm_hybrid_stack_70step_both_T=lifecycle["freeze35_brbm_hybrid_stack_universal"]["projected_both_dirs_T_70steps"],
        freeze35_brbm_universal_peak_Q=univ_cal["max_peak_Q"],
        freeze35_brbm_universal_70step_both_T=lifecycle["freeze35_brbm_universal_70step"]["both_dirs_T_70steps"],
        readonly_S_data_floor_Q=1680,
        dot_product_only_T_both=lifecycle["sharp_width_T_barriers"]["dot_product_only_T_both"],
        dot_product_only_score_B_at_1680Q=lifecycle["sharp_width_T_barriers"]["dot_product_only_score_B_at_1680Q"],
        dot_product_griesmer_fused_both_T=lifecycle["sharp_width_T_barriers"]["dot_product_griesmer_fused_both_T"],
        dot_product_griesmer_plus_chien_score_B_at_1680Q=lifecycle["sharp_width_T_barriers"]["dot_product_griesmer_plus_chien_score_B_at_1680Q"],
        saved_Q_vs_conventional_history_tape_bm=lifecycle["conventional_comparisons"]["history_tape_bm"]["saved_Q_by_BRBM"],
        script_sha256=script_sha,
    )

    for fname, obj in (
        ("receipt.json", dict(VERIFIED=verified, PROJECTED=projected)),
        ("handoff.json", handoff),
    ):
        p = HERE / fname
        txt = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        p.write_text(txt, encoding="utf-8")
        assert json.loads(p.read_text(encoding="utf-8")) == json.loads(json.dumps(obj))
        print("WROTE", fname, sha_bytes(p.read_bytes()), flush=True)


if __name__ == "__main__":
    main()
