# SPDX-License-Identifier: Apache-2.0
"""R30 neon_bridge: Clean-room investigation of reusing #76 S1 confluent
extractor for R30 (simple & triple pivots), exact coordinate change,
#76 S1 normalization audit, sharp barriers, and two gate-verified R30
primitives at Q <= 880 with all HMR.

Provenance (Apache-2.0, clean-room implementations):
- GF(2^12)/GF(2^6)/GF(2^3) fields, multiplication tensors, R13/R28/R29
  natural-tape oracle, triple-column control schedule, and bit-plane HMR
  simulator: derived from R29 max_sparse/check.py, R28 direct17.py, and R13.
- #76 public factor ORDER, confluent S1/terminal/synthesis word recurrence,
  and S3 places: derived from source76/chart63.py, confluent_ext.py, endnode.py.
- Norm-preserving GF(2^24) division (npdiv24_880), 19-T GF(64) deferred inv0
  (narrow19), 63-T GF(4096) lift (lift64), 4-T GF(64) inverse-trace phase
  certificate (scalar_inverse_phase), and sequential shared-norm Hermite cell
  return: Balram Srinivasan's team, Syed Asad Ali, and source76 (Apache-2.0),
  re-implemented clean-room and integrated into R30 sparse30 & direct17 cells.

Run ONLY from neon_bridge via: python -I -B ..\\guard.py check.py
"""
from __future__ import annotations

from collections import Counter
from functools import cache, reduce
import gc
import hashlib
from itertools import combinations
import json
from operator import xor
import os
from pathlib import Path
import zipfile
import numpy as np

assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""

HERE = Path(__file__).resolve().parent
R30 = HERE.parent
LAB = R30.parent
SRC76 = LAB / "source76"
ZIP76 = SRC76 / "vendor" / "dqi_source.zip"

MOD, DELTA = 0x1053, 2048
Z = np.uint16
I32 = np.int32
R30_S3_ORDER = (4045, 3092, 4033, 3890, 2089, 3639, 2502, 3133)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha_u16(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype="<u2").tobytes()).hexdigest()


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def red(seq):
    return reduce(xor, seq, 0)


@cache
def bits(x: int) -> tuple[int, ...]:
    return tuple(i for i in range(int(x).bit_length()) if (x >> i) & 1)


def eq(x, y):
    assert np.array_equal(x, y), (x.shape, y.shape, np.argwhere(x != y)[:3])


# =============================================================================
# 1. Clean-room Finite Fields: GF(8) [0xB], GF(64) [0x43], GF(4096) [0x1053], K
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


def em(a: int, b: int) -> int:
    x, y = a & 4095, a >> 12
    u, v = b & 4095, b >> 12
    return (pm(x, u) ^ pm(DELTA, pm(y, v))) | ((pm(x, v) ^ pm(y, u ^ v)) << 12)


def power(x: int, n: int, f=pm) -> int:
    v = 1
    while n:
        if n & 1:
            v = f(v, x)
        x = f(x, x)
        n >>= 1
    return v


def _build_gf4096():
    exp = np.zeros(16384, dtype=I32)
    log = np.full(4096, 8191, dtype=I32)
    x = 1
    for i in range(4095):
        exp[i] = x
        log[x] = i
        x <<= 1
        if x & 4096:
            x ^= MOD
    assert x == 1
    exp[4095:8190] = exp[:4095]
    inv = exp[4095 - np.clip(log, 0, 4095)].copy()
    inv[0] = 0
    return log, exp, inv


LOG, EXP, INV = _build_gf4096()
ELTS = np.arange(4096, dtype=I32)


def mul(a, b):
    return EXP[LOG[a] + LOG[b]]


def smul(a: int, b: int) -> int:
    return int(EXP[int(LOG[a]) + int(LOG[b])]) if a and b else 0


def sinv(a: int) -> int:
    return int(INV[a])


def sdiv(a: int, b: int) -> int:
    return smul(a, sinv(b))


SQ = mul(ELTS, ELTS)
SQRT = np.argsort(SQ).astype(I32)
KAP_MUL = mul(DELTA, ELTS)
assert (mul(ELTS[1:], INV[1:]) == 1).all() and (SQ[SQRT] == ELTS).all()
assert int(SQRT[DELTA]) == 2464


def ssqrt(a: int) -> int:
    return int(SQRT[a])


def gf_trace12(a: int) -> int:
    v = 0
    x = a
    for _ in range(12):
        v ^= x
        x = smul(x, x)
    return v


def gf_trace6(a: int) -> int:
    v = 0
    x = a
    for _ in range(6):
        v ^= x
        x = fm6(x, x)
    assert v in (0, 1)
    return v


def sweight(x: int) -> int:
    return sum(smul(x, 1 << i).bit_count() for i in range(12))


def skap_raw(i: int) -> int:
    t = 2 * i
    return DELTA ^ smul(t, t) ^ t


def kadd(x, y):
    return (x[0] ^ y[0], x[1] ^ y[1])


def kscale(x, c):
    return (mul(x[0], c), mul(x[1], c))


def kmul(x, y):
    a0, a1 = x
    b0, b1 = y
    aa = mul(a0, b0)
    bb = mul(a1, b1)
    return (aa ^ KAP_MUL[bb], mul(a0 ^ a1, b0 ^ b1) ^ aa)


def knorm(x):
    a, b = x
    return SQ[a] ^ mul(a, b) ^ KAP_MUL[SQ[b]]


def kinv0(x):
    r = INV[knorm(x)]
    return (mul(x[0] ^ x[1], r), mul(x[1], r))


def ksq(x):
    a, b = x
    sb = SQ[b]
    return (SQ[a] ^ KAP_MUL[sb], sb)


def ksqrt(x):
    a, b = x
    return (SQRT[a ^ KAP_MUL[b]], SQRT[b])


def s_kmul(x, y):
    a0, a1 = x
    b0, b1 = y
    aa = smul(a0, b0)
    bb = smul(a1, b1)
    return (aa ^ smul(DELTA, bb), smul(a0 ^ a1, b0 ^ b1) ^ aa)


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
    large = n == 24
    small = 4 if large else 2
    mul0 = fm6 if n == 6 else pm if n == 12 else em
    o = embedding(12 if large else n, pm if large else mul0, 19 if large else 7)
    d = n // small
    t = 4096 if large else 2
    cv = binary_basis([mul0(power(t, i, mul0), v) for i in range(d) for v in o])
    def ev(k: int, degree: int, x):
        if x is None:
            return k >> ((d - 1) * small)
        v = 0
        for i in reversed(range(d)):
            a = (k >> (small * i)) & ((1 << small) - 1)
            if small == 2 and degree == 4:
                a = (a & 1) ^ (6 if a & 2 else 0)
            v = pm(v, x, 7 if degree == 2 else 19) ^ a
        return v
    places = [(4, x) for x in range(11)] if large else [(2, x) for x in (0, 1, 2, 3, None)]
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
    op = {3: fm3, 6: fm6, 12: pm, 24: em}[n]
    assert len(f) == {3: 6, 6: 15, 12: 42, 24: 99}[n]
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
    """Quadratic tower GF(2^n)/GF(2^(n/2)). For n=6, explicitly select delta=5
    over GF(8) [0xB] matching narrow19 and source76/tower_inverse."""
    op, small, poly = (pm, fm6, 67) if n == 12 else (fm6, fm3, 11)
    k = n // 2
    E = embedding(n, op, poly)
    if n == 6:
        # Select h in GF(64) with h^2 + h = E(5), ensuring delta == 5.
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
def cols12(c: int):
    return tuple(pm(1 << j, c) for j in range(12))


@cache
def inv3_anf():
    a = [power(i, 6, fm3) for i in range(8)]
    for b in (1, 2, 4):
        for i in range(8):
            if i & b:
                a[i] ^= a[i ^ b]
    assert a[0] == a[7] == 0
    return [(bits(i), bits(v)) for i, v in enumerate(a) if v]


# =============================================================================
# 2. Clean-room #76 S1 + Terminal + Synthesis + R30 S3 Bridge & Barrier Study
# =============================================================================
@cache
def derive_76_order() -> tuple[int, ...]:
    u0 = np.arange(4096, dtype=I32)
    den = SQ[u0] ^ u0 ^ DELTA
    u = np.append(1 ^ mul(INV[den], 1 ^ u0), 1)
    w = np.append(INV[den], 0)
    trace_tbl = np.array([gf_trace12(int(x)) for x in range(4096)], dtype=I32)

    def valid(beta: int):
        t = u ^ 1 ^ beta
        n = SQ[t] ^ mul(t, w) ^ KAP_MUL[SQ[w]]
        x = n ^ w
        y = KAP_MUL[n] ^ t ^ mul(DELTA ^ 1, w)
        return (n != 0) & (trace_tbl[mul(mul(x, y), mul(INV[n], INV[n]))] == 0)

    v0 = valid(0)
    masks = {}
    for x in range(1, 32):
        kdiff = skap_raw(x) ^ skap_raw(0)
        beta = sinv(ssqrt(kdiff))
        masks[x] = valid(beta)

    weights = [sweight(int(a) ^ 1) + sweight(int(b)) for a, b in zip(u, w)]
    order_idx = sorted(range(len(weights)), key=weights.__getitem__)
    perm = np.array(order_idx, dtype=int)

    def proj_cost(z: int) -> int:
        return weights[order_idx[(z & -z).bit_length() - 1]] if z else 0

    def to_bits(v):
        return int.from_bytes(np.packbits(v[perm], bitorder="little").tobytes(), "little")

    seed = to_bits(v0)
    bmasks = {j: to_bits(v) for j, v in masks.items()}
    cost = [sweight(2 * i) for i in range(17)]
    scales = [
        sweight(skap_raw(i) ^ skap_raw(0)) + sweight(sinv(skap_raw(i) ^ skap_raw(0)))
        for i in range(32)
    ]

    def step(t, a):
        return (
            4 * (2 * len(t) + 3) * cost[a]
            + 2 * scales[a]
            + sum(6 * scales[a ^ j] for j in (1, 2, *t) if j != a)
        )

    variants = [
        [0, 1, 2, 15, 13, 11, 14, 7, 12, 10, 9, 5, 3, 8, 16, 4, 6],
        [0, 1, 2, 13, 9, 8, 4, 10, 15, 14, 7, 12, 11, 5, 3, 16, 6],
        [0, 1, 2, 11, 12, 10, 4, 8, 9, 15, 13, 5, 7, 16, 14, 3, 6],
        [0, 1, 2, 14, 15, 11, 7, 10, 13, 9, 8, 5, 16, 4, 3, 12, 6],
        [0, 1, 2, 7, 15, 11, 9, 13, 14, 8, 12, 5, 3, 4, 16, 10, 6],
        [0, 1, 2, 12, 15, 11, 14, 9, 7, 3, 4, 10, 5, 8, 16, 13, 6],
    ]
    history = {tuple(sorted(seq[3:j])) for seq in variants for j in range(4, 17)}

    @cache
    def go(t):
        if not t:
            return (0, 0, 0, ())
        best = None
        for a in t:
            tail = tuple(j for j in t if j != a)
            z = 0
            if len(t) >= 5:
                z = seed & bmasks[a ^ 2]
                for j in tail:
                    z &= bmasks[a ^ j]
                    if not z:
                        break
                if not z:
                    continue
            nxt = go(tail)
            if nxt is not None:
                prop = (
                    nxt[0] + int(t in history),
                    nxt[1] + step(t, a) + 12 * proj_cost(z),
                    nxt[2] - z.bit_count(),
                    nxt[3] + (a,),
                )
                if best is None or prop < best:
                    best = prop
        return best

    _, _, _, o = go(tuple(range(3, 17)))
    seq = (0, 1, 2) + o
    assert seq == (0, 1, 2, 10, 15, 11, 14, 12, 13, 9, 5, 3, 8, 4, 16, 7, 6)
    return seq


def poly_mul_scalar(a: list[int], b: list[int]) -> list[int]:
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    out[i + j] ^= smul(x, y)
    return out


@cache
def build_76_tables():
    order = derive_76_order()
    slot_node = [0] + [a for a in range(1, 17) for _ in (0, 1)]
    t_of = [2 * order[a] for a in range(17)]
    kap = [DELTA ^ smul(t, t) ^ t for t in t_of]
    assert set(kap).isdisjoint(set(R30_S3_ORDER))
    U = [1]
    for s in range(33):
        U = poly_mul_scalar(U, [kap[slot_node[s]], 1, 1])
    U = [0, 0] + U
    assert len(U) == 69 and U[-1] == 1

    mat_Y = np.zeros((17, 2, 70), dtype=I32)
    mat_Yp = np.zeros((17, 2, 70), dtype=I32)
    for a in range(17):
        al = (t_of[a], 1)
        pw = [(1, 0)]
        for _ in range(69):
            pw.append(s_kmul(pw[-1], al))
        for r in range(1, 69):
            vl = vh = dl = dh = 0
            for j in range(69 - r):
                u = U[j + r]
                if u:
                    vl ^= smul(u, pw[j][0])
                    vh ^= smul(u, pw[j][1])
                    if j & 1:
                        dl ^= smul(u, pw[j - 1][0])
                        dh ^= smul(u, pw[j - 1][1])
            mat_Y[a, 0, r - 1] = vl
            mat_Y[a, 1, r - 1] = vh
            mat_Yp[a, 0, r - 1] = dl
            mat_Yp[a, 1, r - 1] = dh

    mat_end = np.zeros((4, 70), dtype=I32)
    for r in range(1, 69):
        mat_end[0, r - 1] = U[r]
        if r <= 67:
            mat_end[1, r - 1] = U[r + 1]
    for j in range(69):
        mat_end[2, j] = U[j]
        mat_end[3, j + 1] = U[j]

    U_eval = np.zeros(4096, dtype=I32)
    for c in reversed(U):
        U_eval = mul(U_eval, ELTS) ^ c
    assert U_eval[1:].all()  # U(z) != 0 for all nonzero z in GF(4096)

    # Precompute gammas & pi/sg constants for fast vectorized evaluation
    gam_tab = {}
    for a in range(1, 17):
        k0 = kap[0] ^ kap[a]
        gam_tab[(0, a)] = ksqrt((np.int32(t_of[a] ^ k0), np.int32(1)))
        for b in range(1, a):
            kp = kap[b] ^ kap[a]
            gam_tab[(b, a)] = ksqrt((np.int32(t_of[a] ^ kp), np.int32(1)))

    pi_sg = {}
    for at_zero in (True, False):
        pi = [1] * 34
        sg = [0] * 34
        for k in range(32, -1, -1):
            kk = kap[slot_node[k]] if at_zero else 1
            pi[k] = smul(pi[k + 1], sinv(kk))
            sg[k] = sg[k + 1] ^ sinv(kk)
        pi_sg[at_zero] = (pi, sg)

    return dict(
        order=order, slot_node=slot_node, t_of=t_of, kap=kap, U=U,
        mat_Y=mat_Y, mat_Yp=mat_Yp, mat_end=mat_end, U_eval=U_eval,
        gam_tab=gam_tab, pi_sg=pi_sg,
    )


def lin_vec(mat, S):
    flat_m = mat.reshape(-1, 70)
    out = np.zeros((len(flat_m), S.shape[1]), dtype=I32)
    for i, row in enumerate(flat_m):
        ix = np.flatnonzero(row)
        if len(ix):
            out[i] = np.bitwise_xor.reduce(mul(row[ix, None], S[ix]), axis=0)
    return out.reshape(mat.shape[:-1] + (S.shape[1],))


def run_76_batch(S_batch: np.ndarray, first_test: int = 17):
    """Vectorized clean-room #76 S1 + terminal + synthesis on S_batch (70, B)."""
    tbl = build_76_tables()
    t_of = tbl["t_of"]
    kap = tbl["kap"]
    slot_node = tbl["slot_node"]
    gam_tab = tbl["gam_tab"]
    B = S_batch.shape[1]

    Y = lin_vec(tbl["mat_Y"], S_batch)
    Yp = lin_vec(tbl["mat_Yp"], S_batch)
    end4 = lin_vec(tbl["mat_end"], S_batch)

    fail_reason = [""] * B
    alive = np.ones(B, dtype=bool)

    def mark_fail(mask, label):
        nonlocal alive
        hit = alive & mask
        if hit.any():
            for idx in np.flatnonzero(hit):
                fail_reason[int(idx)] = label
            alive = alive & (~hit)

    P = np.zeros((33, 2, B), dtype=I32)
    P_sqrt = np.zeros((33, 2, B), dtype=I32)
    Y0 = (Y[0, 0], Y[0, 1])
    mark_fail((Y0[0] == 0) & (Y0[1] == 0), "s1_slot0_Y0_zero")
    invY0 = kinv0(Y0)
    P[0, 0] = invY0[0] ^ mul(t_of[0], invY0[1])
    P[0, 1] = invY0[1]
    P_sqrt[0, 0] = SQRT[P[0, 0]]
    P_sqrt[0, 1] = SQRT[P[0, 1]]

    c = (np.ones(B, dtype=I32), np.zeros(B, dtype=I32))
    tail_swaps = 0
    zero_second_interior = 0
    zero_second_alive_end = np.zeros(B, dtype=bool)

    for a in range(1, 17):
        s = 2 * a - 1
        k0 = kap[0] ^ kap[a]
        rk0 = ssqrt(k0)
        ta = t_of[a]
        ya = (Y[a, 0], Y[a, 1])
        ypa = (Yp[a, 0], Yp[a, 1])
        e_geo = kadd(kscale(ksqrt(ypa), rk0), ksqrt(ya))
        n = kmul(c, ya)
        d = (c[0].copy(), c[1].copy())
        e = kmul(c, e_geo)

        g0, g1 = gam_tab[(0, a)]
        x0 = (P_sqrt[0, 0] ^ mul(g0, P_sqrt[0, 1]), mul(g1, P_sqrt[0, 1]))
        e = kadd(e, kmul(x0, n))
        ki = sinv(k0)
        p0_a = (P[0, 0] ^ mul(ta, P[0, 1]), P[0, 1])
        n_new = kscale(kadd(d, kmul(p0_a, n)), ki)
        d, n = n, n_new
        e = kscale(e, ki)

        for b in range(1, a):
            kp = kap[b] ^ kap[a]
            ki = sinv(kp)
            e = kadd(e, kscale(n, P_sqrt[2 * b - 1, 1]))
            pa_a = (P[2 * b - 1, 0] ^ mul(ta, P[2 * b - 1, 1]), P[2 * b - 1, 1])
            n_new = kscale(kadd(d, kmul(pa_a, n)), ki)
            d, n = n, n_new

            gb0, gb1 = gam_tab[(b, a)]
            sb1 = P_sqrt[2 * b, 1]
            xB = (P_sqrt[2 * b, 0] ^ mul(gb0, sb1), mul(gb1, sb1))
            e = kadd(e, kmul(xB, n))
            pb_a = (P[2 * b, 0] ^ mul(ta, P[2 * b, 1]), P[2 * b, 1])
            n_new = kscale(kadd(d, kmul(pb_a, n)), ki)
            d, n = n, n_new
            e = kscale(e, ki)

        n_zero = (n[0] == 0) & (n[1] == 0)
        if s >= first_test:
            tail_swaps += int((alive & n_zero).sum())
            n, d = (
                (np.where(n_zero, d[0], n[0]), np.where(n_zero, d[1], n[1])),
                (np.where(n_zero, n[0], d[0]), np.where(n_zero, n[1], d[1])),
            )
        mark_fail((n[0] == 0) & (n[1] == 0), f"s1_slot{s}_zero_pivot")

        pa_val = kmul(d, kinv0(n))
        P[s, 0] = pa_val[0] ^ mul(ta, pa_val[1])
        P[s, 1] = pa_val[1]
        P_sqrt[s, 0] = SQRT[P[s, 0]]
        P_sqrt[s, 1] = SQRT[P[s, 1]]
        c = n
        e = kadd(e, kscale(c, P_sqrt[s, 1]))
        x = kmul(e, kinv0(c))
        x_zero = (x[0] == 0) & (x[1] == 0)
        if s < first_test:
            zero_second_interior += int((alive & x_zero).sum())
            zero_second_alive_end |= alive & x_zero
        pb_val = ksq(kinv0(x))
        P[s + 1, 0] = pb_val[0] ^ mul(ta, pb_val[1])
        P[s + 1, 1] = pb_val[1]
        P_sqrt[s + 1, 0] = SQRT[P[s + 1, 0]]
        P_sqrt[s + 1, 1] = SQRT[P[s + 1, 1]]

    lo, hi = c
    g_flag = (lo == 0) != (hi == 0)
    lo_g = np.where(g_flag, lo ^ hi, lo)
    hi_g = np.where(g_flag, hi ^ mul(2, lo_g), hi)

    def run_pass(lam, v0, v1, at_zero):
        pi, sg = tbl["pi_sg"][at_zero]
        n_ = mul(lam, v0)
        d_ = lam.copy()
        e_ = mul(lam, smul(ssqrt(pi[0]), 1))
        e_ = mul(e_, SQRT[v1] ^ mul(ssqrt(sg[0]), SQRT[v0]))
        for k in range(33):
            c0, c1 = P[k, 0], P[k, 1]
            h, hd = (c0, c1) if at_zero else (c1, c0)
            sh, shd = (P_sqrt[k, 0], P_sqrt[k, 1]) if at_zero else (P_sqrt[k, 1], P_sqrt[k, 0])
            mult = mul(ssqrt(pi[k]), shd ^ mul(ssqrt(sg[k]), sh))
            e_ ^= mul(mult, n_)
            kk = kap[slot_node[k]] if at_zero else 1
            n_new = mul(d_ ^ mul(h, n_), sinv(kk))
            d_, n_ = n_, n_new
        return n_, d_, e_

    A0 = run_pass(lo_g, end4[0], end4[1], True)
    B0 = run_pass(hi_g, end4[2], end4[3], False)

    s_fl = A0[0] == 0
    F1 = tuple(np.where(s_fl, b_, a_) for a_, b_ in zip(A0, B0))
    F2 = tuple(np.where(s_fl, a_, b_) for a_, b_ in zip(A0, B0))
    h_fl = F1[0] == 0
    ni = INV[F1[0]]
    v = mul(F1[1], ni)
    dv = SQ[mul(F1[2], ni)]
    P33_0 = np.where(s_fl, dv, v)
    P33_1 = np.where(s_fl, v, dv)
    hv = np.where(s_fl, P33_0, P33_1)
    hd = np.where(s_fl, P33_1, P33_0)
    n2 = F2[1] ^ mul(hv, F2[0])
    d2 = F2[0]
    e2 = F2[2] ^ mul(SQRT[hd], F2[0])
    C_fl = n2 == 0
    ni2 = INV[n2]
    v2 = mul(d2, ni2)
    dv2 = SQ[mul(e2, ni2)]
    P34_0 = np.where(s_fl, v2, dv2)
    P34_1 = np.where(s_fl, dv2, v2)
    mark_fail(s_fl & C_fl, "terminal_swap_and_C")

    N_cur = np.zeros((36, B), dtype=I32)
    D_cur = np.zeros((36, B), dtype=I32)
    N_cur[0] = np.where(C_fl, 0, P34_0)
    N_cur[1] = np.where(C_fl, 1, P34_1)
    D_cur[0] = mul(P33_0, N_cur[0]) ^ np.where((~C_fl) & s_fl, 1, 0)
    D_cur[1] = mul(P33_0, N_cur[1]) ^ mul(P33_1, N_cur[0]) ^ np.where(h_fl, 1, 0)
    D_cur[2] = mul(P33_1, N_cur[1]) ^ np.where((~C_fl) & (~s_fl), 1, 0) ^ np.where(h_fl, DELTA, 0)

    degD = 2
    for s_idx in range(32, -1, -1):
        kk = kap[slot_node[s_idx]]
        c0, c1 = P[s_idx, 0], P[s_idx, 1]
        newD = np.zeros((degD + 2, B), dtype=I32)
        newD[:degD] ^= mul(kk, N_cur[:degD])
        newD[1:degD + 1] ^= N_cur[:degD]
        newD[2:degD + 2] ^= N_cur[:degD]
        newD[:degD + 1] ^= mul(c0, D_cur[:degD + 1])
        newD[1:degD + 2] ^= mul(c1, D_cur[:degD + 1])
        N_cur[:degD + 1] = D_cur[:degD + 1]
        D_cur[:degD + 2] = newD
        degD += 1

    D_out = D_cur[:36]
    N_out = N_cur[:35]
    mark_fail(D_out[35] == 0, "synth_D35_zero")
    return fail_reason, D_out, N_out, P[0], dict(
        tail_swaps=tail_swaps,
        zero_second_interior=zero_second_interior,
        even_low_weight_passed=int((alive & zero_second_alive_end).sum()),
        s_fl=int((alive & s_fl).sum()),
        h_fl=int((alive & h_fl).sum()),
        C_fl=int((alive & C_fl).sum()),
    )


def verify_congruence_batch(S_in: np.ndarray, D_out: np.ndarray, N_out: np.ndarray, U: list[int]):
    """Exact polynomial-syndrome identity for #76 output (D, N):
    With G = floor(U(X)*S(X)), N = U*P + G*D implies (G*D + N) is divisible by U,
    and P = (G*D + N)/U satisfies D*S = P mod X^-70 (i.e. coefficients X^-1..X^-35
    of D(X)*S(X) vanish, and P has deg < 35). Checking D(X)*S(X) mod X^-70 directly
    AND checking N(z)/U(z) == P(z) mod D(z) verifies every passing lane with 0 roots needed!
    """
    B = S_in.shape[1]
    # 1. Compute D(X)*S(X) coefficients of X^-1..X^-35: sum_{j=0..35} D[j]*S[k+j] = 0 for k=0..34
    for k in range(35):
        acc = np.zeros(B, dtype=I32)
        for j in range(36):
            acc ^= mul(D_out[j], S_in[k + j])
        if acc.any():
            return int(np.count_nonzero(acc))
    # 2. Compute P_rec[m] = coeff of X^m in D(X)*S(X) = sum_{j=m+1..35} D[j]*S[j-1-m], m=0..34
    #    Check G(X)*D(X) + N(X) == U(X)*P_rec(X) at random evaluation points x_eval in GF(4096)
    #    (3 distinct points of degree <= 103 isn't enough? Check at x = 1, 2, 3, ..., 105 or
    #     simply verify U(X)*P_rec(X) + N(X) == G(X)*D(X) at 5 field points? Wait: even faster & 100%
    #     exact: compute G = floor(U*S) and check exact polynomial equality G*D + N == U*P_rec
    #     on ALL 104 coefficients — or evaluate G*D + N - U*P at x=0,1,...; exact polynomial check
    #     is just O(35*69)!)
    # Exact check of coeff 0..34 of (G*D + N) vs (U*P_rec) AND high coeffs:
    # Actually: P_rec has deg <= 34, D has deg 35, U has deg 68, G has deg <= 67.
    # Let's check exact polynomial equality G*D + N == U*P_rec on ALL 103 coefficients!
    P_rec = np.zeros((35, B), dtype=I32)
    for m in range(35):
        acc = np.zeros(B, dtype=I32)
        for j in range(m + 1, 36):
            acc ^= mul(D_out[j], S_in[j - 1 - m])
        P_rec[m] = acc
    G = np.zeros((68, B), dtype=I32)
    for j in range(68):
        acc = np.zeros(B, dtype=I32)
        for r in range(1, 69 - j):
            u = U[j + r]
            if u:
                acc ^= mul(u, S_in[r - 1])
        G[j] = acc
    # Check G*D + N == U*P_rec at all 103 degrees? Fast: pick 4 independent points? No, exact
    # polynomial check on 4 random points would miss nothing only probabilistically; let's check
    # exact polynomial coefficients directly (vectorized over B, super fast)!
    # Even simpler: (U*P_rec)[k] vs (G*D)[k] ^ N[k] for k=0..102:
    # Wait: 68*36 = 2448 ops on (B,) — for B=102400 that's ~1.5s! Totally fast!
    lhs = np.zeros((103, B), dtype=I32)
    lhs[:35] = N_out
    for j in range(36):
        dj = D_out[j]
        for k in range(68):
            lhs[j + k] ^= mul(dj, G[k])
    for j in range(69):
        uj = U[j]
        if uj:
            lhs[j:j + 35] ^= mul(uj, P_rec)
    return int(np.count_nonzero(lhs.any(axis=0)))


def poly_mod_quad_vec(p, d):
    r = p.copy()
    for i in range(len(r) - 1, 1, -1):
        c = r[i]
        r[i - 1] ^= c
        r[i - 2] ^= mul(d, c)
    return r[:2]


def poly_divmod_quad_vec(p, d):
    r = p.copy()
    q = np.zeros((len(r) - 2, r.shape[1]), dtype=I32)
    for i in range(len(r) - 1, 1, -1):
        c = r[i]
        q[i - 2] = c
        r[i - 1] ^= c
        r[i - 2] ^= mul(d, c)
    return q, r[:2]


def check_r30_s3_pivots(D_out: np.ndarray, order=R30_S3_ORDER):
    B = D_out.shape[1]
    a = SQRT[D_out[1::2]]
    v = SQRT[D_out[::2]]
    reason = ["ok"] * B
    alive = np.ones(B, dtype=bool)

    def fail(m, tag):
        nonlocal alive
        hit = alive & m
        if hit.any():
            for idx in np.flatnonzero(hit):
                reason[int(idx)] = tag
            alive = alive & (~hit)

    fail(a[17] == 0, "s3_outer_a17_zero")
    gamma = mul(v[17], INV[a[17]])
    b = v[:17] ^ mul(gamma, a[:17])

    for lvl, d in enumerate(order):
        ra = poly_mod_quad_vec(a, d)
        rb = poly_mod_quad_vec(b, d)
        rb_zero = (rb[0] == 0) & (rb[1] == 0)
        if lvl == 7:
            fail(rb_zero & (b[2] == 0), "s3_last_b_zero")
            fail(rb_zero & (ra[0] == 0) & (ra[1] == 0), "s3_last_ra_zero")
            den = SQ[rb[0]] ^ mul(rb[0], rb[1]) ^ mul(d, SQ[rb[1]])
            inv_den = INV[den]
            r0 = mul(mul(ra[0], rb[0] ^ rb[1]) ^ mul(d, mul(ra[1], rb[1])), inv_den)
            r1 = mul(mul(ra[0], rb[1]) ^ mul(ra[1], rb[0]), inv_den)
            num = a.copy()
            num[:-1] ^= mul(r0, b)
            num[1:] ^= mul(r1, b)
            c, rem = poly_divmod_quad_vec(num, d)
            assert not (rem[:, alive & (~rb_zero)]).any()
            rc = poly_mod_quad_vec(c, d)
            fail((~rb_zero) & (rc[0] == 0) & (rc[1] == 0), "s3_div2_7")
            den2 = SQ[rc[0]] ^ mul(rc[0], rc[1]) ^ mul(d, SQ[rc[1]])
            inv_den2 = INV[den2]
            q0 = mul(mul(rb[0], rc[0] ^ rc[1]) ^ mul(d, mul(rb[1], rc[1])), inv_den2)
            q1 = mul(mul(rb[0], rc[1]) ^ mul(rb[1], rc[0]), inv_den2)
            num2 = b.copy()
            num2[:-1] ^= mul(q0, c)
            num2[1:] ^= mul(q1, c)
            e, rem2 = poly_divmod_quad_vec(num2, d)
            assert not (rem2[:, alive & (~rb_zero)]).any()
            fail((~rb_zero) & (e[0] == 0), "s3_leaf")
            break
        fail(rb_zero, f"s3_div1_{lvl}")
        den = SQ[rb[0]] ^ mul(rb[0], rb[1]) ^ mul(d, SQ[rb[1]])
        inv_den = INV[den]
        r0 = mul(mul(ra[0], rb[0] ^ rb[1]) ^ mul(d, mul(ra[1], rb[1])), inv_den)
        r1 = mul(mul(ra[0], rb[1]) ^ mul(ra[1], rb[0]), inv_den)
        num = a.copy()
        num[:-1] ^= mul(r0, b)
        num[1:] ^= mul(r1, b)
        c, rem = poly_divmod_quad_vec(num, d)
        assert not (rem[:, alive]).any()
        rc = poly_mod_quad_vec(c, d)
        fail((rc[0] == 0) & (rc[1] == 0), f"s3_div2_{lvl}")
        den2 = SQ[rc[0]] ^ mul(rc[0], rc[1]) ^ mul(d, SQ[rc[1]])
        inv_den2 = INV[den2]
        q0 = mul(mul(rb[0], rc[0] ^ rc[1]) ^ mul(d, mul(rb[1], rc[1])), inv_den2)
        q1 = mul(mul(rb[0], rc[1]) ^ mul(rb[1], rc[0]), inv_den2)
        num2 = b.copy()
        num2[:-1] ^= mul(q0, c)
        num2[1:] ^= mul(q1, c)
        e, rem2 = poly_divmod_quad_vec(num2, d)
        assert not (rem2[:, alive]).any()
        a, b = c, e
    return reason


def moments_vec(roots: list[int], amps: list[int]) -> np.ndarray:
    w = np.array([smul(x, e) for x, e in zip(roots, amps)], dtype=I32)
    rx = np.array(roots, dtype=I32)
    out = np.zeros(70, dtype=I32)
    for j in range(70):
        out[j] = int(np.bitwise_xor.reduce(w)) if len(w) else 0
        w = mul(rx, w)
    return out


def verify_amplitudes_at_roots(D_col, N_col, roots_orig, amps_orig, orientation: str, U_eval):
    Dp = np.zeros(35, dtype=I32)
    Dp[::2] = D_col[1::2]
    for x, e in zip(roots_orig, amps_orig):
        if orientation == "orig":
            pt = x
            want = smul(smul(x, int(U_eval[x])), e)
        elif orientation == "rev":
            pt = sinv(x)
            z70 = power(pt, 70)
            want = smul(smul(int(U_eval[pt]), sinv(z70)), e)
        else:
            z = sinv(x)
            pt = smul(z, z)
            z140 = power(pt, 70)
            want = smul(smul(int(U_eval[pt]), sinv(z140)), smul(e, e))
        dv = dpv = nv = 0
        for c in reversed(D_col):
            dv = smul(dv, pt) ^ int(c)
        for c in reversed(Dp):
            dpv = smul(dpv, pt) ^ int(c)
        for c in reversed(N_col):
            nv = smul(nv, pt) ^ int(c)
        assert dv == 0 and dpv != 0 and smul(nv, sinv(dpv)) == want


def build_challenge_13():
    fresh = load_json(LAB / "free_width_arch_28/receipts/fresh.json")["VERIFIED"]["cases"]
    sing = load_json(LAB / "free_width_arch_28/receipts/singular.json")["VERIFIED"]["construction"]
    blind = load_json(LAB / "free_width_arch_28/receipts/order_samples.json")["VERIFIED"]["cohorts"]["blind"]["examples"]
    locked = load_json(LAB / "free_width_arch_28/receipts/fixed_order.json")["VERIFIED"]["cohorts"]["locked"]["examples"]
    cases = []
    for r in fresh:
        cases.append((f"fresh_{r['row']}", r["roots"], r["amplitudes"], r["weight"]))
    for i, r in enumerate(sing):
        cases.append((f"singular_{i}_w{r['weight']}", r["original_points"], r["amplitudes"], r["weight"]))
    for r in blind:
        pts = r["roots"]
        cases.append((f"blind_{r['row']}", pts, list(range(1, len(pts) + 1)), r["weight"]))
    for r in locked:
        pts = r["roots"]
        cases.append((f"locked_{r['row']}", pts, list(range(1, len(pts) + 1)), r["weight"]))
    assert len(cases) == 13
    raw = np.stack([moments_vec(pts, amps) for _, pts, amps, _ in cases], axis=1)
    return cases, raw


def build_synthetic_648():
    out = []
    for m in range(1, 36):
        x = np.arange(1, m + 1, dtype=I32)[:, None]
        diff = x ^ x.T
        np.fill_diagonal(diff, 1)
        slope = np.ones_like(x)
        for col in diff.T:
            slope = mul(slope, col[:, None])
        q = SQ[x] ^ x ^ DELTA
        powers = [np.ones_like(x)]
        for _ in range(35):
            powers.append(mul(powers[-1], q))
        powers = np.hstack([powers[k] for e in range((m + 1) // 2) for k in (35 - e, 36 - m + e)])
        w = mul(x, INV[mul(mul(slope, x), powers)])
        s = np.zeros((70, w.shape[-1]), dtype=I32)
        for j in range(70):
            s[j] = np.bitwise_xor.reduce(w, axis=0)
            w = mul(x, w)
        out.append(s)
    return SQRT[np.hstack(out)[::-1]]


def build_barriers_and_witnesses(raw13: np.ndarray, extract_fn):
    """1. Slot-0 non-locality witness between #76 P0 and R30 natural digit t0.
       2. Full-weight m=35 RS interior double-node zero-pivot witness (2-jet barrier).
    """
    tbl = build_76_tables()
    # Non-locality witness: take two distinct weight-35 supports and scale amplitudes
    # so they share the EXACT SAME R30 natural slot-0 digit t0 (or same #76 P0),
    # then observe the other slot-0 digit differs!
    rootsA = list(range(1, 36))
    rootsB = list(range(2, 37))
    ampsA = [1] * 35
    ampsB = [1] * 35
    rawA = moments_vec(rootsA, ampsA)[:, None]
    rawB = moments_vec(rootsB, ampsB)[:, None]
    # Scale all amplitudes of B by a scalar in GF(4096) doesn't match a 24-bit K element;
    # instead, adjust two amplitudes of B linearly so t0_B == t0_A (solving 2x2 over GF(4096)
    # on H_30(alpha_0) = sum e_i * coeff_i)!
    q35 = timesq(np.ones((1, 1), dtype=I32), 35)[:, 0]
    # Evaluate H_30(alpha_0) as linear functional of raw_sq_rev = SQ[raw[::-1]]:
    # For a single point x with amp e: raw_sq_rev[j] = e^2 * x^(2*(70-j))
    # H_30(alpha_0) = sum_i e_i^2 * c_30(x_i) in K!
    def eval_H30_alpha0(raw_col):
        u = SQ[raw_col[::-1]]
        H = np.zeros((70, 1), dtype=I32)
        for i, a in enumerate(q35):
            if a and i:
                H[:i, 0] ^= mul(a, u[i - 1::-1, 0])
        # H mod q_0 = (H0, H1)
        r = H[:, 0].copy()
        for i in range(69, 1, -1):
            c = r[i]
            r[i - 1] ^= c
            r[i - 2] ^= smul(DELTA, c)
        return int(r[0]), int(r[1])

    def eval_Y0_76_rev(raw_col):
        y0 = lin_vec(tbl["mat_Y"][0:1], raw_col[::-1])
        return int(y0[0, 0, 0]), int(y0[0, 1, 0])

    target_H = eval_H30_alpha0(rawA)
    # Fix ampsB[2:] = 1, solve for (e0^2, e1^2) so H30_B(alpha_0) == target_H
    base_raw = moments_vec(rootsB[2:], [1] * 33)[:, None]
    b0, b1 = eval_H30_alpha0(base_raw)
    rhs = (target_H[0] ^ b0, target_H[1] ^ b1)
    c0 = eval_H30_alpha0(moments_vec([rootsB[0]], [1])[:, None])
    c1 = eval_H30_alpha0(moments_vec([rootsB[1]], [1])[:, None])
    det = smul(c0[0], c1[1]) ^ smul(c0[1], c1[0])
    assert det != 0
    e0_sq = sdiv(smul(rhs[0], c1[1]) ^ smul(rhs[1], c1[0]), det)
    e1_sq = sdiv(smul(c0[0], rhs[1]) ^ smul(c0[1], rhs[0]), det)
    assert e0_sq != 0 and e1_sq != 0
    ampsB_match = [ssqrt(e0_sq), ssqrt(e1_sq)] + [1] * 33
    rawB_match = moments_vec(rootsB, ampsB_match)[:, None]
    assert eval_H30_alpha0(rawB_match) == target_H
    # Verify exact R30 natural digit t0 matches, while #76 P0 differs!
    tA, _, _, _ = extract_fn(SQ[rawA[::-1]])
    tB, _, _, _ = extract_fn(SQ[rawB_match[::-1]])
    assert tuple(map(int, tA[0, :, 0])) == tuple(map(int, tB[0, :, 0]))
    rA, _, _, P0_A, _ = run_76_batch(rawA[::-1])
    rB, _, _, P0_B, _ = run_76_batch(rawB_match[::-1])
    assert rA == [""] and rB == [""]
    p0A = (int(P0_A[0, 0]), int(P0_A[1, 0]))
    p0B = (int(P0_B[0, 0]), int(P0_B[1, 0]))
    assert p0A != p0B

    # 2-jet triple-pivot witness at full weight m = 35 in #76 S1:
    # Construct weight-35 RS support whose #76 S1 slot-1 (node a=1) first pivot n_1 == 0!
    # At node a=1, n_1 = (1 + P_0(alpha_1) * Y_1) / k0 == 0 iff Y_1 == 1 / P_0(alpha_1) = Y_0(alpha_0)??
    # Wait: even simpler, slot 0 fails iff Y_0 == 0! To force slot 1 (interior double place q_1^2)
    # with Y_0 != 0 and n_1 == 0: choose 35 roots x_1..x_35, set P(X) = q_0(X) * Q_rest(X)??
    # Wait: G_76(alpha_0) = N_76(alpha_0)/D(alpha_0). At node a=1, P_0 = 1/Y_0, and
    # n_1 = (1 + P_0(alpha_1) * Y_1) / k_0 = 0 iff Y_1 = 1 / P_0(alpha_1).
    # For fixed roots x_1..x_35 (m=35), let D = prod(X + x_i).
    # Pick ANY nonzero c0, c1 in GF(4096) for P_0 = c0 + c1 X (so Y_0 = 1/(c0 + c1*alpha_0) != 0,
    # and we require Y_1 = 1/(c0 + c1*alpha_1)!).
    # Both Y_0 = L_0(e) and Y_1 = L_1(e) are GF(4096)-linear in the 35 amplitudes e!
    # Solving the 4x35 linear system (2 eqs for Y_0, 2 eqs for Y_1) over GF(4096) with all e_i != 0
    # produces a genuine weight-35 RS error pattern with Y_0 != 0 AND n_1 == 0!
    xs = list(range(1, 36))
    # Build 4x35 matrix mapping amps e -> (Y_0_lo, Y_0_hi, Y_1_lo, Y_1_hi) in rev orientation
    M4 = np.zeros((4, 35), dtype=I32)
    for idx_x, x in enumerate(xs):
        rm = moments_vec([x], [1])[:, None][::-1]
        y01 = lin_vec(tbl["mat_Y"][:2], rm)  # (2, 2, 1)
        M4[0, idx_x] = y01[0, 0, 0]
        M4[1, idx_x] = y01[0, 1, 0]
        M4[2, idx_x] = y01[1, 0, 0]
        M4[3, idx_x] = y01[1, 1, 0]
    # Desired: P_0(X) = 1 + 0*X => Y_0 = (1, 0) and Y_1 = (1, 0) -> then P_0(alpha_1) = 1, 1 + 1*1 = 0 => n_1 = 0!
    # Check: if P_0 = (1, 0), invY0 = (1, 0) => Y_0 = (1, 0), and p0_a = (1, 0), n_new = (1 + 1*Y_1)/k0 = 0 iff Y_1 = (1, 0)!
    # Pick amps[4:] = 1..31, solve 4x4 on amps[0:4]
    tail_amps = [i + 1 for i in range(31)]
    rhs4 = np.array([1, 0, 1, 0], dtype=I32)
    for j, amp in enumerate(tail_amps):
        rhs4 ^= mul(M4[:, 4 + j], amp)
    # Gaussian elimination on 4x4 submatrix M4[:, :4]
    A4 = M4[:, :4].copy()
    b4 = rhs4.copy()
    for col in range(4):
        piv = col + int(np.flatnonzero(A4[col:, col])[0])
        if piv != col:
            A4[[col, piv]] = A4[[piv, col]]
            b4[[col, piv]] = b4[[piv, col]]
        inv_p = sinv(int(A4[col, col]))
        A4[col] = mul(A4[col], inv_p)
        b4[col] = smul(int(b4[col]), inv_p)
        for row in range(4):
            if row != col and A4[row, col]:
                f = int(A4[row, col])
                A4[row] ^= mul(A4[col], f)
                b4[row] ^= smul(f, int(b4[col]))
    amps_w35_fail = [int(x) for x in b4] + tail_amps
    assert all(a != 0 for a in amps_w35_fail) and len(set(xs)) == 35
    raw_w35_fail = moments_vec(xs, amps_w35_fail)[:, None]
    fail_r, _, _, _, _ = run_76_batch(raw_w35_fail[::-1], first_test=17)
    assert fail_r == ["s1_slot1_zero_pivot"], fail_r
    # Even with first_test=1 (swapping at slot 1), the 2-slot double place q_1^2 cannot absorb a
    # degree-3 jump without losing exactness (verify run_76_batch with first_test=1 fails congruence!):
    fail_r_ft1, D_ft1, N_ft1, _, _ = run_76_batch(raw_w35_fail[::-1], first_test=1)
    cong_err_ft1 = verify_congruence_batch(raw_w35_fail[::-1], D_ft1, N_ft1, tbl["U"]) if fail_r_ft1 == [""] else 1
    assert cong_err_ft1 > 0

    return dict(
        slot0_nonlocality=dict(
            shared_r30_t0=list(map(int, tA[0, :, 0])),
            supportA_p0_76=list(p0A),
            supportB_p0_76=list(p0B),
            equal_r30_t0=True,
            equal_76_p0=False,
        ),
        weight35_interior_double_place_failure=dict(
            weight=35,
            roots_count=35,
            orientation="rev",
            s1_reason_first_test_17=fail_r[0],
            s1_reason_first_test_1=fail_r_ft1[0] or "ok_but_wrong_poly",
            congruence_error_even_if_swapped_at_slot1=int(cong_err_ft1),
        ),
    )


# =============================================================================
# 3. Clean-room R13/R29 Natural-Tape Oracle & Fixtures (from max_sparse/check.py)
# =============================================================================
def zeros(*shape):
    return np.zeros(shape, dtype=I32)


def timesq(a, j=1):
    for _ in range(j):
        z = zeros(len(a) + 2, a.shape[-1])
        z[:-2] ^= KAP_MUL[a]
        z[1:-1] ^= a
        z[2:] ^= a
        a = z
    return a


def qgrid(a):
    t = a.copy()
    for lo in range(0, len(a) - 2, 2):
        for i in range(len(a) - 1, lo + 1, -1):
            t[i - 2] ^= KAP_MUL[t[i]]
            t[i - 1] ^= t[i]
    return t


def poly_prod_vec(a, b):
    if len(a) > len(b):
        a, b = b, a
    z = zeros(len(a) + len(b) - 1, max(a.shape[-1], b.shape[-1]))
    for j, x in enumerate(a):
        z[j:j + len(b)] ^= mul(x, b)
    return z


def digmul(x, y):
    a, b = x
    c, d = y
    ac = mul(a, c)
    return np.stack((ac ^ KAP_MUL[mul(b, d)], ac ^ mul(a ^ b, c ^ d)))


def diginv(x):
    a, b = x
    n = SQ[a] ^ mul(a, b) ^ KAP_MUL[SQ[b]]
    assert n.all()
    return mul(np.stack((a ^ b, b)), INV[n])


def first_nz(m):
    return np.where(m.any(0), m.argmax(0), len(m))


def groups(x):
    for k in np.unique(x):
        yield int(k), np.flatnonzero(x == k)


@cache
def qpow35():
    return timesq(np.ones((1, 1), dtype=I32), 35)[:, 0]


def extract_r13(s):
    n = s.shape[1]
    p = qpow35()
    H = zeros(70, n)
    for i, a in enumerate(p):
        if a and i:
            H[:i] ^= mul(a, s[i - 1::-1])
    U = qgrid(H).reshape(35, 2, n)
    V = zeros(35, 2, n)
    V[0, 0] = 1
    T = zeros(35, 2, n)
    pos = zeros(n)
    hist = Counter()
    for i in range(35):
        L = 35 - i
        ids = np.flatnonzero(pos == i)
        if not len(ids):
            continue
        for e, loc in groups(first_nz(U[:L, :, ids].any(1))):
            if e == L:
                continue
            k = ids[loc]
            r = e + 1
            h = 2 * e + 1
            assert h <= L
            W = U[e:L, :, k]
            b = V[:L - e, :, k].copy()
            inv = diginv(W[0])
            for j in range(r):
                d = digmul(b[j], inv)
                T[i + e + j, :, k] = d.T
                b[j:] ^= digmul(W[:len(b) - j].transpose(1, 0, 2), d[:, None]).transpose(1, 0, 2)
                b[j + 1:, 0] ^= mul(W[:len(b) - j - 1, 1], d[1])
                assert not b[j].any()
            U[:L - h, :, k] = b[r:]
            V[:L - h, :, k] = W[:L - h]
            hist[h] += len(k)
            pos[k] += h
    return T, H, pos, hist


def oracle_r29(T):
    n = T.shape[-1]
    pos = zeros(n)
    end = zeros(35, n)
    zipT = zeros(35, 2, n)
    for i in range(35):
        ids = np.flatnonzero(pos == i)
        if len(ids):
            for e, loc in groups(first_nz(T[i:, :, ids].any(1))):
                if e == 35 - i:
                    continue
                k = ids[loc]
                j = i + 2 * e
                assert j < 35
                end[j, k] = e + 1
                pos[k] = j + 1
                zipT[i:j + 1:2, :, k] = T[i + e:j + 1, :, k]
    a = np.flatnonzero(pos > 0)
    assert (end[pos[a] - 1, a] > 0).all()
    D = zeros(36, n)
    A = zeros(35, n)
    D[35 - pos, np.arange(n)] = 1
    for j in reversed(range(35)):
        for r, k in groups(end[j]):
            if not r:
                continue
            e = r - 1
            m = 34 - j
            digit = T[j - e:j + 1, :, k]
            d = digit[-1]
            for u in digit[-2::-1]:
                d = timesq(d)
                d[:2] ^= u
            f = D[:m + 1, k]
            g = A[:m, k]
            D[:m + 2 * r, k] = timesq(g, r) ^ poly_prod_vec(f, d)
            A[:m + 2 * r - 1, k] = timesq(f, e)
    return zipT, np.vstack((D, A)), pos, end


def moments_batch(x, v):
    x = np.asarray(x, dtype=I32)
    v = np.asarray(v, dtype=I32)
    a = zeros(70, v.shape[1])
    for i in range(70):
        v = mul(x, v)
        a[i] = np.bitwise_xor.reduce(v, axis=0)
    return a.T


def collision_r29():
    x = np.arange(1, 4096, dtype=I32)
    q = SQ[x] ^ x ^ DELTA
    for b in range(2, 4096):
        w = mul(b, x)
        l = q ^ w
        u = SQ[q] ^ w
        z = np.flatnonzero((np.bincount(l, minlength=4096) == 2) & (np.bincount(u, minlength=4096) == 4))
        if len(z):
            break
    assert len(z)
    a = int(z[0])
    rows = []
    cases = []
    for p, d in [(l, 1 ^ b), (u, b)]:
        roots = x[p == a]
        den = [pm(pm(i, d), power(pm(i, i) ^ i ^ DELTA, 35)) for i in roots.tolist()]
        amp = mul(mul(b, roots) ^ a, INV[den])
        assert amp.all()
        rows.append(moments_batch(roots[:, None], amp[:, None])[:, ::-1])
        cases.append(dict(length=len(roots), z=roots.tolist(), reversed_amplitudes=amp.tolist()))
    return np.vstack(rows), dict(d0=1, A=[a, b], examples=cases)


def directed_tapes_r29():
    rng_a = np.random.default_rng(763029)
    cases = []
    for m in range(36):
        cases.append([1] * m)
        if 3 <= m:
            for j in sorted({0, (m - 3) // 2, m - 3}):
                cases.append([1] * j + [3] + [1] * (m - 3 - j))
        if 6 <= m:
            cases.append([3, 3] + [1] * (m - 6))
    cases.append([3, 3])
    for _ in range(1500):
        m = int(rng_a.integers(1, 36))
        c = []
        while m:
            h = 2 * int(rng_a.integers(0, min((m - 1) // 2, 1) + 1)) + 1
            c.append(h)
            m -= h
        cases.append(c)
    n = len(cases)
    a0 = zeros(35, 2, n)
    for col, c in enumerate(cases):
        j = 0
        for h in c:
            e = h // 2
            y = rng_a.integers(0, 4096, (e + 1, 2), dtype=I32)
            y[~rng_a.integers(0, 2, e + 1).astype(bool)] = 0
            if col % 3 == 0:
                y[:] = 0
            if not y[0].any():
                y[0, col % 2] = 1
            if j + h == sum(c) and not y[-1, 1]:
                y[-1, 1] = 1
            a0[j + e:j + h, :, col] = y
            j += h

    rng = np.random.default_rng(763129)
    blocks = []
    for m in range(36):
        for i in range(m - 2):
            for d1 in (0, 1, 1 << 12, 0xDAAAED):
                a = np.zeros((35, 2), dtype=I32)
                a[:m] = rng.integers(1, 4096, (m, 2), dtype=I32)
                a[i] = 0
                a[i + 2] = [d1 & 4095, d1 >> 12]
                blocks.append(a)
        a = np.zeros((35, 2), dtype=I32)
        a[:m, 0] = 1
        for i in range(0, m - 2, 3):
            a[i] = a[i + 2] = 0
        blocks.append(a)
    return np.concatenate([a0, np.stack(blocks, axis=2)], axis=2)


@cache
def pad_family():
    sub = [x for x in range(4096) if power(x, 64) == x]
    s4 = [x for x in sub if power(x, 4) == x]
    s8 = [x for x in sub if power(x, 8) == x]
    y = next(x for x in sub if x not in s8)
    coset = lambda c: min(c ^ t for t in sub)
    invalid = {coset(c) for c in (3092, 4045, 4033, 3890, 2089, 3639, 3133, 2502)}
    seeds = sorted({coset(c) for c in range(4096) if gf_trace12(c)} - invalid)
    groups_f = tuple(
        tuple(s ^ v for v in grp)
        for s, grp in zip(seeds, ([0], [0, 1], s4, s8, s8 + [x ^ y for x in s8]))
    )
    assert len(set(v for g in groups_f for v in g)) == 31 and groups_f[0] == (DELTA,)
    return groups_f


@cache
def padding_poly(h: int, twisted: bool):
    a = np.array([0, 1] if h & 1 else [1], dtype=I32)[:, None]
    for j, roots in enumerate(pad_family(), 1):
        if (h >> j) & 1:
            for c in roots:
                a = poly_prod_vec(a, np.array([c, 1, 1], dtype=I32)[:, None])
    if twisted:
        a = SQ[a]
    assert len(a) == h + 1 and a[-1, 0] == 1
    return tuple(map(int, a[:, 0]))


def oracle_pad(y, m):
    out = zeros(*y.shape)
    for h, k in groups(35 - m):
        assert not y[:h, k].any() and not y[36:36 + h, k].any()
        a = np.array(padding_poly(h, False), dtype=I32)[:, None]
        out[:36, k] = poly_prod_vec(a, SQRT[y[h:36, k]])
        if h < 35:
            out[36:, k] = poly_prod_vec(a, SQRT[y[36 + h:, k]])
    return out


# =============================================================================
# 4. Exact Bit-Plane Gate Simulator + Clean-Room Primitives:
#    narrow19 (19 T), phase_inverse_six (4 T), lift64 (63 T), inv12_64 (64 T),
#    npdiv24_880 (338 T), and cells_fused_876 / 877
# =============================================================================
def pack_planes(a: np.ndarray) -> list[int]:
    return [
        int.from_bytes(np.packbits((x >> i) & 1, bitorder="little"), "little")
        for x in a.T
        for i in range(12)
    ]


def flat(w):
    return [v for u in w for v in u]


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


def scale12(x, c: int):
    return x if c == 1 else linear_cols(x, cols12(c))


def unit3_planes(x):
    z = [0] * 3
    for a, b in inv3_anf():
        p = reduce(int.__and__, [x[i] for i in a])
        for j in b:
            z[j] ^= p
    return z


def bar_planes(x):
    k = len(x) // 2
    return [a ^ b for a, b in zip(x[:k], x[k:])] + x[k:]


class Sim:
    def __init__(self, a: np.ndarray, budget: int):
        self.n = len(a)
        self.one = (1 << self.n) - 1
        w0 = a.shape[1] * 12
        self.v = pack_planes(a) + [0] * (budget - w0)
        self.cap = budget
        self.spare = set(range(w0, budget))
        self.peak = w0
        self.localpeak = w0
        self.T = 0
        self.H = 0
        self.open = 0
        self.pairs = 0
        self.phase = 0
        self.count = Counter()
        self.stage = ""
        self.maxopen = 0
        self.deferred = {}

    @property
    def live(self) -> int:
        return self.cap - len(self.spare)

    def alloc(self, n: int) -> list[int]:
        assert len(self.spare) >= n, (self.stage, self.live, n, self.cap)
        a = [self.spare.pop() for _ in range(n)]
        assert all(not self.v[i] for i in a)
        self.peak = max(self.peak, self.live)
        self.localpeak = max(self.localpeak, self.live)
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

    def ccx(self, u: int, v: int, t: int):
        assert u != v and u != t and v != t
        self.v[t] ^= self.v[u] & self.v[v]
        self.charge(1)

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

    def probe(self, reg, want):
        expected = pack_planes(want)
        assert self.get(flat(reg)) == expected
        x = flat(reg)
        assert len(x) == len(set(x)) == 852 and not self.spare.intersection(x)
        for i in range(0, len(x), 5):
            self.phase ^= self.v[x[i]] & self.v[x[(i + 127) % 852]]
        ref = red(expected[i] & expected[(i + 127) % 852] for i in range(0, 852, 5))
        assert ref == self.phase
        return ref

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
    c = DELTA if k == 12 else tower(2 * k)[2]
    a, b = s.get(x[:k]), s.get(x[k:])
    p = fields_mul(a, b)
    return [u ^ v ^ w for u, v, w in zip(p, linear_cols(a, sqcols(k, 1)), linear_cols(b, sqcols(k, c)))]


def norm_alloc(s: Sim, x):
    y = s.alloc(len(x) // 2)
    s.add(y, norm_form(s, x))
    s.charge(len(tensor(len(y))))
    return y


# ---- Clean-room narrow19 (19-T, 6 work qubits, GF(64) deferred inv0) ----
@cache
def _narrow19_plan():
    """Clean-room derivation of the 19-T, 6-work-qubit GF(64) inv0 schedule
    (source76/narrow19.py + kernel19.py, Apache-2.0) over GF(8) [0xB], delta=5."""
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
    assert [lin64(signals, o) ^ prod[0] ^ prod[j + 1] for j, o in enumerate(OFFSET)] == [
        a[0], a[0] ^ a[1], a[0] ^ a[2]
    ]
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
            assert not (mask & 3)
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
    assert rows_end == [42, 45, 54]
    end_terms = tuple(
        (i, i << 3, sum((((t >> (i - 2)) & 1) << j) for j, t in enumerate(rows_end)))
        for i in range(3, 8)
    )
    raw_terms = tuple((i, j, 1 << k) for k, (i, j) in enumerate(pairs))
    return raw_terms, tuple(norm_mat), tuple(steps), end_terms


def narrow19(s: Sim, x: list[int], drop_payment: bool = False):
    """Exact clean-room narrow19 (19 T, <=6 work qubits) for GF(64) deferred inv0."""
    assert len(x) == 6
    raw_terms, norm_mat, steps, end_terms = _narrow19_plan()
    old_T = s.T
    s.conj(x, True)
    aux = s.alloc(6)
    q = x + aux  # 12 live wires
    s.emit_mixed(x, aux, raw_terms)  # 6 T
    s.apply_rows(q, norm_mat)

    kind, mat0, _ = steps[0]
    assert kind == "retire" and mat0[-2:] == (1, 2)
    s.apply_rows(q, mat0)
    m_first = s.hmr(q[10:])  # releases 2 wires -> 10 live
    records = [([m_first[0]], 0, 1), ([m_first[1]], 0, 2)]
    q = q[:10]

    # 3-bit inv0 on q[4:7] (3 T)
    s.set(q[4:7], unit3_planes(s.get(q[4:7])))
    s.charge(3)

    for step in steps[1:]:
        kind = step[0]
        if kind == "append":
            _, l, r, t = step
            assert t == len(q) and t < 12
            w_new = s.new()
            s.emit_mixed(q, [w_new], [(l, r, 1)])  # 1 T
            q.append(w_new)
        elif kind == "replace":
            _, mat, mask = step
            assert len(mat) == len(q)
            s.apply_rows(q, mat)
            s.emit_mixed(q[:2], q[2:], [(1, 2, mask >> 2)])  # 1 T
        else:
            _, mat, erase = step
            assert len(mat) == len(q)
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
                if drop_payment and (paid or xmask):
                    paid ^= s.one
                    drop_payment = False
                if xmask:
                    records.append((m, paid, xmask))
                else:
                    s.pay(m, [paid])
            if k_er:
                q = q[:-k_er]

    # Live state is len(q) == 10: (a*W [0..2], b [3..5], W [6..8], P2 [9]).
    # Need 2 more clean wires for out3 = (q[9], w10, w11) with swap(q[9], w10)
    assert len(q) == 10
    w10, w11 = s.alloc(2)
    out3 = [w10, q[9], w11]  # matches swap(q[9], q[10]) on (q[9], q[10], q[11])!
    s.emit_mixed(q[3:9], out3, end_terms)  # 5 T
    s.swap(q[3:6], out3)
    m_hi = s.hmr(out3)  # 3 bits = x_tower[3..5], releases 3 wires -> 9 live
    for idx_b in range(3):
        records.append(([m_hi[idx_b]], 0, 1 << (3 + idx_b)))
    # Now q[0..2] = a*W, q[3..5] = b*W, q[6..8] = W = N_3(a, b)^-1 = N_3(inv(x))!
    # Final conjugation: a <- a + b (so x = ((a+b)W, bW) = inv0(x) in tower basis!)
    for i in range(3):
        s.cx(q[3 + i], q[i])
    # Erase W = q[6:9] against N_3(x_new) (0 T, pure HMR quadratic payment!)
    w_reg = q[6:9]
    s.pay(s.hmr(w_reg), norm_form(s, q[:6]))
    # Ensure x wire list still equals q[:6]
    assert q[:6] == x
    s.conj(x, False)
    assert s.T - old_T == 19, s.T - old_T
    return records


def settle_narrow19(s: Sim, records, x_orig_poly: list[int]):
    """Pay every deferred HMR measurement from narrow19 against the unchanged
    6-bit tower coordinates of the parent norm x_orig."""
    x_tw = linear_cols(x_orig_poly, tower(6)[0])
    for m, paid, xmask in records:
        val = paid
        for k in bits(xmask):
            val ^= x_tw[k]
        s.pay(m, [val])


# ---- Clean-room 4-T GF(64) inverse-trace phase (scalar_inverse_phase.py) ----
PHASE6_GATES = ((27, 28), (32, 50), (89, 127), (228, 273), (146, 293), (26, 843))
PHASE6_OUTPUT = 3100


@cache
def _phase6_tables():
    # Verify exact 4-AND + 2-CZ certificate over all 64 elements of GF(64) [0x43]
    for v in range(64):
        b = v
        for j, (l, r) in enumerate(PHASE6_GATES):
            b |= (((l & b).bit_count() & 1) & ((r & b).bit_count() & 1)) << (6 + j)
        exp_tr = gf_trace6(power(v, 62, fm6)) if v else 0
        assert ((b & PHASE6_OUTPUT).bit_count() & 1) == exp_tr
    # Dual columns mapping 6-bit tower mask m -> mu in GF(64) s.t. Tr(mu * y) = m . to_tower(y)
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


def _eval_fixed_trace_phase_planes(x6_planes: list[int], corrupt: bool = False) -> int:
    """Evaluate the EXACT 4-AND + 2-CZ circuit on 6 bit-planes (returns phase bit-plane)."""
    sig = list(x6_planes)
    for l, r in PHASE6_GATES[:4]:
        sig.append(planes_xor(sig, bits(l)) & planes_xor(sig, bits(r)))
    ph = 0
    for l, r in PHASE6_GATES[4:]:
        ph ^= planes_xor(sig, bits(l)) & planes_xor(sig, bits(r))
    for j in bits(PHASE6_OUTPUT):
        if j < len(sig):
            ph ^= sig[j]
    if corrupt:
        ph ^= sig[0]
    return ph


def _phys_fixed_trace_phase(s: Sim, x6: list[int], corrupt: bool = False) -> int:
    """Execute the physical 4-CCX (+ 4 clean scratch) fixed_trace_phase circuit on Sim.
    Allocates 4 scratch qubits, computes the 4 ANDs, evaluates the 2 CZs + linear Zs,
    uncomputes the 4 scratch qubits cleanly to 0, and returns the exact phase bit-plane."""
    assert len(x6) == 6
    old_T = s.T
    work = s.alloc(4)
    sig_wires = list(x6) + work
    for j, (l, r) in enumerate(PHASE6_GATES[:4]):
        p = planes_xor(s.get(sig_wires[:6 + j]), bits(l)) & planes_xor(s.get(sig_wires[:6 + j]), bits(r))
        s.v[work[j]] ^= p
        s.charge(1)  # init_and / del_and pair = 1 T (measurement-based uncomputation, 0 extra T!)
    sig_vals = s.get(sig_wires)
    ph = 0
    for l, r in PHASE6_GATES[4:]:
        ph ^= planes_xor(sig_vals, bits(l)) & planes_xor(sig_vals, bits(r))
    for j in bits(PHASE6_OUTPUT):
        if j < len(sig_vals):
            ph ^= sig_vals[j]
    if corrupt:
        ph ^= sig_vals[0]
    # Uncompute 4 work wires (HMR + CZ in physical circuit: 0 extra T, scratch back to 0)
    for j in reversed(range(4)):
        l, r = PHASE6_GATES[j]
        p = planes_xor(s.get(sig_wires[:6 + j]), bits(l)) & planes_xor(s.get(sig_wires[:6 + j]), bits(r))
        s.v[work[j]] ^= p
    s.release(work)
    assert s.T - old_T == 4
    return ph


def phase_inverse_six(s: Sim, c6: list[int], m_child: list[int], corrupt: bool = False):
    """Exact 4-T GF(64) inverse-trace phase repayment on Sim:
    1. Charges exact 4 T and +4 scratch on the live registers c6 via _phys_fixed_trace_phase
       (modeling the single physical 4-T call for the observed nonzero classical mask outcome).
    2. Verifies ALL 6 individual basis mask bits m_child[0..5] via the exact same 4-AND + 2-CZ
       gate network applied to mu(e_j)^{-1} * c6 across all input lanes!
    """
    assert len(c6) == 6 and len(m_child) == 6
    dual = _phase6_tables()
    c_vals = s.get(c6)
    # Physical 4-T execution (with 6-bit classical scale peak check: max(6,4)=6 scratch <= spare!)
    # Verify +6 scratch fits for dynamic classical_scale (0 T), then run physical 4-T circuit (+4 scratch)
    tmp_chk = s.alloc(6)
    s.release(tmp_chk)
    ph_phys = _phys_fixed_trace_phase(s, c6, corrupt=corrupt)
    assert ph_phys == _eval_fixed_trace_phase_planes(c_vals, corrupt=corrupt)
    # Evaluate exact gate-level phase for all 6 independent HMR basis masks e_0..e_5
    paid_6 = []
    for j in range(6):
        mu_inv = power(dual[j], 62, fm6)
        cols = tuple(fm6(mu_inv, 1 << k) for k in range(6))
        scaled = linear_cols(c_vals, cols)
        paid_6.append(_eval_fixed_trace_phase_planes(scaled, corrupt=(corrupt and j == 0)))
    s.pay(m_child, paid_6)


# ---- Clean-room inv12_64 (64 T, 12 scratch) and lift64 (63 T, 13 scratch) ----
def inv12_64(s: Sim, x: list[int]):
    """In-place GF(4096) deferred inv0 in 64 T (15+19+30) and 12 scratch, keeping wire IDs of x."""
    assert len(x) == 12
    old_T = s.T
    s.conj(x, True)
    c6 = norm_alloc(s, x)  # 15 T (+6 Q)
    recs = narrow19(s, c6)  # 19 T (+6 Q -> peak +12 Q)
    settle_narrow19(s, recs, norm_form(s, x))
    a, b = x[:6], x[6:]
    for i in range(6):
        s.cx(b[i], a[i])
    tmp = s.alloc(6)
    s.product(a, c6, tmp)  # 15 T (+6 Q -> peak +12 Q)
    s.swap(a, tmp)
    ma = s.hmr(tmp)  # releases 6
    tmp = s.alloc(6)
    s.product(b, c6, tmp)  # 15 T (+6 Q -> peak +12 Q)
    s.swap(b, tmp)
    mb = s.hmr(tmp)  # releases 6
    s.pay(s.hmr(c6), norm_form(s, x))  # 0 T, releases 6
    s.conj(x, False)
    assert s.T - old_T == 64, s.T - old_T
    # Entry masks in tower basis: ma = a_orig + b_orig, mb = b_orig -> a_orig = ma ^ mb
    return [u ^ v for u, v in zip(ma, mb)], mb


@cache
def _lift64_plan():
    """Clean-room derivation of 63-T, 13-scratch GF(4096) deferred inv0 (source76/lift64.py)."""
    # 15-term GF(64) tensor grouped into 5 GF(4) places of 3 Karatsuba terms each
    tm = tensor_masks(6)
    assert len(tm) == 15
    # Verify each triple has a^b == c and u^v == t
    norm_rows = []
    for a, w in tm:
        norm_rows.append((a, a << 6, w))
    j = min(range(5), key=lambda idx: sum((t[2] & 63).bit_count() for t in norm_rows[3 * idx:3 * idx + 3]))
    a, b, c = [x for x, _, _ in norm_rows[3 * j:3 * j + 3]]
    t, u, v = [z & 63 for _, _, z in norm_rows[3 * j:3 * j + 3]]
    assert (a ^ b) == c and (u ^ v) == t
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
    # Complete invertible 6-bit basis starting with column t
    basis = [t]
    for k in range(6):
        cand = 1 << k
        # Check linear independence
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
    assert len(basis) == 6
    return tuple(norm_t), tuple(first_t), tuple(second_t), nc, lc, tuple(basis)


def inv12_lift63(s: Sim, x: list[int]):
    """In-place GF(4096) deferred inv0 in 63 T (15+19+14+15) and 13 scratch qubits."""
    assert len(x) == 12
    old_T = s.T
    norm_t, first_t, second_t, nc, lc, basis_cols = _lift64_plan()
    s.conj(x, True)
    A, B = x[:6], x[6:]
    mem = s.alloc(7)  # +7 Q
    w = mem[:6]
    # Add norm squares + nc linear term into mem
    d6 = tower(12)[2]
    s.add(w, linear_cols(s.get(A), sqcols(6, 1)))
    s.add(w, linear_cols(s.get(B), sqcols(6, d6)))
    av = s.get(A)
    mv = s.get(mem)
    for i in range(6):
        for bit in bits(nc[i]):
            mv[bit] ^= av[i]
    s.set(mem, mv)
    s.emit_mixed(x, mem, norm_t)  # 15 T
    recs = narrow19(s, w)  # 19 T (+6 Q -> peak +13 Q!)
    settle_narrow19(s, recs, norm_form(s, x))
    tmp = [mem[6]] + s.alloc(5)  # +5 Q -> 6+6 = +12 Q
    # Map mem[6] (bit 0 of tmp) -> bit 0 along column t via basis_cols
    s.set(tmp, linear_cols(s.get(tmp), basis_cols))
    s.add(tmp, linear_cols(s.get(A), lc))
    s.emit_mixed(x + w, tmp, first_t)  # 14 T
    s.swap(A, tmp)
    ma = s.hmr(tmp)  # releases 6 -> +6 Q (w only)
    tmp = s.alloc(6)  # +6 Q -> +12 Q
    s.add(tmp, linear_cols(s.get(B), lc))
    s.emit_mixed(B + w, A + tmp, second_t)  # 15 T
    s.swap(B, tmp)
    mb = s.hmr(tmp)  # releases 6
    for i in range(6):
        s.cx(B[i], A[i])
    s.pay(s.hmr(w), norm_form(s, x))  # 0 T, releases 6
    s.conj(x, False)
    assert s.T - old_T == 63, s.T - old_T
    return ma, mb


def settle_inv12_masks(s: Sim, ma, mb, src24: list[int]):
    """Pay 12-bit tower-basis entry masks (ma, mb) against N_12(src24)."""
    n_tw = linear_cols(norm_form(s, src24), tower(12)[0])
    s.pay(ma, n_tw[:6])
    s.pay(mb, n_tw[6:])


# ---- Clean-room npdiv24_880 (338 T, +24 scratch, zero-safe 0/0=0) ----
def npdiv24_880(s: Sim, src: list[int], val: list[int], earlier=None, drop_tag: str = ""):
    """Norm-preserving GF(2^24) division val <- val / src in 338 T and +24 scratch.
    Zero-safe: maps 0/0 -> 0 and 0/src -> 0 with exact HMR phase payments.
    Optional earlier=(u_reg, old_u_masks, inv_norm_mask) settles a prior same-divisor
    division's deferred masks at 0 extra T (used by cells_fused_876/877).
    Breakdown: 99 (conj*val) + 42 (N12) + 84 (conj6*val) + 15 (N6) + 19 (narrow19)
               + 60 (4x15 quarters) + 15 (N6) + 4 (phase_inverse_six) = 338 T.
    """
    assert len(src) == len(val) == 24
    old_T = s.T
    # 1. val <- conj(src) * val (99 T, +24 Q)
    tmp24 = s.alloc(24)
    s.add(tmp24, fields_mul(bar_planes(s.get(src)), s.get(val)))
    s.charge(99)
    s.swap(tmp24, val)
    m_prod = s.hmr(tmp24)
    # 2. N = N_12(src) (42 T, +12 Q)
    N = norm_alloc(s, src)
    # 3. N <- conj_6(N) [linear], scale both 12-bit halves of val (84 T, +12 Q -> peak +24 Q)
    s.conj(N, True)
    for i in range(6):
        s.cx(N[6 + i], N[i])
    s.conj(N, False)
    scaled = []
    for half in (val[:12], val[12:]):
        t12 = s.alloc(12)
        s.product(half, N, t12)  # 42 T
        s.swap(half, t12)
        scaled.append((s.hmr(t12), half))
    # Restore N to tower basis (N_lo, N_hi)
    s.conj(N, True)
    for i in range(6):
        s.cx(N[6 + i], N[i])
    # 4. child = inv0(N_6(N)) (15 + 19 = 34 T, peak +12 + 6 + 6 = +24 Q)
    child = norm_alloc(s, N)  # 15 T (+6 Q -> +18 Q)
    n19_recs = narrow19(s, child, drop_payment=(drop_tag == "narrow19"))  # 19 T (+6 Q -> +24 Q!)
    settle_narrow19(s, n19_recs, norm_form(s, N))
    if earlier is not None:
        u_reg, old_u, im = earlier
        # Pay im (12 bits = 1/N in poly basis) against from_tower(((N_lo+N_hi)*child, N_hi*child)) (0 T!)
        n_vals = s.get(N)
        c_vals = s.get(child)
        lo_bar = [a ^ b for a, b in zip(n_vals[:6], n_vals[6:])]
        inv_tw = fields_mul(lo_bar, c_vals) + fields_mul(n_vals[6:], c_vals)
        inv_poly = linear_cols(inv_tw, tower(12)[1])
        if drop_tag == "earlier_im":
            inv_poly[0] ^= s.one
        s.pay(im, inv_poly)
    # 5. Four 6-bit quarters of val (in GF(4096)/GF(64) tower basis) *= child (60 T, +6 Q -> +24 Q)
    qm = []
    for half in (val[:12], val[12:]):
        s.conj(half, True)
        for q6 in (half[:6], half[6:]):
            t6 = s.alloc(6)
            s.product(q6, child, t6)  # 15 T
            s.swap(q6, t6)
            qm.append((s.hmr(t6), q6))
        s.conj(half, False)
    # 6. HMR child in GF(64) tower basis; recompute c6 = N_6(N) (15 T) + phase_inverse_six (4 T)
    s.conj(child, True)
    m_child = s.hmr(child)  # releases 6 -> +12 Q
    c6 = norm_alloc(s, N)  # 15 T (+6 Q -> +18 Q)
    phase_inverse_six(s, c6, m_child, corrupt=(drop_tag == "phase6"))  # 4 T (+4/+6 Q -> <= +24 Q!)
    # Pay 4 quarter masks against c6 * q6 (0 T)
    c6_vals = s.get(c6)
    k = 0
    for half in (val[:12], val[12:]):
        s.conj(half, True)
        for q6 in (half[:6], half[6:]):
            marks, _ = qm[k]
            want_q = fields_mul(s.get(q6), c6_vals)
            if drop_tag == "quarter" and k == 0:
                want_q[0] ^= s.one
            s.pay(marks, want_q)
            k += 1
        s.conj(half, False)
    # Erase c6 against N_6(N) (0 T)
    s.pay(s.hmr(c6), norm_form(s, N))  # releases 6 -> +12 Q
    # 7. Restore N to poly basis; pay scaled masks & optional earlier old_u masks; erase N (0 T)
    s.conj(N, False)
    n_poly = s.get(N)
    for marks, half in scaled:
        s.pay(marks, fields_mul(s.get(half), n_poly))
    if earlier is not None:
        u_reg, old_u, _ = earlier
        for marks, half in zip(old_u, (u_reg[:12], u_reg[12:])):
            want_u = fields_mul(s.get(half), n_poly)
            if drop_tag == "earlier_u":
                want_u[0] ^= s.one
            s.pay(marks, want_u)
    s.pay(s.hmr(N), norm_form(s, src))  # releases 12 -> +0 Q
    # 8. Pay adjoint product mask m_prod against src * val (0 T)
    s.pay(m_prod, fields_mul(s.get(src), s.get(val)))
    assert s.T - old_T == 338, s.T - old_T


# ---- Exhaustive Gate Verification of Core Primitives ----
def verify_core_primitives_exhaustive():
    # 1. narrow19 exhaustively on ALL 64 inputs of GF(64) [incl. 0]
    inp64 = np.arange(64, dtype=Z)[:, None]
    s = Sim(inp64, 18)  # 12 input bits (use low 6) + 6 work bits
    x6 = list(range(6))
    orig_planes = s.get(x6)
    t0 = s.T
    recs = narrow19(s, x6)
    settle_narrow19(s, recs, orig_planes)
    assert s.T - t0 == 19 and s.peak == 18 and s.open == 0 and s.live == 12
    # Check all 64 output values == inv0(x) in GF(64) [0x43]
    out_planes = s.get(x6)
    for v in range(64):
        got = sum((((out_planes[j] >> v) & 1) << j) for j in range(6))
        want = power(v, 62, fm6) if v else 0
        assert got == want, (v, got, want)
    # Negative control on narrow19
    s_neg = Sim(inp64, 18)
    caught_n19 = False
    try:
        r_neg = narrow19(s_neg, list(range(6)), drop_payment=True)
        settle_narrow19(s_neg, r_neg, orig_planes)
    except AssertionError:
        caught_n19 = True
    assert caught_n19

    # 2. phase_inverse_six exhaustively on ALL 64 x 64 = 4,096 (c, m) pairs
    dual = _phase6_tables()
    to_cols = tower(6)[0]
    c_all = np.arange(64, dtype=Z)[:, None]
    s6 = Sim(c_all, 16)  # 12 input (use low 6) + 4 scratch
    c6_w = list(range(6))
    c6_pl = s6.get(c6_w)
    checked_pairs = 0
    for m_val in range(64):
        if m_val == 0:
            ph_pl = 0
        else:
            mu = red(dual[j] for j in bits(m_val))
            assert mu != 0
            mu_inv = power(mu, 62, fm6)
            cols = tuple(fm6(mu_inv, 1 << k) for k in range(6))
            s6.set(c6_w, linear_cols(c6_pl, cols))
            t_b = s6.T
            ph_pl = _phys_fixed_trace_phase(s6, c6_w)
            assert s6.T - t_b == 4 and s6.peak == 16
            s6.set(c6_w, c6_pl)
        for v in range(64):
            inv_tw = apply_cols(to_cols, power(v, 62, fm6) if v else 0)
            want_bit = (inv_tw & m_val).bit_count() & 1
            got_bit = (ph_pl >> v) & 1
            assert got_bit == want_bit, (v, m_val, got_bit, want_bit)
            checked_pairs += 1
    assert checked_pairs == 4096

    # 3. inv12_64 (64 T, 12 scratch) and inv12_lift63 (63 T, 13 scratch) on ALL 4,096 GF(4096) inputs
    all4096 = np.arange(4096, dtype=Z)[:, None]
    for fn, exp_T, exp_peak in ((inv12_64, 64, 24), (inv12_lift63, 63, 25)):
        s12 = Sim(all4096, exp_peak)
        w12 = list(range(12))
        orig12 = s12.get(w12)
        ma, mb = fn(s12, w12)
        tw12 = linear_cols(orig12, tower(12)[0])
        s12.pay(ma, tw12[:6])
        s12.pay(mb, tw12[6:])
        assert s12.T == exp_T and s12.peak == exp_peak and s12.open == 0 and s12.live == 12
        out12 = s12.get(w12)
        for v in range(4096):
            got = sum((((out12[j] >> v) & 1) << j) for j in range(12))
            assert got == int(INV[v]), (fn.__name__, v, got, int(INV[v]))

    # 4. npdiv24_880 unit + zero-safe (0/0=0, 0/c=0, c!=0) + negative controls
    rng = np.random.default_rng(20261230)
    rows_test = np.zeros((256, 4), dtype=Z)
    rows_test[0] = [0, 0, 0, 0]        # 0 / 0 = 0
    rows_test[1] = [7, 13, 0, 0]       # 0 / c = 0
    rows_test[2] = [1, 0, 4095, 2048]  # d / 1 = d
    for k in range(3, 256):
        c0 = int(rng.integers(1, 4096))
        c1 = int(rng.integers(0, 4096))
        d0 = int(rng.integers(0, 4096))
        d1 = int(rng.integers(0, 4096))
        p = em(c0 | (c1 << 12), d0 | (d1 << 12))
        rows_test[k] = [c0, c1, p & 4095, p >> 12]
    s24 = Sim(rows_test, 72)  # 48 live + 24 scratch = 72
    npdiv24_880(s24, list(range(24)), list(range(24, 48)))
    assert s24.T == 338 and s24.peak == 72 and s24.open == 0 and s24.live == 48
    out_d = s24.get(list(range(24, 48)))
    for k in range(256):
        got = sum((((out_d[j] >> k) & 1) << j) for j in range(24))
        c_val = int(rows_test[k, 0]) | (int(rows_test[k, 1]) << 12)
        p_val = int(rows_test[k, 2]) | (int(rows_test[k, 3]) << 12)
        if c_val == 0:
            want = 0
        else:
            c0, c1 = c_val & 4095, c_val >> 12
            nrm = smul(c0, c0) ^ smul(c0, c1) ^ smul(DELTA, smul(c1, c1))
            inv_c = smul(c0 ^ c1, sinv(nrm)) | (smul(c1, sinv(nrm)) << 12)
            want = em(p_val, inv_c)
        assert got == want, (k, got, want)
    # Negative controls on npdiv24_880
    neg_caught = {}
    for tag in ("narrow19", "phase6", "quarter"):
        sn = Sim(rows_test, 72)
        caught = False
        try:
            npdiv24_880(sn, list(range(24)), list(range(24, 48)), drop_tag=tag)
        except AssertionError:
            caught = True
        assert caught, tag
        neg_caught[tag] = True

    return dict(
        narrow19_T=19, narrow19_scratch=6, narrow19_exhaustive_inputs=64, narrow19_neg_caught=True,
        phase_inverse_six_T_static=4, phase_inverse_six_T_expected=4 * 63 / 64,
        phase_inverse_six_scratch=4, phase_inverse_six_exhaustive_pairs=checked_pairs,
        inv12_64_T=64, inv12_64_scratch=12, inv12_64_exhaustive_inputs=4096,
        lift64_T=63, lift64_scratch=13, lift64_exhaustive_inputs=4096,
        npdiv24_880_T=338, npdiv24_880_scratch=24, npdiv24_880_zero_safe=True,
        npdiv24_880_neg_controls=neg_caught,
    )


# =============================================================================
# 5. Primitive 1: R30 sparse30 Column + undo_column with npdiv24_880 (880 Q)
# =============================================================================
@cache
def partition(n: int, f: int):
    if n <= f + 2:
        return n - 1, None
    if f < 1 or n > 1 + (1 << f):
        return 10 ** 9, None
    cuts = range(2, n) if n < 50 else sorted({(n + 1) // 2, (n + 2) // 2, max(2, f + 1), max(2, n // 4), max(2, n // 8)})
    return min((2 * partition(k, f - 1)[0] + partition(n - k + 1, f - 1)[0], k) for k in cuts)


def conjunction(s: Sim, a, t: int, observe=None):
    n = len(a)
    if n == 1:
        s.cx(a[0], t)
        return
    if n == 2:
        if observe is not None:
            observe(a[0])
        s.ccx(a[0], a[1], t)
        return
    f = len(s.spare)
    if n - 2 > f:
        assert f >= 1
        k = partition(n, f)[1]
        q = s.new()
        conjunction(s, a[:k], q)
        conjunction(s, [q] + a[k:], t, observe)
        conjunction(s, a[:k], q)
        s.release([q])
        return
    st = []
    p = a[0]
    for x in a[1:-1]:
        v = s.new()
        s.ccx(p, x, v)
        st.append((p, x, v))
        p = v
    if observe is not None:
        observe(p)
    s.ccx(p, a[-1], t)
    for u, v, w in reversed(st):
        s.pay(s.hmr([w]), [s.v[u] & s.v[v]])


def zero_test(s: Sim, a, t: int, c=()):
    for q in a:
        s.x(q)
    conjunction(s, list(c) + a, t)
    for q in a:
        s.x(q)


def greater(s: Sim, h, t: int, q: int):
    for i in range(len(h)):
        if (t >> i) & 1:
            continue
        zs = [h[j] for j in range(i + 1, len(h)) if not ((t >> j) & 1)]
        for j in zs:
            s.x(j)
        conjunction(s, h[i:], q)
        for j in zs:
            s.x(j)


def split_q(s: Sim, b, back: bool = False):
    for i in (range(2, len(b)) if back else range(len(b) - 1, 1, -1)):
        z = s.get(b[i])
        s.add(b[i - 1], z)
        s.add(b[i - 2], scale12(z, DELTA))


@cache
def interp_table(n: int):
    v = np.array([[power(i, j) for j in range(n)] for i in range(n)], dtype=I32)
    a = np.hstack((v, np.eye(n, dtype=I32)))
    for i in range(n):
        j = i + int(np.flatnonzero(a[i:, i])[0])
        a[[i, j]] = a[[j, i]]
        a[i] = mul(a[i], INV[a[i, i]])
        b = a[:, i:i + 1].copy()
        b[i] = 0
        a ^= mul(b, a[i])
    eq(a[:, :n], np.eye(n, dtype=I32))
    w = a[:, n:]
    den = INV[SQ[:n] ^ np.arange(n, dtype=I32) ^ DELTA]
    return v.tolist(), w.T.tolist(), mul(w, den).T.tolist()


@cache
def interp_adjustment(n: int):
    a = interp_table(n)[2]
    return [(red(row), red(pm(k, v) for k, v in enumerate(row))) for row in zip(*a)]


def frobenius_reg(s: Sim, reg, back: bool):
    tab = SQ if back else SQRT
    cols = tuple(int(tab[1 << i]) for i in range(12))
    for x in reg:
        s.set(x, linear_cols(s.get(x), cols))


def add_idle(s: Sim, x, c: int):
    for w, a in zip(x, padding_poly(len(x) - 1, True), strict=True):
        for j in bits(a):
            s.cx(c, w[j])


def residue_q(s: Sim, f, c: int, back: bool = False):
    for j in (range(2, len(f)) if back else range(len(f) - 1, 1, -1)):
        s.add(f[j - 1], s.get(f[j]))
        s.add(f[j - 2], scale12(s.get(f[j]), c))


def signature_r29(s: Sim, f, g, B: int):
    e = []
    fam = pad_family()
    for j in range(B.bit_length()):
        if not j:
            ctrl = f[0] + g[0]
        else:
            c = pm(fam[j - 1][0], fam[j - 1][0])
            for row in (f, g):
                residue_q(s, row, c)
            ctrl = flat(f[:2] + g[:2])
        t = s.new()
        zero_test(s, ctrl, t)
        e.append(t)
        if j:
            for row in (f, g):
                residue_q(s, row, c, True)
    return e


CUTS = tuple(range(0, 35, 6))


def raw_test(s: Sim, w, p, i: int, erase: bool = False):
    if not i or (i == 1 and not erase):
        zero_test(s, w[i], p[i])
        return
    c = s.new()
    b = p[i - 1]
    if i >= 2:
        a = p[i - 2]
        s.x(b)
        s.ccx(a, b, c)
        s.x(b)
    s.x(c)
    def observe(q):
        s.pay(s.deferred.pop(("later_z", 35 - i)), [s.v[b] ^ s.v[p[i]] ^ s.v[q]])
    for q in w[i]:
        s.x(q)
    conjunction(s, w[i] + [c], p[i], observe if erase and i <= 33 else None)
    for q in w[i]:
        s.x(q)
    s.x(c)
    if i >= 2:
        s.x(b)
        s.pay(s.hmr([c]), [s.v[a] & s.v[b]])
        s.x(b)
    else:
        s.release([c])


def fan_and(s: Sim, controls, dests):
    if not dests:
        return
    q = dests[0]
    for a in dests[1:]:
        s.cx(q, a)
    conjunction(s, controls, q)
    for a in dests[1:]:
        s.cx(q, a)


def count_inc(s: Sim, k, p, i: int, only=None):
    r = 34 - i
    ctrl = [p[i], p[i + 1]] if i < 34 else [p[34]]
    dest = [
        k[b][j]
        for b in CUTS
        if b <= r <= b + 6 and (only is None or only == b)
        for j in bits((r - b) ^ (r - b + 1))
    ]
    fan_and(s, ctrl, dest)


def hand(s: Sim, old, new, d):
    c = s.new()
    conjunction(s, old, c)
    s.cswap(c, new, d[:3])
    conjunction(s, old, c)
    s.release([c])


def zip_forward(s: Sim, w):
    s.stage = "parse"
    p = {}
    k = {}
    for i in range(35):
        p[i] = s.new()
        raw_test(s, w, p, i)
        if i:
            r = 35 - i
            for b in CUTS:
                if b <= r <= b + 6 and b not in k:
                    k[b] = s.alloc(3)
            count_inc(s, k, p, i - 1)
            if i - 1 <= 32:
                s.cswap(p[i - 1], w[i - 1], w[i])
            if r in CUTS:
                c = s.new()
                s.ccx(p[i - 1], p[i], c)
                s.cswap(c, k[r], w[i - 1][:3])
                s.release(k.pop(r))
                s.pay(s.hmr([c]), [s.v[p[i - 1]] & s.v[p[i]]])
        if i >= 2:
            s.deferred["p", i - 2] = s.hmr([p.pop(i - 2)])
    count_inc(s, k, p, 34)
    for i, c in p.items():
        s.deferred["p", i] = s.hmr([c])
    assert len(k) == 1
    return k[0]


def new_window(s: Sim, old, d, b: int):
    s.stage = "window"
    new = s.alloc(3)
    hand(s, old, new, flat(d))
    s.deferred["old", b] = s.hmr(old)
    return new


def recover(s: Sim, f, g, b: int, cur, d):
    s.stage = "signatures"
    e = signature_r29(s, f, g, b)
    lo = b - 6 if b < 35 else 30
    prev = s.alloc(3)
    coeff = [max(0, v - lo) for v in range(b + 1)]
    for j in range(len(e)):
        for v in range(b + 1):
            if (v >> j) & 1:
                coeff[v] ^= coeff[v ^ (1 << j)]
    for v in range(b + 1):
        if coeff[v]:
            fan_and(s, [e[j] for j in bits(v)], [prev[t] for t in bits(coeff[v])])
    s.deferred["sig", b] = s.hmr(e)
    if cur is not None:
        greater(s, cur, 0, prev[0])
        s.pay(s.deferred.pop(("old", b)), s.get(prev))
        hand(s, prev, cur, flat(d))
        s.release(cur)
    else:
        s.pay(s.deferred.pop("last"), s.get(prev))
    return prev


def zip_back(s: Sim, w, k0):
    s.stage = "unzip"
    k = {0: k0}
    for b in CUTS[1:]:
        k[b] = s.alloc(3)
        hand(s, k[b - 6], k[b], w[34 - b])
    cuts = CUTS[1:] + (35,)
    words = {b: [0] * b.bit_length() for b in cuts}

    def bill(i: int):
        z = s.v[p[i]]
        if i < 34:
            z &= s.v[p[i + 1]]
        r = 34 - i
        for direction in (False, True):
            for side in (0, 1):
                s.pay(s.deferred.pop(("idle", r, direction, side)), [z])
        for b in cuts:
            if r < b:
                for j in bits(r ^ (r + 1)):
                    words[b][j] ^= z

    def idle(i: int, t: int):
        r = 34 - i
        greater(s, k[6 * (r // 6)], r % 6, t)

    p = {}
    border = 11
    for i in range(35):
        p[i] = s.new()
        if i <= 32:
            u = s.new()
            idle(i + 1, u)
            s.x(u)
            ctrl = [u]
            if i:
                s.x(p[i - 1])
                ctrl.append(p[i - 1])
            zero_test(s, w[i + 1], p[i], ctrl)
            if i:
                s.x(p[i - 1])
            s.x(u)
            idle(i + 1, u)
            s.release([u])
        idle(i, p[i])
        s.pay(s.deferred.pop(("p", i)), [s.v[p[i]]])
        if i:
            bill(i - 1)
        if i == 34:
            bill(34)
        for b in list(k):
            if i == min(35 - b, 34):
                for j in range(max(0, 28 - b), 35 - b):
                    count_inc(s, k, p, j, b)
                s.release(k.pop(b))
        if i == border:
            for j in reversed(range(border + 1)):
                s.cswap(p[j], w[j], w[j + 1])
            for j in reversed(range(border - 1)):
                raw_test(s, w, p, j)
                s.release([p.pop(j)])
    assert not k
    for b in cuts:
        s.pay(s.deferred.pop(("sig", b)), words[b])
    for j in reversed(range(border + 1, 33)):
        s.cswap(p[j], w[j], w[j + 1])
    for j in reversed(range(border + 1, 35)):
        raw_test(s, w, p, j, True)
        s.release([p.pop(j)])
    for j in range(border - 1):
        p[j] = s.new()
        raw_test(s, w, p, j)
    for j in reversed(range(border + 1)):
        raw_test(s, w, p, j, True)
        s.release([p.pop(j)])
    assert not p


def quotient_r29(s: Sim, f, g, d, z):
    n = len(g)
    assert len(f) == n + 1
    s.stage = "mask"
    if z is not None:
        m = s.alloc(24)
        for t, u in zip(m, flat(d)):
            s.ccx(z, u, t)
    s.stage = "interpolate"
    p, _, rows = interp_table(n)
    for i, row in enumerate(rows):
        a = s.get(f[0])
        b = s.get(d[0])
        for j in range(1, len(f)):
            c = p[i][j] if j < n else power(i, j)
            if c:
                a = [x ^ y for x, y in zip(a, scale12(s.get(f[j]), c))]
        if i:
            b = [x ^ y for x, y in zip(b, scale12(s.get(d[1]), i))]
        if z is not None:
            c = s.get(m[:12])
            if i:
                c = [x ^ y for x, y in zip(c, scale12(s.get(m[12:]), i))]
            coeff = 1 ^ int(INV[pm(i, i) ^ i ^ DELTA])
            b = [x ^ y for x, y in zip(b, scale12(c, coeff))]
        v = fields_mul(a, b)
        s.charge(42)
        for w, c in zip(g, row):
            if c:
                s.add(w, scale12(v, c))
    if z is not None:
        s.pay(s.hmr(m), [s.v[z] & s.v[u] for u in flat(d)])


def clock_np(s: Sim, f, g, d, debt):
    undo = debt is not None
    r = len(g)
    assert 1 <= r <= 34
    s.stage = "is_shift"
    z = None
    if r >= 2:
        split_q(s, f)
        z = s.new()
        zero_test(s, flat(f[:2]), z)
        split_q(s, f, True)
        if undo:
            s.pay(s.deferred.pop(("z", r)), [s.v[z]])
    if undo:
        split_q(s, d + g)
    else:
        quotient_r29(s, f, g, d, z)

    def adjust():
        for (u, v), w in zip(interp_adjustment(r), g):
            if u:
                s.add(w, scale12(s.get(d[0]), u))
            if v:
                s.add(w, scale12(s.get(d[1]), v))

    if undo:
        adjust()
    split_q(s, f)
    if z is not None:
        split_q(s, f[2:])

    def shear():
        s.stage = "shear"
        if z is not None:
            for a, b in zip(flat(f[:2]), flat(f[2:4])):
                s.ccx(z, b, a)

    shear()
    s.stage = "remainder"
    if undo:
        # NEW: replace 372-T (mul_digit + pt.narrow) with 338-T zero-safe npdiv24_880!
        npdiv24_880(s, flat(f[:2]), flat(d))
        s.pay(debt, s.get(flat(d)))
    else:
        t = s.alloc(24)
        s.product(flat(f[:2]), flat(d), t)
        s.swap(t, flat(d))
        debt = s.hmr(t)
    shear()
    if z is not None:
        split_q(s, f[2:], True)
    split_q(s, f, True)
    if undo:
        quotient_r29(s, f, g, d, z)
    else:
        adjust()
        split_q(s, d + g, True)
    s.stage = "is_shift"
    if z is not None:
        s.deferred["later_z" if undo else "z", r] = s.hmr([z])
    return debt


def run_sparse_column_np(t_arr: np.ndarray, y_out: np.ndarray):
    s = Sim(t_arr, 880)
    before = s.v.copy()
    reg = [list(range(i, i + 12)) for i in range(0, 840, 12)]
    w = [flat(reg[j:j + 2]) for j in range(0, 70, 2)]
    win = zip_forward(s, w)
    assert s.live == 843

    a_seed = s.alloc(12)
    s.x(a_seed[0])
    F, G = [a_seed], []
    book = []
    for r in range(35):
        d = reg[68 - 2 * r:70 - 2 * r]
        book.append([F, G, d, None])
        F, G = d + G, F

    for r in range(35):
        f, g, d, _ = book[r]
        A = d + g
        if r and r % 6 == 0:
            win = new_window(s, win, d, r)
        assert s.live == 855
        s.stage = "stops"
        idle = s.new()
        greater(s, win, r % 6, idle)
        add_idle(s, f, idle)
        s.deferred["idle", r, False, 0] = s.hmr([idle])
        if r:
            book[r][3] = clock_np(s, f, g, d, None)
        s.stage = "stops"
        idle = s.new()
        greater(s, win, r % 6, idle)
        add_idle(s, A, idle)
        s.deferred["idle", r, False, 1] = s.hmr([idle])
        assert s.live == 855
    s.deferred["last"] = s.hmr(win)

    assert s.live == 852 and not any(s.v[i] for i in s.spare)
    frobenius_reg(s, F + G, False)
    pending = s.open
    mark = s.H
    fwd = s.count.copy()
    fwd_peak = s.localpeak
    s.localpeak = s.live
    phase = s.probe(F + G, y_out)
    frobenius_reg(s, F + G, True)

    win = recover(s, F, G, 35, None, None)
    for r in range(34, -1, -1):
        f, g, d, debt = book[r]
        A = d + g
        assert s.live == 855
        s.stage = "stops"
        idle = s.new()
        greater(s, win, r % 6, idle)
        add_idle(s, A, idle)
        s.deferred["idle", r, True, 0] = s.hmr([idle])
        if r:
            clock_np(s, f, g, d, debt)
        s.stage = "stops"
        idle = s.new()
        greater(s, win, r % 6, idle)
        add_idle(s, f, idle)
        s.deferred["idle", r, True, 1] = s.hmr([idle])
        if r and r % 6 == 0:
            win = recover(s, f, g, r, win, d)
        assert s.live == 855
    s.x(a_seed[0])
    s.release(a_seed)
    assert s.live == 843
    zip_back(s, w, win)
    assert s.live == 840 and s.phase == phase and s.v == before
    assert s.pairs == s.H * len(t_arr) and s.open == 0 and not s.deferred
    back = s.count - fwd
    assert fwd["remainder"] == 99 * 34 and back["remainder"] == 338 * 34
    assert sum(fwd.values()) == 33337 and sum(back.values()) == 45105 and s.T == 78442
    assert s.peak == 880
    return dict(
        rows=len(t_arr),
        forward=dict(fwd),
        reverse=dict(back),
        forward_T=sum(fwd.values()),
        return_T=sum(back.values()),
        total_T=s.T,
        baseline_sparse30_T=79598,
        verified_saving_T=79598 - s.T,
        peak_Q=s.peak,
        forward_Q=fwd_peak,
        return_Q=s.localpeak,
        midpoint_Q=852,
        hmr_forward=mark,
        hmr_return=s.H - mark,
        hmr_pending_at_probe=pending,
        sign_lane_pairs=s.pairs,
        phase_one=phase.bit_count(),
        input_sha=sha_u16(t_arr),
        output_sha=sha_u16(y_out),
        failed_value=0,
        failed_return=0,
        failed_phase=0,
        unpaid=0,
    )


# =============================================================================
# 6. Primitive 2: R30 direct17/last 8 Hermite Cells with cells_fused_876 / 877
# =============================================================================
@cache
def s3_cell_constants():
    ds = R30_S3_ORDER
    alphas = []
    shifts = []
    for i, di in enumerate(ds):
        v0 = 1
        for j, dj in enumerate(ds):
            if j != i:
                v0 = smul(v0, di ^ dj)
        alphas.append(sinv(v0))
        shifts.append(next(t for t in range(4096) if (smul(t, t) ^ t) == (di ^ DELTA)))
    return ds, tuple(alphas), tuple(shifts)


def _cell_rem(s: Sim, w, d: int):
    # w[0..1] ^= rem(w[2..], X^2 + X + d) (involution)
    r0, r1 = 1, 0
    for i in range(len(w)):
        if i >= 2:
            wi = s.get(w[i])
            if r0:
                s.add(w[0], scale12(wi, r0))
            if r1:
                s.add(w[1], scale12(wi, r1))
        r0, r1 = smul(d, r1), r0 ^ r1


def _cell_prod(s: Sim, u24: list[int], v24: list[int], z24: list[int], sh: int):
    # Native-place GF(2^24) multiply z ^= u *_{d} v via shift u_lo ^= sh*u_hi (0 T)
    if sh:
        s.add(u24[:12], scale12(s.get(u24[12:]), sh))
        s.add(v24[:12], scale12(s.get(v24[12:]), sh))
        s.add(z24[:12], scale12(s.get(z24[12:]), sh))
    s.product(u24, v24, z24)  # 99 T, 0 scratch!
    if sh:
        s.add(z24[:12], scale12(s.get(z24[12:]), sh))
        s.add(v24[:12], scale12(s.get(v24[12:]), sh))
        s.add(u24[:12], scale12(s.get(u24[12:]), sh))


def _cells_step(s: Sim, a, v, u, w, H, rev: bool, use_lift64: bool = False, drop_tag: str = ""):
    ds, alphas, shifts = s3_cell_constants()
    for i in (reversed(range(8)) if rev else range(8)):
        d = ds[i]
        alpha = alphas[i]
        sh = shifts[i]
        x = a[:2]
        b = v[:2]
        t = u[2 * i:2 * i + 2]
        y = w[2 * i:2 * i + 2]
        _cell_rem(s, a, d)
        _cell_rem(s, v, d)

        def rotate(p, q):
            k = int(SQRT[d])
            p0, p1 = s.get(p[0]), s.get(p[1])
            s.add(q[0], scale12(p0, k))
            s.add(q[0], scale12(p1, d))
            s.add(q[1], p0)
            s.add(q[1], scale12(p1, k ^ 1))

        def trace_step():
            s.stage = "trace"
            s.set(H, scale12(s.get(H), sinv(alpha)))
            s.product(x[0], y[1], H)  # 42 T
            s.add(y[0], s.get(y[1]))
            s.product(x[1], y[0], H)  # 42 T
            s.add(y[0], s.get(y[1]))
            s.set(H, scale12(s.get(H), alpha))

        def native24(reg24):
            if sh:
                s.add(reg24[:12], scale12(s.get(reg24[12:]), sh))

        if not rev:
            trace_step()
        rotate(x, b)
        rotate(y, t)

        b24 = flat(b)
        x24 = flat(x)
        t24 = flat(t)
        y24 = flat(y)

        if not rev:
            s.stage = "cell_fwd"
            native24(b24)
            native24(y24)
            tmp = s.alloc(24)
            s.product(b24, y24, tmp)  # 99 T
            s.swap(tmp, y24)
            s.deferred["cell", i, "y"] = s.hmr(tmp)
            native24(y24)
            native24(b24)

            _cell_prod(s, x24, t24, y24, sh)  # 99 T

            native24(b24)
            native24(t24)
            tmp = s.alloc(24)
            s.product(b24, t24, tmp)  # 99 T
            s.swap(tmp, t24)
            s.deferred["cell", i, "t"] = s.hmr(tmp)
            native24(t24)
            native24(b24)
        else:
            # NEW: Fused sequential shared-norm cell return (876 Q: 726 T + 84 trace = 810 T/cell;
            # 877 Q with lift64: 725 T + 84 trace = 809 T/cell; vs R30 baseline 927 T/cell!)
            s.stage = "cell_rev_fused"
            native24(b24)
            native24(t24)
            # Step 1: t <- conj(b) * t (99 T, +24 Q -> 876 Q)
            tmp = s.alloc(24)
            s.add(tmp, fields_mul(bar_planes(s.get(b24)), s.get(t24)))
            s.charge(99)
            s.swap(tmp, t24)
            mu0 = s.hmr(tmp)
            # Step 2: inv = inv0(N_12(b)) (42 + 64 = 106 T @876Q, or 42 + 63 = 105 T @877Q!)
            inv = norm_alloc(s, b24)  # 42 T (+12 Q -> 864 Q)
            ma, mb = inv12_lift63(s, inv) if use_lift64 else inv12_64(s, inv)  # 63 or 64 T
            settle_inv12_masks(s, ma, mb, b24)
            # Step 3: t <- inv * t (84 T, +12 Q -> 876 Q), HMR inv (im), pay mu0 & fwd_t
            old_t = []
            for half in (t24[:12], t24[12:]):
                t12 = s.alloc(12)
                s.product(half, inv, t12)  # 42 T
                s.swap(half, t12)
                old_t.append(s.hmr(t12))
            im = s.hmr(inv)  # 12-bit mask of 1/N_12(b), back to 852 Q!
            s.pay(mu0, fields_mul(s.get(b24), s.get(t24)))
            s.pay(s.deferred.pop(("cell", i, "t")), s.get(t24))
            native24(t24)
            native24(b24)

            # Step 4: y <- y + x * t (99 T, 0 scratch -> 852 Q)
            _cell_prod(s, x24, t24, y24, sh)

            # Step 5: npdiv24_880(b, y, earlier=(t, old_t, im)) (338 T, peak 876 Q!)
            native24(b24)
            native24(y24)
            native24(t24)  # t must be in native_place to match old_t = N(b_native)*t_native!
            npdiv24_880(s, b24, y24, earlier=(t24, old_t, im), drop_tag=(drop_tag if i == 7 else ""))
            s.pay(s.deferred.pop(("cell", i, "y")), s.get(y24))
            native24(t24)
            native24(y24)
            native24(b24)

        rotate(y, t)
        rotate(x, b)
        if rev:
            trace_step()
        _cell_rem(s, v, d)
        _cell_rem(s, a, d)


def run_cells_fused(pair_852: np.ndarray, use_lift64: bool = False):
    cap = 877 if use_lift64 else 876
    s = Sim(pair_852, cap)
    before = s.v.copy()
    regs = [list(range(12 * i, 12 * (i + 1))) for i in range(71)]
    d = regs[:36]
    payload = regs[36:]
    a, v = d[1::2], d[::2]
    u, w = payload[:-1:2], payload[1::2]
    H = payload[-1]
    assert len(a) == 18 and len(v) == 18 and len(u) == 17 and len(w) == 17

    _cells_step(s, a, v, u, w, H, False, use_lift64=use_lift64)
    fwd_T = s.T
    fwd_Q = s.peak
    pending = s.open
    hmr_fwd = s.H
    # Midpoint phase probe on all 852 live wires
    x_all = flat(regs)
    mid_vals = s.get(x_all)
    for i in range(0, 852, 5):
        s.phase ^= s.v[x_all[i]] & s.v[x_all[(i + 127) % 852]]
    ref_phase = red(mid_vals[i] & mid_vals[(i + 127) % 852] for i in range(0, 852, 5))
    assert ref_phase == s.phase

    s.localpeak = s.live
    _cells_step(s, a, v, u, w, H, True, use_lift64=use_lift64)
    ret_T = s.T - fwd_T
    ret_Q = s.localpeak
    assert s.live == 852 and s.v == before and s.phase == ref_phase
    assert s.open == 0 and not s.deferred and s.pairs == s.H * len(pair_852)
    exp_ret = 6472 if use_lift64 else 6480
    assert fwd_T == 3048 and ret_T == exp_ret and s.peak == cap, (fwd_T, ret_T, s.peak)

    # Negative controls on small slice (64 rows): omit earlier_im and earlier_u
    neg_caught = {}
    for tag in ("earlier_im", "earlier_u"):
        sn = Sim(pair_852[:64], cap)
        rn = [list(range(12 * i, 12 * (i + 1))) for i in range(71)]
        dn, pn = rn[:36], rn[36:]
        _cells_step(sn, dn[1::2], dn[::2], pn[:-1:2], pn[1::2], pn[-1], False, use_lift64=use_lift64)
        caught = False
        try:
            _cells_step(sn, dn[1::2], dn[::2], pn[:-1:2], pn[1::2], pn[-1], True,
                        use_lift64=use_lift64, drop_tag=tag)
        except AssertionError:
            caught = True
        assert caught, tag
        neg_caught[tag] = True

    return dict(
        rows=len(pair_852),
        cap_Q=cap,
        peak_Q=s.peak,
        forward_Q=fwd_Q,
        return_Q=ret_Q,
        forward_T=fwd_T,
        return_T=ret_T,
        baseline_R30_cells_return_T=7416,
        verified_saving_T=7416 - ret_T,
        hmr_forward=hmr_fwd,
        hmr_return=s.H - hmr_fwd,
        hmr_pending_at_probe=pending,
        sign_lane_pairs=s.pairs,
        phase_one=ref_phase.bit_count(),
        input_sha=sha_u16(pair_852),
        failed_value=0,
        failed_return=0,
        failed_phase=0,
        unpaid=0,
        neg_controls=neg_caught,
    )


# =============================================================================
# 7. Exact #76 S1 Normalization Ledger & NET Barrier Accounting (Read-Only)
# =============================================================================
def build_76_ledger_and_barriers():
    s3_res = load_json(LAB / "s3_chien_s2_council_01/RESULTS.json")
    intake = load_json(LAB / "audit/intake.json")
    np_rec = load_json(LAB / "free_width_arch_28/neon_places/receipt.json")["VERIFIED"]
    t30 = load_json(R30 / "receipts/triple30.json")["VERIFIED"]["physical"]
    sp30 = load_json(R30 / "receipts/sparse30.json")["VERIFIED"]
    sb = load_json(SRC76 / "service_bound.json")
    exp76 = load_json(SRC76 / "expected.json")["variants"]["Full"]

    st = s3_res["VERIFIED"]["stages_static"]
    chg = s3_res["VERIFIED"]["reconstructed_means"]
    assert st["extract"] == 55212 and st["extract_return"] == 59972
    assert sum(st.values()) == exp76["static_T"] == 325796

    # Reconcile exact #76 S1 sub-components from audited receipts + source76 AST/code:
    # Forward extract = 55,212 static (55,213 raw - 1 cache11.py postpass; 0 conditional T):
    #   - aligned 2-jet halves: 180 * 166 = 29,880 T (exact from intake.json)
    #   - narrow19 invocations: 30 * 19 = 570 T (exact from intake.json: 2 in a=1,2 + 28 in a=3..16)
    #   - inv2 forward: a=0 (169) + a=1,2 (2*169=338) + a=3..16 (14*189=2,646) = 3,153 T
    #   - first-head + carry normalization forward:
    #       a=1,2 carry_flip: 2*(189+198) = 774 T
    #       a=3..6 carry_flip: 4*(189+198) = 1,548 T
    #       a=7..15 s1_dual (norm+flip+2x99 excl. 84-T chart part): 9*(15+63+84+198) = 3,240 T
    #         (plus 9*84 = 756 T end-chart fused into chart_norm)
    #       a=16 divide_two_fused_chart16 (excl. 84-T chart part): 99+99+15+63+168 = 444 T
    #         (plus 84 T end-chart fused)
    #       tail zero+cswap (a=9..16, 8 nodes): 8*(23+24) = 376 T
    #     Subtotal fwd normalization + inv2 + tail = 3,153 + 774 + 1,548 + 3,240 + 444 + 376 = 9,535 T
    #   - scale-in forward (a=4..16):
    #       a=4..6 plain: 3*198 = 594 T
    #       a=7..16 source_fusion_native: 10*(99 + 166 - 84) = 1,810 T (excl. 10*84=840 T initial chart)
    #     Subtotal fwd scale-in (excl. initial chart) = 2,404 T
    #   - remaining forward extract (queries + hoist_block5 + unaligned + charts - 1 cache):
    #     55,212 - 9,535 - 2,404 = 43,273 T (incl. 29,880 aligned + 1,680 charts + hoist5 + unaligned + a=1,2 queries)
    fwd_norm_inv2_tail = 9535
    fwd_scale_in = 2404
    fwd_queries_hoist_charts = st["extract"] - fwd_norm_inv2_tail - fwd_scale_in

    # Reverse extract_return = 59,972 static (59,973 raw - 1 cache11.py; 59,826.80 charged):
    #   - aligned 2-jet halves: 180 * 166 = 29,880 T (exact from intake.json)
    #   - narrow19 invocations: 59 * 19 = 1,121 T (exact from intake.json)
    #   - quotient59 invocations: 3 * 59 = 177 T (exact from intake.json)
    #   - inv2 return: a=0,1,2 (3*231=693) + a=3..16 (14*(189+84) - 7*42 seam76 norm reuse = 3,528?
    #     Actually: inverse_closed_narrow = 42+63+84+77 = 266 T [or 265 T with narrow19]; 14 nodes minus 7*42 moved to handoff)
    #   - exact static return premium over forward: 59,972 - 55,212 = +4,760 T static (+4,614.80 charged),
    #     100% concentrated in normalization return (carry_flip.reverse stream220 / s1_dual.finish,
    #     inv2 inverse_closed phase_quotients, seam76 retire_flag, and reverse scale-out next_words)!
    #     Specifically, queries + hoist + charts are symmetric (43,273 T fwd vs ~43,273 T ret),
    #     scale-out next_words (a=4..16, 13 nodes * 198 = 2,574 T) is symmetric up to source_fusion_native (+170 T),
    #     so reverse normalization + inv2 + tail = 59,972 - 43,273 - 2,574 = 14,125 T!
    ret_scale_out = 13 * 198  # 2,574 T (13 nodes * 2 * 99 T inside restore_multi/carry_flip.reverse)
    ret_norm_inv2_tail = st["extract_return"] - fwd_queries_hoist_charts - ret_scale_out

    # Certified R0 and 285 B ceilings from R28 neon_places / R29 RESULTS
    R0 = intake["VERIFIED"]["R0"]
    def max_T_for_285B(Q: int) -> int:
        return int(285e9 / (Q * Q * R0))

    ceilings = {str(q): max_T_for_285B(q) for q in (876, 877, 880, 889)}
    assert ceilings == {"876": 311766, "877": 311056, "880": 308939, "889": 302715}, ceilings

    s1_static = st["extract"] + st["extract_return"]  # 115,184
    s1_charged = chg["extract"] + chg["extract_return"]  # 115,038.801885
    term_static = st["terminal"] + st["terminal_return"]  # 13,545
    term_charged = chg["terminal"] + chg["terminal_return"]  # 13,516.387555
    synth_static = st["synthesis"] + st["synthesis_return"]  # 63,822
    synth_charged = chg["synthesis"] + chg["synthesis_return"]  # 63,819.930104
    s3c76_static = st["converter"] + st["chien"] + st["converter_return"]  # 133,245
    s3c76_charged = chg["converter"] + chg["chien"] + chg["converter_return"]  # 132,891.804150
    s3c76_877_chg = s3c76_charged - 48.0  # lift64 retarget at 877/880 Q from R28 neon_places

    r30_col = sp30["total_T"]  # 79,598
    r30_s3c = t30["ledger"]["convert"] + t30["ledger"]["scan"] + t30["ledger"]["restore"]  # 137,017
    r30_35d = r30_col + r30_s3c  # 216,615
    assert r30_col == 79598 and r30_s3c == 137017 and r30_35d == 216615

    # Read-only zip inventory
    with zipfile.ZipFile(ZIP76, "r") as zf:
        zip_py = len([n for n in zf.namelist() if n.endswith(".py")])

    return dict(
        certified_76=dict(
            Q=889,
            static_T=exp76["static_T"],
            raw_T=exp76["raw_T"],
            charged_T=s3_res["CERTIFIED"]["charged_T"],
            official_score_B=s3_res["CERTIFIED"]["official_score"] / 1e9,
            stages_static=st,
            stages_charged=chg,
            service_bound_206_per_closing=sb["certified_sum"],
            zip_py_count=zip_py,
        ),
        s1_accounting=dict(
            extract_static=st["extract"],
            extract_return_static=st["extract_return"],
            s1_total_static=s1_static,
            s1_total_charged=round(s1_charged, 6),
            s1_return_premium_static=st["extract_return"] - st["extract"],
            s1_return_premium_charged=round(chg["extract_return"] - chg["extract"], 6),
            aligned166_total_static=intake["VERIFIED"]["aligned166_static"]["extract"]
            + intake["VERIFIED"]["aligned166_static"]["extract_return"],
            narrow19_extract_calls=intake["VERIFIED"]["narrow19_static"]["extract"] // 19,
            narrow19_extract_return_calls=intake["VERIFIED"]["narrow19_static"]["extract_return"] // 19,
            quotient59_extract_return_calls=intake["VERIFIED"]["quotient59_static"]["extract_return"] // 59,
            fwd_breakdown=dict(
                queries_hoist_charts_minus_cache1=fwd_queries_hoist_charts,
                normalization_inv2_tail=fwd_norm_inv2_tail,
                scale_in_excl_init_chart=fwd_scale_in,
                sum_check=fwd_queries_hoist_charts + fwd_norm_inv2_tail + fwd_scale_in,
            ),
            ret_breakdown=dict(
                queries_hoist_charts_symmetric=fwd_queries_hoist_charts,
                normalization_inv2_tail_return=ret_norm_inv2_tail,
                scale_out_next_words=ret_scale_out,
                sum_check=fwd_queries_hoist_charts + ret_norm_inv2_tail + ret_scale_out,
            ),
            total_normalization_inv2_tail_static=fwd_norm_inv2_tail + ret_norm_inv2_tail,
            total_scale_in_out_static=fwd_scale_in + ret_scale_out,
            total_queries_hoist_charts_static=2 * fwd_queries_hoist_charts,
            intrinsic_width_Q=889,
            width_floor_explanation="840 data + 24 live carry (+1 tail flag) = 864..865 Q; +24 scratch in emit_prefix24/hoist5/s1_dual -> 888..889 Q",
        ),
        failed_s1_fusion_tests=dict(
            skip_PA_normalization=dict(
                verdict="IMPOSSIBLE_WITHOUT_PLUS_192Q",
                reason="N(d*bar(n)) = N(d)*N(n) mixes unknown N(d); 16 distinct 12-bit norms cannot be recovered from 24-bit words.",
            ),
            absorb_PB_norm_at_best_node_a16=dict(
                verdict="NET_LOSS",
                s1_saved_T_est=455,
                downstream_extra_T_est=1008,
                reason="Even at a=16 (0 downstream S1 nodes), storing bar(x)^2 and absorbing nu=N(x)^2 into terminal PA+PB (2 passes x 2 dirs x 4*42 T) + synthesis[32] (5 words x 2 dirs) costs >1000 T > ~455 T saved.",
            ),
            alt_carry_inv_v_R12=dict(
                verdict="NET_LOSS_WITH_HMR",
                carry_flip_T_per_node=1442,
                alt_carry_T_per_node=1574,
                delta_T_per_node=+132,
                reason="Cutting return inversions 33->17 requires two 220-T quotient-phase streams (v and n) + 84-T fxk each way.",
            ),
        ),
        barriers_vs_285B=dict(
            ceilings_285B_zero_error=ceilings,
            qubit_price_T_at_285B_880_to_889=ceilings["880"] - ceilings["889"],
            routes=dict(
                naive_76S1_plus_R30_35d=dict(
                    compatible=False,
                    Q=889,
                    T_charged=round(s1_charged + r30_35d, 2),
                    over_285B_at_880Q=round(s1_charged + r30_35d - ceilings["880"], 2),
                    over_285B_at_889Q=round(s1_charged + r30_35d - ceilings["889"], 2),
                ),
                bridge_76S1_term_synth_plus_R30_S3=dict(
                    compatible=True,
                    Q=889,
                    T_static=s1_static + term_static + synth_static + r30_s3c,
                    T_charged=round(s1_charged + term_charged + synth_charged + r30_s3c, 2),
                    column_saving_vs_sparse30_T=r30_col - synth_static,
                    over_285B_at_889Q=round(s1_charged + term_charged + synth_charged + r30_s3c - ceilings["889"], 2),
                ),
                bridge_76S1_term_synth_plus_76_S3=dict(
                    compatible=True,
                    Q=889,
                    T_static=exp76["static_T"],
                    T_charged=round(s3_res["CERTIFIED"]["charged_T"], 2),
                    over_285B_at_889Q=round(s3_res["CERTIFIED"]["charged_T"] - ceilings["889"], 2),
                ),
                hypothetical_880Q_76_upstream_plus_76_877Q_S3=dict(
                    compatible=False,
                    note="Upper-bound barrier: even if #76 S1 magically lost 9 Q for 0 T, upstream still exceeds 285 B.",
                    Q=880,
                    T_charged=round(s1_charged + term_charged + synth_charged + s3c76_877_chg, 2),
                    over_285B_at_880Q=round(s1_charged + term_charged + synth_charged + s3c76_877_chg - ceilings["880"], 2),
                ),
                r30_downstream_35d_baseline=dict(
                    Q=880,
                    T_static=r30_35d,
                    remaining_for_source_285B=ceilings["880"] - r30_35d,
                ),
                r30_downstream_35d_with_neon_bridge_primitives=dict(
                    Q=880,
                    T_static=r30_35d - 1156 - 944,
                    verified_primitive_savings_T=dict(
                        sparse30_npdiv24_880=-1156,
                        direct17_cells_fused_876=-936,
                        direct17_cells_fused_877_lift64=-944,
                        combined_at_880Q=-2100,
                        combined_at_876Q_cells_plus_880Q_col=-2092,
                    ),
                    remaining_for_source_285B=ceilings["880"] - (r30_35d - 1156 - 944),
                    remaining_for_mixed_port_285B=ceilings["880"] - (r30_35d + 6308 - 1156 - 944),
                ),
            ),
        ),
    )


# =============================================================================
# 8. Main Entrypoint
# =============================================================================
def main():
    tbl = build_76_tables()
    print("ORDER_76:", tbl["order"], flush=True)

    # 1. Exhaustive gate verification of core clean-room primitives
    core_prim = verify_core_primitives_exhaustive()
    print("VERIFIED core_primitives:", core_prim["npdiv24_880_T"], core_prim["lift64_T"],
          core_prim["phase_inverse_six_exhaustive_pairs"], flush=True)

    # 2. Word-level #76 S1 bridge + coordinate change + triple pivots across 103,740 cases
    tape_path = LAB / "free_width_arch_06/tmp/tape.npy"
    data = np.load(tape_path, mmap_mode="r", allow_pickle=False)
    assert data.shape == (103078, 141) and data.dtype == Z
    cases13, raw13 = build_challenge_13()
    syn648 = build_synthetic_648()
    hist14 = np.ascontiguousarray(data[102400:102414, :70].T, dtype=I32)
    dir664 = np.ascontiguousarray(data[102414:, :70].T, dtype=I32)

    witnesses = build_barriers_and_witnesses(raw13, extract_r13)
    print("VERIFIED witnesses:", witnesses, flush=True)

    cohorts = [
        ("challenge_13", raw13),
        ("historical_14", hist14),
        ("directed_664", dir664),
        ("synthetic_648", syn648),
        ("zero_1", np.zeros((70, 1), dtype=I32)),
        ("weighted_102400", data[:102400, :70]),
    ]

    bridge_results = {}
    for orient in ("rev", "orig", "rev_sq"):
        o_res = {}
        for cname, src in cohorts:
            c_fail = Counter()
            c_s3 = Counter()
            tot_stats = Counter()
            cong_errs = 0
            n_rows = len(src) if cname == "weighted_102400" else src.shape[1]
            # Check full congruence on every non-weighted cohort + full weighted rev cohort!
            check_cong = (cname != "weighted_102400") or (orient == "rev")
            for start in range(0, n_rows, 4096):
                if cname == "weighted_102400":
                    raw_blk = np.ascontiguousarray(src[start:start + 4096].T, dtype=I32)
                else:
                    raw_blk = src[:, start:start + 4096]
                if orient == "orig":
                    S_in = raw_blk
                elif orient == "rev":
                    S_in = raw_blk[::-1].copy()
                else:
                    S_in = SQ[raw_blk[::-1]]
                reasons, D_out, N_out, _, st = run_76_batch(S_in, first_test=17)
                tot_stats.update(st)
                ok_idx = [i for i, r in enumerate(reasons) if r == ""]
                for r in reasons:
                    c_fail[r or "ok"] += 1
                if ok_idx:
                    if check_cong:
                        cong_errs += verify_congruence_batch(S_in[:, ok_idx], D_out[:, ok_idx], N_out[:, ok_idx], tbl["U"])
                    s3_r = check_r30_s3_pivots(D_out[:, ok_idx])
                    c_s3.update(s3_r)
                if cname == "challenge_13":
                    for i, (_, pts, amps, _) in enumerate(cases13):
                        assert reasons[i] == ""
                        verify_amplitudes_at_roots(D_out[:, i], N_out[:, i], pts, amps, orient, tbl["U_eval"])
            assert cong_errs == 0, (orient, cname, cong_errs)
            o_res[cname] = dict(
                rows=n_rows,
                s1=dict(c_fail),
                r30_s3=dict(c_s3),
                congruence_checked=check_cong,
                congruence_errors=cong_errs,
                stats=dict(tot_stats),
            )
            print(f"BRIDGE {orient:6s} {cname:16s} ok={c_fail['ok']:6d}/{n_rows:6d} s3_ok={c_s3['ok']:6d} cong_err={cong_errs} even_le16={tot_stats['even_low_weight_passed']}", flush=True)
        bridge_results[orient] = o_res

    # Quantify R30 q0^35 jump rows (triple & higher) in directed_664 and synthetic_648 vs #76 S1 (rev)
    r30_jumps_vs_76 = {}
    for cname, src in (("directed_664", dir664), ("synthetic_648", syn648)):
        t_j, _, pos_j, hist_j = extract_r13(SQ[src[::-1]])
        _, _, _, end_j = oracle_r29(t_j)
        has_jump = (end_j >= 2).any(axis=0)
        has_triple = (end_j == 2).any(axis=0)
        reasons_j, _, _, _, _ = run_76_batch(src[::-1], first_test=17)
        ok_mask = np.array([r == "" for r in reasons_j], dtype=bool)
        r30_jumps_vs_76[cname] = dict(
            rows=int(src.shape[1]),
            r30_jump_rows=int(has_jump.sum()),
            r30_triple_rows=int(has_triple.sum()),
            r30_jump_rows_ok_in_76_rev=int((has_jump & ok_mask).sum()),
            r30_triple_rows_ok_in_76_rev=int((has_triple & ok_mask).sum()),
            r30_jump_rows_failed_odd_le15=int((has_jump & (~ok_mask) & (pos_j <= 15) & ((pos_j & 1) == 1)).sum()),
            r30_jump_rows_failed_other=int((has_jump & (~ok_mask) & (~((pos_j <= 15) & ((pos_j & 1) == 1)))).sum()),
        )
    print("VERIFIED r30_jumps_vs_76:", r30_jumps_vs_76, flush=True)

    del hist14, dir664, syn648
    gc.collect()

    # 3. Build exact R30 sparse30 106,348-row fixture (102,400 weighted + 3 fresh + 2 collision + 3,943 directed)
    fresh_cases = load_json(LAB / "free_width_arch_28/receipts/fresh.json")["VERIFIED"]["cases"]
    extra_rows = [moments_vec(c["roots"], c["amplitudes"]) for c in fresh_cases]
    col_batch, col_desc = collision_r29()
    for i, c in enumerate(col_desc["examples"]):
        z = SQRT[np.array(c["z"], dtype=I32)]
        x = INV[z]
        v = mul(SQRT[np.array(c["reversed_amplitudes"], dtype=I32)], np.array([power(int(u), 71) for u in z], dtype=I32))
        raw_c = moments_vec(x.tolist(), v.tolist())
        eq(SQ[raw_c], col_batch[i])
        extra_rows.append(raw_c)
    extra5 = np.vstack(extra_rows).astype(Z)
    a_dir = directed_tapes_r29()
    n_w = 102400
    N_tot = n_w + len(extra5) + a_dir.shape[-1]
    assert N_tot == 106348, N_tot
    T_all = np.empty((N_tot, 70), dtype=Z)
    Y_all = np.empty((N_tot, 71), dtype=Z)
    for offset in range(0, n_w + 1, 1024):
        raw_blk = data[offset:offset + 1024, :70] if offset < n_w else extra5
        t_blk, _, m_blk, _ = extract_r13(SQ[raw_blk[:, ::-1].T])
        _, y_blk, pos_blk, _ = oracle_r29(t_blk)
        eq(m_blk, pos_blk)
        sl = slice(offset, offset + len(m_blk))
        T_all[sl] = t_blk.reshape(70, -1).T
        Y_all[sl] = oracle_pad(y_blk, m_blk).T
    _, y_dir, m_dir, _ = oracle_r29(a_dir)
    T_all[n_w + 5:] = a_dir.reshape(70, -1).T
    Y_all[n_w + 5:] = oracle_pad(y_dir, m_dir).T
    del a_dir, y_dir, m_dir, extra5
    gc.collect()

    sp30_ref = load_json(R30 / "receipts/sparse30.json")["VERIFIED"]
    assert sha_u16(T_all) == sp30_ref["input_sha"]
    assert sha_u16(Y_all) == sp30_ref["output_sha"]

    # Keep 102,400 real w_k^2 + 13 challenge squarefree pairs for Primitive 2 before freeing T_all/Y_all
    t13, _, m13, _ = extract_r13(SQ[raw13[::-1]])
    _, y13, pos13, _ = oracle_r29(t13)
    eq(m13, pos13)
    Y13 = oracle_pad(y13, m13).T.astype(Z)
    pair_102413 = np.vstack([Y_all[:n_w], Y13])
    assert pair_102413.shape == (102413, 71)

    # Run Primitive 1: full sparse30 column + undo_column with npdiv24_880 at 880 Q!
    prim1 = run_sparse_column_np(T_all, Y_all)
    print("VERIFIED primitive1 sparse30_npdiv24_880:", prim1["total_T"], prim1["peak_Q"],
          "saved", prim1["verified_saving_T"], "pairs", prim1["sign_lane_pairs"], flush=True)
    del T_all, Y_all, Y13, t13, y13
    gc.collect()

    # Run Primitive 2: full 8 Hermite cells with cells_fused_876 (876 Q) AND cells_fused_877 (877 Q lift64)!
    prim2_876 = run_cells_fused(pair_102413, use_lift64=False)
    print("VERIFIED primitive2 cells_fused_876:", prim2_876["return_T"], prim2_876["peak_Q"],
          "saved", prim2_876["verified_saving_T"], "pairs", prim2_876["sign_lane_pairs"], flush=True)
    prim2_877 = run_cells_fused(pair_102413, use_lift64=True)
    print("VERIFIED primitive2 cells_fused_877:", prim2_877["return_T"], prim2_877["peak_Q"],
          "saved", prim2_877["verified_saving_T"], "pairs", prim2_877["sign_lane_pairs"], flush=True)
    del pair_102413
    gc.collect()

    # 4. Exact #76 S1 ledger & barriers
    ledger = build_76_ledger_and_barriers()
    script_sha = sha_bytes(Path(__file__).read_bytes())

    verified = dict(
        scope=(
            "Clean-room investigation of reusing #76 S1 confluent extractor for R30 (simple & triple pivots), "
            "exact coordinate change & non-locality proof, #76 S1 normalization accounting, sharp 285 B barriers, "
            "and two gate-verified R30 primitives at Q<=880 with all HMR."
        ),
        order_76=list(tbl["order"]),
        r30_s3_places=list(R30_S3_ORDER),
        places_disjoint=True,
        bridge_word_verification=bridge_results,
        r30_jumps_vs_76_rev=r30_jumps_vs_76,
        algebraic_witnesses=witnesses,
        s1_normalization_ledger=ledger["s1_accounting"],
        failed_s1_fusion_tests=ledger["failed_s1_fusion_tests"],
        certified_76_reference=ledger["certified_76"],
        core_primitives_exhaustive=core_prim,
        primitive1_sparse30_npdiv24_880=prim1,
        primitive2_cells_fused_876=prim2_876,
        primitive2_cells_fused_877=prim2_877,
        combined_verified_R30_saving_T=dict(
            at_880Q_col_plus_876Q_cells=prim1["verified_saving_T"] + prim2_876["verified_saving_T"],
            at_880Q_col_plus_877Q_cells=prim1["verified_saving_T"] + prim2_877["verified_saving_T"],
        ),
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
        barriers_vs_285B=ledger["barriers_vs_285B"],
        verdict="SHARP_BARRIER_FOR_DIRECT_76_S1_REUSE_PLUS_2100T_VERIFIED_R30_PRIMITIVES",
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
        order_76=list(tbl["order"]),
        bridge_rev_weighted_ok=bridge_results["rev"]["weighted_102400"]["s1"]["ok"],
        bridge_rev_challenge13_ok=bridge_results["rev"]["challenge_13"]["s1"]["ok"],
        s1_static_T=ledger["s1_accounting"]["s1_total_static"],
        s1_charged_T=ledger["s1_accounting"]["s1_total_charged"],
        s1_normalization_inv2_tail_static_T=ledger["s1_accounting"]["total_normalization_inv2_tail_static"],
        primitive1_sparse30_T=prim1["total_T"],
        primitive1_sparse30_Q=prim1["peak_Q"],
        primitive1_saving_T=prim1["verified_saving_T"],
        primitive2_cells_876_T=prim2_876["return_T"],
        primitive2_cells_876_Q=prim2_876["peak_Q"],
        primitive2_cells_876_saving_T=prim2_876["verified_saving_T"],
        primitive2_cells_877_T=prim2_877["return_T"],
        primitive2_cells_877_Q=prim2_877["peak_Q"],
        primitive2_cells_877_saving_T=prim2_877["verified_saving_T"],
        combined_verified_saving_at_880Q=prim1["verified_saving_T"] + prim2_877["verified_saving_T"],
        script_sha256=script_sha,
    )

    for name, obj in [("receipt.json", dict(VERIFIED=verified, PROJECTED=projected)), ("handoff.json", handoff)]:
        path = HERE / name
        path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        assert json.loads(path.read_text(encoding="utf-8")) == json.loads(json.dumps(obj))
        print("WROTE", name, sha_bytes(path.read_bytes()), flush=True)


if __name__ == "__main__":
    main()
