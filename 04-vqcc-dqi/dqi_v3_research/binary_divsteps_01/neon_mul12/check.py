# SPDX-License-Identifier: Apache-2.0
"""neon_mul12: Direct binary meta flip-graph search for GF(2^12) multiplication
(12x12 -> 12, native modulus 0x1053), targeting <= 41 bilinear CCX gates.

Run ONLY from neon_mul12 via:
    python -I -B ..\\guard.py check.py [--quick]

Writes ONLY receipt.json and handoff.json inside neon_mul12 (plus a transient
compiled helper removed on exit). Deterministic, single-threaded, CPU-only,
no wall-clock timings in emitted JSON.
"""
from __future__ import annotations

from functools import reduce
import hashlib
import json
from operator import xor
import os
from pathlib import Path
import subprocess
import sys

assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""

HERE = Path(__file__).resolve().parent
ROUND_DIR = HERE.parent
RESEARCH_ROOT = ROUND_DIR.parent
STRIKE_ROOT = RESEARCH_ROOT.parent

MOD12 = 0x1053
MOD6 = 0x43
MOD4 = 0x13
MOD3 = 0xB
MOD2 = 0x7

MASTER_SEED = 0x20261229A5124142


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def sha256_json_obj(obj) -> str:
    b = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(b).hexdigest()


# =============================================================================
# 1. Clean-Room Finite Fields: GF(2), GF(4), GF(8), GF(16), GF(64), GF(4096)
# =============================================================================
def poly_mul(a: int, b: int, mod: int) -> int:
    hi = 1 << (mod.bit_length() - 1)
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        if a >= hi:
            a ^= mod
        b >>= 1
    return r


def poly_pow(a: int, e: int, mod: int) -> int:
    r = 1
    while e:
        if e & 1:
            r = poly_mul(r, a, mod)
        a = poly_mul(a, a, mod)
        e >>= 1
    return r


def pm12(a: int, b: int) -> int:
    return poly_mul(a, b, MOD12)


def pm6(a: int, b: int) -> int:
    return poly_mul(a, b, MOD6)


def pm4(a: int, b: int) -> int:
    return poly_mul(a, b, MOD4)


def pm3(a: int, b: int) -> int:
    return poly_mul(a, b, MOD3)


def pm2(a: int, b: int) -> int:
    return poly_mul(a, b, MOD2)


EXP12 = [0] * 8192
LOG12 = [8192] * 4096
_x = 1
for _i in range(4095):
    EXP12[_i] = _x
    EXP12[_i + 4095] = _x
    LOG12[_x] = _i
    _x = pm12(_x, 2)
assert _x == 1
INV12 = [0] + [EXP12[4095 - LOG12[a]] for a in range(1, 4096)]


def mul12(a: int, b: int) -> int:
    return EXP12[LOG12[a] + LOG12[b]] if (a and b) else 0


def pow12(a: int, e: int) -> int:
    if e == 0:
        return 1
    if a == 0:
        return 0
    return EXP12[(LOG12[a] * (e % 4095)) % 4095]


def tr12(a: int) -> int:
    v = 0
    t = a
    for _ in range(12):
        v ^= t
        t = mul12(t, t)
    assert v in (0, 1)
    return v


TARGET12 = [[pm12(1 << i, 1 << j) for j in range(12)] for i in range(12)]


# =============================================================================
# 2. Exact GF(2) Linear Algebra Utilities
# =============================================================================
def bits(x: int) -> list[int]:
    out = []
    while x:
        lsb = x & -x
        out.append(lsb.bit_length() - 1)
        x ^= lsb
    return out


def apply_cols(cols: list[int], x: int) -> int:
    acc = 0
    while x:
        lsb = x & -x
        acc ^= cols[lsb.bit_length() - 1]
        x ^= lsb
    return acc


def transpose_cols(cols: list[int], n_rows: int) -> list[int]:
    return [
        sum((((c >> r) & 1) << j) for j, c in enumerate(cols))
        for r in range(n_rows)
    ]


def invert_cols(cols: list[int]) -> list[int]:
    """Given n column vectors (bitmasks of height n), return columns of M^{-1}."""
    n = len(cols)
    piv: dict[int, tuple[int, int]] = {}
    for j, c in enumerate(cols):
        v = 1 << j
        x = c
        while x:
            p = x.bit_length() - 1
            if p not in piv:
                piv[p] = (x, v)
                break
            ux, uv = piv[p]
            x ^= ux
            v ^= uv
        else:
            raise ValueError("singular matrix")
    inv_c = []
    for i in range(n):
        x = 1 << i
        v = 0
        while x:
            ux, uv = piv[x.bit_length() - 1]
            x ^= ux
            v ^= uv
        inv_c.append(v)
    # Verify M * M^{-1} == I
    for i in range(n):
        assert apply_cols(cols, inv_c[i]) == (1 << i)
    return inv_c


def solve_linear_system(row_masks: list[int], rhs_vals: list[int], ncols: int) -> list[int]:
    """Solve sum_k ((row_mask>>k)&1) * W[k] == rhs_val over GF(2) for vectors W[0..ncols-1]."""
    piv: dict[int, tuple[int, int]] = {}
    for rv, rh in zip(row_masks, rhs_vals):
        while rv:
            p = rv.bit_length() - 1
            if p in piv:
                rv ^= piv[p][0]
                rh ^= piv[p][1]
            else:
                piv[p] = (rv, rh)
                break
        else:
            assert rh == 0, f"inconsistent system: {rh}"
    assert len(piv) == ncols, (len(piv), ncols)
    sol = [0] * ncols
    for b in range(ncols):
        rv, rh = piv[b]
        for b2 in range(b):
            if (rv >> b2) & 1:
                rv ^= piv[b2][0]
                rh ^= piv[b2][1]
        piv[b] = (rv, rh)
        sol[b] = rh
    return sol


def verify_scheme_144(terms: list[tuple[int, int, int]]) -> tuple[bool, int]:
    """Exact 144 basis-pair verification on native GF(2^12) mod 0x1053."""
    acc = [[0] * 12 for _ in range(12)]
    for u, v, w in terms:
        if not (0 < u < 4096 and 0 < v < 4096 and 0 < w < 4096):
            return False, 144
        ub = bits(u)
        vb = bits(v)
        for i in ub:
            row = acc[i]
            for j in vb:
                row[j] ^= w
    mismatches = 0
    for i in range(12):
        for j in range(12):
            if acc[i][j] != TARGET12[i][j]:
                mismatches += 1
    return mismatches == 0, mismatches


def code_min_distances(terms: list[tuple[int, int, int]]) -> dict:
    """Compute exact minimum Hamming distances (d_min(C_U), d_min(C_V), d_min(C_W))
    of the three [R, 12]_2 linear codes defined by a bilinear scheme, plus Griesmer bound.
    Since GF(2^12) has no zero divisors, any valid scheme MUST satisfy d_min >= 12 on all 3 modes!
    """
    r = len(terms)
    # Build 12 generator codewords (each an R-bit int) for U, V, W
    gens = [[0] * 12 for _ in range(3)]
    for idx, (u, v, w) in enumerate(terms):
        bit = 1 << idx
        for b in range(12):
            if (u >> b) & 1:
                gens[0][b] |= bit
            if (v >> b) & 1:
                gens[1][b] |= bit
            if (w >> b) & 1:
                gens[2][b] |= bit
    dmins = []
    for mode in range(3):
        g = gens[mode]
        # Gray-code sweep over all 4095 nonzero 12-bit combinations in O(4095)!
        cur = 0
        best = r + 1
        for k in range(1, 4096):
            flip_bit = (k & -k).bit_length() - 1
            cur ^= g[flip_bit]
            wt = cur.bit_count()
            if wt < best:
                best = wt
        assert best >= 12, f"Invalid field scheme: mode {mode} d_min={best} < 12"
        dmins.append(best)
    # Exact Griesmer lower bound g(12, 12) = sum_{i=0}^{11} ceil(12 / 2^i) = 31
    griesmer_12_12 = sum((12 + (1 << i) - 1) >> i for i in range(12))
    assert griesmer_12_12 == 31
    return {
        "d_min_U": dmins[0],
        "d_min_V": dmins[1],
        "d_min_W": dmins[2],
        "unconditional_griesmer_lower_bound": griesmer_12_12,
    }


# =============================================================================
# 3. Symmetries: Trace-Dual S3 Matrix, Frobenius C12, and Normal Basis C12
# =============================================================================
def build_symmetry_structures():
    # Trace-Gram matrix G[i, j] = Tr12((1<<i)*(1<<j)), symmetric & invertible
    g_cols = [
        sum((tr12(mul12(1 << i, 1 << j)) << i) for i in range(12))
        for j in range(12)
    ]
    g_inv = invert_cols(g_cols)

    # Verify full S3 symmetry of tau(a,b,c) = Tr12(a*b*c) on all 12^3 = 1728 triples
    tau_ok = True
    for i in range(12):
        for j in range(12):
            w = TARGET12[i][j]
            wt = apply_cols(g_cols, w)
            for k in range(12):
                val = (wt >> k) & 1
                if val != tr12(mul12(mul12(1 << i, 1 << j), 1 << k)):
                    tau_ok = False
    assert tau_ok

    # Frobenius sigma(x) = x^2 on primal w, and contragredient sigma* on dual u, v
    frob_w = [mul12(1 << b, 1 << b) for b in range(12)]
    frob_w_inv = invert_cols(frob_w)
    frob_u = transpose_cols(frob_w_inv, 12)
    # Check: <frob_u * u, frob_w * x> == <u, x>
    for u_bit in range(12):
        fu = frob_u[u_bit]
        for x_bit in range(12):
            fx = frob_w[x_bit]
            lhs = (fu & fx).bit_count() & 1
            rhs = int(u_bit == x_bit)
            assert lhs == rhs

    # Construct a concrete C12 Galois Normal Basis N = {theta^(2^k) : k=0..11}
    # and verify exact C12-circulant multiplication tensor on all 1728 entries!
    norm_gen = None
    norm_cols = None
    for cand in range(2, 4096):
        cols = []
        t = cand
        for _ in range(12):
            cols.append(t)
            t = mul12(t, t)
        try:
            _ = invert_cols(cols)
            norm_gen = cand
            norm_cols = cols
            break
        except ValueError:
            continue
    assert norm_gen is not None and norm_cols is not None
    to_norm = invert_cols(norm_cols)
    T_norm = [
        [apply_cols(to_norm, mul12(norm_cols[i], norm_cols[j])) for j in range(12)]
        for i in range(12)
    ]
    circulant_ok = 0
    for i in range(12):
        for j in range(12):
            for k in range(12):
                a = (T_norm[i][j] >> k) & 1
                b = (T_norm[(i + 1) % 12][(j + 1) % 12] >> ((k + 1) % 12)) & 1
                assert a == b
                circulant_ok += 1
    assert circulant_ok == 1728

    return dict(
        g_trace=g_cols,
        g_trace_inv=g_inv,
        frob_w=frob_w,
        frob_u=frob_u,
        normal_basis_generator=norm_gen,
        normal_basis_circulant_checks=circulant_ok,
    )


def apply_frob_power(frob_u, frob_w, k: int):
    cu = [1 << b for b in range(12)]
    cw = [1 << b for b in range(12)]
    for _ in range(k % 12):
        cu = [apply_cols(frob_u, c) for c in cu]
        cw = [apply_cols(frob_w, c) for c in cw]
    return cu, cw


def verify_equivariant(terms: list[tuple[int, int, int]], frob_u, frob_w, order: int) -> bool:
    step = 12 // order
    cu, cw = apply_frob_power(frob_u, frob_w, step)
    s = set(terms)
    assert len(s) == len(terms)
    for u, v, w in terms:
        img = (apply_cols(cu, u), apply_cols(cu, v), apply_cols(cw, w))
        if img not in s:
            return False
    return True


# =============================================================================
# 4. Small-Field Sub-Tensors (GF(2), GF(4), GF(8), GF(16), GF(64))
# =============================================================================
def small_gf4_terms(twist: int = 0) -> list[tuple[int, int, int]]:
    """3-term GF(4) multiplication mod 0x7.
    twist=0: symmetric (u=v); twist=1,2: asymmetric isotopy twists!
    """
    base = [(1, 1, 3), (2, 2, 1), (3, 3, 2)]
    if twist == 0:
        out = base
    else:
        # Multiply first operand by omega^twist (2 or 3), output by omega^{-twist}
        a = 2 if twist == 1 else 3
        ainv = 3 if twist == 1 else 2
        # Dual action on u: <u', x> = <u, a*x>
        mA_T = [
            sum((((pm2(a, 1 << i) >> r) & 1) << i) for i in range(2))
            for r in range(2)
        ]
        out = [(apply_cols(mA_T, u), v, pm2(ainv, w)) for u, v, w in base]
    for x in range(4):
        for y in range(4):
            acc = 0
            for u, v, w in out:
                if ((u & x).bit_count() & 1) and ((v & y).bit_count() & 1):
                    acc ^= w
            assert acc == pm2(x, y)
    return out


def small_gf8_terms(twist: int = 0) -> list[tuple[int, int, int]]:
    """6-term GF(8) multiplication mod 0xB."""
    # Symmetric 6-term Karatsuba/CRT on GF(8)
    base = []
    for i in range(3):
        w = poly_pow(2, 2 * i, MOD3)
        for j in range(3):
            if i != j:
                w ^= poly_pow(2, i + j, MOD3)
        base.append((1 << i, 1 << i, w))
    for i in range(3):
        for j in range(i + 1, 3):
            m = (1 << i) | (1 << j)
            base.append((m, m, poly_pow(2, i + j, MOD3)))
    if twist == 0:
        out = base
    else:
        a = (twist % 6) + 2
        ainv = poly_pow(a, 6, MOD3)
        mA_T = [
            sum((((pm3(a, 1 << i) >> r) & 1) << i) for i in range(3))
            for r in range(3)
        ]
        out = [(apply_cols(mA_T, u), v, pm3(ainv, w)) for u, v, w in base]
    for x in range(8):
        for y in range(8):
            acc = 0
            for u, v, w in out:
                if ((u & x).bit_count() & 1) and ((v & y).bit_count() & 1):
                    acc ^= w
            assert acc == pm3(x, y)
    return out


def small_gf16_terms(twist: int = 0) -> list[tuple[int, int, int]]:
    """9-term GF(16) multiplication mod 0x13 via GF(4)^2."""
    w4 = next(z for z in range(2, 16) if (pm4(z, z) ^ z ^ 1) == 0)
    h = next(z for z in range(2, 16) if z not in (0, 1, w4, w4 ^ 1))
    cols = [1, w4, h, pm4(w4, h)]
    to_t = invert_cols(cols)
    # 3 places over GF(4): 0, 1, inf
    ev_forms = []
    for p in (0, 1, None):
        f0 = f1 = 0
        for b in range(4):
            c = apply_cols(to_t, 1 << b)
            c0, c1 = c & 3, (c >> 2) & 3
            val = c1 if p is None else (c0 ^ (c1 if p == 1 else 0))
            if val & 1:
                f0 |= 1 << b
            if val & 2:
                f1 |= 1 << b
        ev_forms.append((f0, f1))
    rows, rhs = [], []
    for i in range(4):
        for j in range(4):
            rv = 0
            for pidx, (f0, f1) in enumerate(ev_forms):
                ap = ((f0 >> i) & 1) | (((f1 >> i) & 1) << 1)
                bp = ((f0 >> j) & 1) | (((f1 >> j) & 1) << 1)
                ab = pm2(ap, bp)
                rv |= ab << (2 * pidx)
            rows.append(rv)
            rhs.append(pm4(1 << i, 1 << j))
    W = solve_linear_system(rows, rhs, 6)
    terms = []
    for pidx, (f0, f1) in enumerate(ev_forms):
        w0, w1 = W[2 * pidx], W[2 * pidx + 1]
        for lu, lv, lw in small_gf4_terms((twist + pidx) % 3 if twist else 0):
            um = (f0 if lu & 1 else 0) ^ (f1 if lu & 2 else 0)
            vm = (f0 if lv & 1 else 0) ^ (f1 if lv & 2 else 0)
            wm = (w0 if lw & 1 else 0) ^ (w1 if lw & 2 else 0)
            terms.append((um, vm, wm))
    assert len(terms) == 9
    for x in range(16):
        for y in range(16):
            acc = 0
            for u, v, w in terms:
                if ((u & x).bit_count() & 1) and ((v & y).bit_count() & 1):
                    acc ^= w
            assert acc == pm4(x, y)
    return terms


def small_gf64_terms(twist: int = 0) -> list[tuple[int, int, int]]:
    """15-term GF(64) multiplication mod 0x43 via 5 rational places of P^1(GF(4))."""
    w4 = next(z for z in range(2, 64) if (pm6(z, z) ^ z ^ 1) == 0)
    for th in range(2, 64):
        cols = []
        tp = 1
        for _ in range(3):
            cols.extend([tp, pm6(w4, tp)])
            tp = pm6(tp, th)
        try:
            to_p = invert_cols(cols)
            break
        except ValueError:
            continue
    ev_forms = []
    for p in (0, 1, 2, 3, None):
        f0 = f1 = 0
        for b in range(6):
            coord = apply_cols(to_p, 1 << b)
            c = [(coord >> (2 * j)) & 3 for j in range(3)]
            val = c[2] if p is None else (c[0] ^ pm2(c[1], p) ^ pm2(c[2], pm2(p, p)))
            if val & 1:
                f0 |= 1 << b
            if val & 2:
                f1 |= 1 << b
        ev_forms.append((f0, f1))
    rows, rhs = [], []
    for i in range(6):
        for j in range(6):
            rv = 0
            for pidx, (f0, f1) in enumerate(ev_forms):
                ap = ((f0 >> i) & 1) | (((f1 >> i) & 1) << 1)
                bp = ((f0 >> j) & 1) | (((f1 >> j) & 1) << 1)
                ab = pm2(ap, bp)
                rv |= ab << (2 * pidx)
            rows.append(rv)
            rhs.append(pm6(1 << i, 1 << j))
    W = solve_linear_system(rows, rhs, 10)
    terms = []
    for pidx, (f0, f1) in enumerate(ev_forms):
        w0, w1 = W[2 * pidx], W[2 * pidx + 1]
        for lu, lv, lw in small_gf4_terms((twist + pidx) % 3 if twist else 0):
            um = (f0 if lu & 1 else 0) ^ (f1 if lu & 2 else 0)
            vm = (f0 if lv & 1 else 0) ^ (f1 if lv & 2 else 0)
            wm = (w0 if lw & 1 else 0) ^ (w1 if lw & 2 else 0)
            terms.append((um, vm, wm))
    assert len(terms) == 15
    for x in range(64):
        for y in range(64):
            acc = 0
            for u, v, w in terms:
                if ((u & x).bit_count() & 1) and ((v & y).bit_count() & 1):
                    acc ^= w
            assert acc == pm6(x, y)
    return terms


def lift_places(places: list[tuple[list[int], int, list[tuple[int, int, int]]]]) -> list[tuple[int, int, int]]:
    """Generic CRT/AG lifting from evaluation forms [(bit_forms, deg_k, sub_terms), ...]
    where bit_forms has length deg_k (linear masks on GF(2^12)) and sub_terms multiplies in GF(2^{deg_k}).
    """
    mul_fn = {1: lambda a, b: a & b, 2: pm2, 3: pm3, 4: pm4, 6: pm6}
    total_bits = sum(k for _, k, _ in places)
    rows, rhs = [], []
    for i in range(12):
        for j in range(12):
            rv = 0
            off = 0
            for forms, k, _ in places:
                ai = sum((((forms[b] >> i) & 1) << b) for b in range(k))
                bj = sum((((forms[b] >> j) & 1) << b) for b in range(k))
                ab = mul_fn[k](ai, bj)
                rv |= ab << off
                off += k
            rows.append(rv)
            rhs.append(TARGET12[i][j])
    W = solve_linear_system(rows, rhs, total_bits)
    terms = []
    off = 0
    for forms, k, sub_terms in places:
        wk = W[off:off + k]
        off += k
        for lu, lv, lw in sub_terms:
            um = reduce(xor, (forms[b] for b in range(k) if (lu >> b) & 1), 0)
            vm = reduce(xor, (forms[b] for b in range(k) if (lv >> b) & 1), 0)
            wm = reduce(xor, (wk[b] for b in range(k) if (lw >> b) & 1), 0)
            terms.append((um, vm, wm))
    ok, mm = verify_scheme_144(terms)
    assert ok, f"lift_places failed with {mm} mismatches"
    return terms


# =============================================================================
# 5. Construct All 11 Algebraically Distinct Exact Seeds for GF(2^12)
# =============================================================================
def build_native_76_seed() -> tuple[list[tuple[int, int, int]], list[tuple[int, int]]]:
    """Exact #76 native 42-term tensor matching free_width_arch_30/neon_bridge/check.py:base_forms(12)."""
    w4 = next(x for x in range(2, 4096) if (mul12(x, x) ^ x ^ 1) == 0)
    # Embedding [1, w4], t = 2
    cols = [mul12(pow12(2, i), v) for i in range(6) for v in (1, w4)]
    to_p = invert_cols(cols)

    def ev(k: int, degree: int, x):
        if x is None:
            return k >> 10
        v = 0
        for i in reversed(range(6)):
            a = (k >> (2 * i)) & 3
            if degree == 4:
                a = (a & 1) ^ (6 if (a & 2) else 0)
            v = poly_mul(v, x, MOD2 if degree == 2 else MOD4) ^ a
        return v

    # Basis for GF(16) matching base_forms(12): [1, 6, 2, pm4(2, 6)]
    b16 = invert_cols([1, 6, 2, pm4(2, 6)])
    places_spec = [(2, x) for x in (0, 1, 2, 3, None)] + [(4, x) for x in (2, 4, 8)]
    forms = []
    gf4_place_pairs = []
    for degree, x in places_spec:
        evc = [ev(apply_cols(to_p, 1 << j), degree, x) for j in range(12)]
        if degree == 4:
            evc = [apply_cols(b16, c) for c in evc]
            # 3 Karatsuba GF(4) sub-places: (0,1), (2,3), (0^2, 1^3)
            for jmask in (1, 2, 3):
                f0 = sum(((((c & 1) if jmask & 1 else 0) ^ (((c >> 2) & 1) if jmask & 2 else 0)) << bit)
                         for bit, c in enumerate(evc))
                f1 = sum((((((c >> 1) & 1) if jmask & 1 else 0) ^ (((c >> 3) & 1) if jmask & 2 else 0)) << bit)
                         for bit, c in enumerate(evc))
                gf4_place_pairs.append((f0, f1))
        else:
            f0 = sum((((c & 1) << bit)) for bit, c in enumerate(evc))
            f1 = sum(((((c >> 1) & 1) << bit)) for bit, c in enumerate(evc))
            gf4_place_pairs.append((f0, f1))

        masks = (
            [1, 2, 3] if degree == 2
            else [i ^ (i << 2 if j & 2 else 0) if j & 1 else i << 2 for i in (1, 2, 3) for j in (1, 2, 3)]
        )
        for m in masks:
            forms.append(sum((((c & m).bit_count() & 1) << j) for j, c in enumerate(evc)))

    assert len(forms) == 42 and len(gf4_place_pairs) == 14
    col_bits = [sum((((a >> i) & 1) << k) for k, a in enumerate(forms)) for i in range(12)]
    rows = [col_bits[i] & col_bits[j] for i in range(12) for j in range(12)]
    rhs = [TARGET12[i][j] for i in range(12) for j in range(12)]
    out_w = solve_linear_system(rows, rhs, 42)
    terms = [(f, f, w) for f, w in zip(forms, out_w)]
    ok, mm = verify_scheme_144(terms)
    assert ok, mm
    return terms, gf4_place_pairs


def build_p1_gf4_alt_asym() -> list[tuple[int, int, int]]:
    """Alternate triple of degree-2 places on P^1(GF(4)) with asymmetric GF(4) twists (rank 42)."""
    w4 = next(x for x in range(2, 4096) if (mul12(x, x) ^ x ^ 1) == 0)
    # Choose a different generator t != 2 of degree 6 over GF(4)
    th = next(x for x in range(3, 4096)
              if x not in (w4, w4 ^ 1) and pow12(x, 63) != 1 and pow12(x, 15) != 1)
    cols = [mul12(pow12(th, i), v) for i in range(6) for v in (1, w4)]
    to_p = invert_cols(cols)
    # Find all 6 irreducible quadratics over GF(4): roots in GF(16) \ GF(4)
    # In GF(16) mod 0x13: GF(4) is {0, 1, 6, 7} since pm4(6,6)^6^1 == 0
    assert (pm4(6, 6) ^ 6 ^ 1) == 0
    quad_reps = []
    seen = {0, 1, 6, 7}
    for r in range(16):
        if r not in seen:
            quad_reps.append(r)
            seen.add(r)
            seen.add(poly_pow(r, 4, MOD4))
    assert len(quad_reps) == 6
    # Choose the LAST 3 irreducible quadratics (completely disjoint from native's 3!)
    chosen_quads = quad_reps[3:]

    def ev_forms_rat(p):
        f0 = f1 = 0
        for bit in range(12):
            c = apply_cols(to_p, 1 << bit)
            if p is None:
                val = (c >> 10) & 3
            else:
                val = 0
                for j in reversed(range(6)):
                    val = pm2(val, p) ^ ((c >> (2 * j)) & 3)
            if val & 1:
                f0 |= 1 << bit
            if val & 2:
                f1 |= 1 << bit
        return [f0, f1]

    def ev_forms_quad(r16):
        fs = [0, 0, 0, 0]
        for bit in range(12):
            c = apply_cols(to_p, 1 << bit)
            val = 0
            for j in reversed(range(6)):
                a = (c >> (2 * j)) & 3
                a16 = (a & 1) ^ (6 if (a & 2) else 0)
                val = pm4(val, r16) ^ a16
            for b in range(4):
                if (val >> b) & 1:
                    fs[b] |= 1 << bit
        return fs

    places = []
    for idx, p in enumerate((0, 1, 2, 3, None)):
        places.append((ev_forms_rat(p), 2, small_gf4_terms((idx % 2) + 1)))
    for idx, r16 in enumerate(chosen_quads):
        places.append((ev_forms_quad(r16), 4, small_gf16_terms(idx + 1)))
    terms = lift_places(places)
    assert len(terms) == 42
    return terms


def build_p1_gf4_C2_equiv(frob_u, frob_w) -> list[tuple[int, int, int]]:
    """Exact C2-equivariant (sigma^6: x -> x^64) rank-42 P^1(GF(4)) scheme."""
    w4 = next(x for x in range(2, 4096) if (mul12(x, x) ^ x ^ 1) == 0)
    # Find t with t^64 = t + 1 and deg(t / GF(4)) = 6 (so t^16 != t)
    th = next(x for x in range(2, 4096) if (pow12(x, 64) ^ x) == 1 and pow12(x, 16) != x)
    cols = [mul12(pow12(th, i), v) for i in range(6) for v in (1, w4)]
    to_p = invert_cols(cols)

    def ev_rat(p):
        f0 = f1 = 0
        for bit in range(12):
            c = apply_cols(to_p, 1 << bit)
            if p is None:
                val = (c >> 10) & 3
            else:
                val = 0
                for j in reversed(range(6)):
                    val = pm2(val, p) ^ ((c >> (2 * j)) & 3)
            if val & 1:
                f0 |= 1 << bit
            if val & 2:
                f1 |= 1 << bit
        return [f0, f1]

    # Under t -> t + 1:
    # - Fixed irreducible quadratic q_fix(t) = t^2 + t + w4_small (where w4_small = 2 in GF(4) mod 7)
    #   Use normal basis {r, r+1} of GF(4)[t]/(t^2+t+2) so t->t+1 swaps the two GF(4) coordinates!
    #   Specifically for polynomial P(t) mod (t^2+t+2) = c0 + c1*t = (c0+c1)*(t+1) + c0*t?
    #   Check: (c0+c1)*(t+1) + c0*t = (c0+c1) + c1*t? No: c0*(1) + c1*t = c0*(t + (t+1)) + c1*t = (c0+c1)*t + c0*(t+1)!
    #   Let A = c0 + c1, B = c0. Then P(t) = A*t + B*(t+1).
    #   Replacing t -> t+1 gives A*(t+1) + B*t, which SWAPS A <-> B!
    #   Product: (A*t + B*(t+1))(C*t + D*(t+1)):
    #     t^2 = t + 2, (t+1)^2 = (t+1) + 2, t(t+1) = 2 = 2*(t + (t+1))
    #     So coeff of t:     A*C + 2*(A+B)*(C+D)
    #     Coeff of (t+1):    B*D + 2*(A+B)*(C+D)
    #   Notice: A*C and B*D are C2-conjugate pairs, and (A+B)*(C+D) is C2-FIXED!
    # - One C2-pair of irreducible quadratics: q1(t) = t^2 + 2*t + 1 and q2(t) = q1(t+1) = t^2 + 2*t + 2!
    #   Check irreducibility of t^2 + 2*t + 1 over GF(4):
    #     t=0->1, t=1->2, t=2->3+3+1=1, t=3->2+1+1=2 (all nonzero -> IRREDUCIBLE!)
    #   And q1(t+1) = (t^2+1) + 2*(t+1) + 1 = t^2 + 2*t + 2!
    #   For q1(t), write P(t) mod q1(t) = u0 + u1*t; for q2(t), write P(t) mod q2(t) = v0 + v1*(t+1)!
    #   Then sigma^6(P)(t) = P(t+1) satisfies:
    #     P(t+1) mod q1(t) == P(s) mod q2(s) with s = t+1 -> EXACTLY SWAPS (u0, u1) <-> (v0, v1)!
    def mod_quad_gf4(coeffs: list[int], q0: int, q1: int) -> tuple[int, int]:
        r = list(coeffs)
        for d in range(len(r) - 1, 1, -1):
            c = r[d]
            if c:
                r[d - 1] ^= pm2(c, q1)
                r[d - 2] ^= pm2(c, q0)
                r[d] = 0
        return r[0], r[1]

    def poly_coeffs_of_bit(bit: int) -> list[int]:
        c = apply_cols(to_p, 1 << bit)
        return [(c >> (2 * j)) & 3 for j in range(6)]

    # Build 14 GF(4)-evaluation pairs (f0, f1) corresponding to the 14 Karatsuba GF(4) products:
    # 5 rational places + 3 normal-basis products for q_fix + 3 for q1 + 3 for q2
    ev14 = [ev_rat(p) for p in (0, 1, 2, 3, None)]

    # q_fix: t^2 + t + 2 => q0=2, q1=1; normal coords A = r0^r1, B = r0, S = A^B = r1
    for kind in (0, 1, 2):
        f0 = f1 = 0
        for bit in range(12):
            r0, r1 = mod_quad_gf4(poly_coeffs_of_bit(bit), 2, 1)
            val = (r0 ^ r1) if kind == 0 else (r0 if kind == 1 else r1)
            if val & 1:
                f0 |= 1 << bit
            if val & 2:
                f1 |= 1 << bit
        ev14.append([f0, f1])

    # q1: t^2 + 2t + 1 (q0=1, q1=2) in basis (1, t): (r0, r1, r0^r1)
    for kind in (0, 1, 2):
        f0 = f1 = 0
        for bit in range(12):
            r0, r1 = mod_quad_gf4(poly_coeffs_of_bit(bit), 1, 2)
            val = r0 if kind == 0 else (r1 if kind == 1 else (r0 ^ r1))
            if val & 1:
                f0 |= 1 << bit
            if val & 2:
                f1 |= 1 << bit
        ev14.append([f0, f1])

    # q2: t^2 + 2t + 2 (q0=2, q1=2) in basis (1, t+1): r0 + r1*t = (r0^r1)*1 + r1*(t+1)!
    for kind in (0, 1, 2):
        f0 = f1 = 0
        for bit in range(12):
            r0, r1 = mod_quad_gf4(poly_coeffs_of_bit(bit), 2, 2)
            u0, u1 = r0 ^ r1, r1
            val = u0 if kind == 0 else (u1 if kind == 1 else (u0 ^ u1))
            if val & 1:
                f0 |= 1 << bit
            if val & 2:
                f1 |= 1 << bit
        ev14.append([f0, f1])

    places = [(ev, 2, small_gf4_terms(0)) for ev in ev14]
    terms = lift_places(places)
    assert len(terms) == 42
    assert verify_equivariant(terms, frob_u, frob_w, 2)
    return terms


def build_p1_gf4_C3_equiv(frob_u, frob_w) -> list[tuple[int, int, int]]:
    """Exact C3-equivariant (sigma^4: x -> x^16) rank-42 P^1(GF(4)) scheme."""
    w4 = next(x for x in range(2, 4096) if (mul12(x, x) ^ x ^ 1) == 0)
    # Find t with t^16 = w4 * t (so t^15 = w4) -> deg(t / GF(4)) = 6!
    th = next(x for x in range(2, 4096) if pow12(x, 16) == mul12(w4, x))
    cols = [mul12(pow12(th, i), v) for i in range(6) for v in (1, w4)]
    to_p = invert_cols(cols)
    # Note: sigma^4(c0 + c1*t + ...) = c0 + c1*(w4*t) + c2*(w4^2*t^2) + ... = P(w4 * t)!
    # In small GF(4) mod 7, our embedding mapped 2 -> w4! Check:
    # ev(w4 * 1) = 2. So sigma^4 acts on P(t) as t -> 2*t in GF(4)[t]!
    assert apply_cols(to_p, w4) == 2

    def poly_coeffs_of_bit(bit: int) -> list[int]:
        c = apply_cols(to_p, 1 << bit)
        return [(c >> (2 * j)) & 3 for j in range(6)]

    def ev_rat(p):
        f0 = f1 = 0
        for bit in range(12):
            c = poly_coeffs_of_bit(bit)
            if p is None:
                val = c[5]
            else:
                val = 0
                for j in reversed(range(6)):
                    val = pm2(val, p) ^ c[j]
            if val & 1:
                f0 |= 1 << bit
            if val & 2:
                f1 |= 1 << bit
        return [f0, f1]

    def mod_quad_gf4(coeffs: list[int], q0: int, q1: int) -> tuple[int, int]:
        r = list(coeffs)
        for d in range(len(r) - 1, 1, -1):
            c = r[d]
            if c:
                r[d - 1] ^= pm2(c, q1)
                r[d - 2] ^= pm2(c, q0)
                r[d] = 0
        return r[0], r[1]

    # 5 rational places (0, inf fixed; {1, 2, 3} is a 3-cycle!)
    ev14 = [ev_rat(p) for p in (0, 1, 2, 3, None)]
    # 3-cycle of irreducible quadratics under s = 2^k * t (k=0,1,2):
    # q(s) = s^2 + s + 2 = 0 (irreducible over GF(4)!)
    # For s = alpha * t (alpha in {1, 2, 3}), s^2 + s + 2 = 0 <=> t^2 + alpha^{-1}*t + 2*alpha^{-2} = 0!
    # In basis (1, s) = (1, alpha*t): r0 + r1*t = r0 + (r1 * alpha^{-1}) * s!
    for alpha in (1, 2, 3):
        ainv = poly_pow(alpha, 2, MOD2)
        q1 = ainv
        q0 = pm2(2, pm2(ainv, ainv))
        for kind in (0, 1, 2):
            f0 = f1 = 0
            for bit in range(12):
                r0, r1 = mod_quad_gf4(poly_coeffs_of_bit(bit), q0, q1)
                u0, u1 = r0, pm2(r1, ainv)
                val = u0 if kind == 0 else (u1 if kind == 1 else (u0 ^ u1))
                if val & 1:
                    f0 |= 1 << bit
                if val & 2:
                    f1 |= 1 << bit
            ev14.append([f0, f1])

    places = [(ev, 2, small_gf4_terms(0)) for ev in ev14]
    terms = lift_places(places)
    assert len(terms) == 42
    assert verify_equivariant(terms, frob_u, frob_w, 3)
    return terms


def build_p1_gf8_seeds(frob_u, frob_w):
    """Two transverse GF(8) subfield seeds (7 rational places of P^1(GF(8)), 7x6 = 42):
    1) P1_GF8_42_rat (general generator + asymmetric GF(8) leaves) + its 7 GF(8) place triples
    2) P1_GF8_42_C2_equiv (exact C2-equivariant using t^64 = t + 1, inf + 3 pairs {a, a+1})
    """
    # Embed GF(8) mod 0xB into GF(2^12): find root of z^3 + z + 1 = 0
    g8 = next(z for z in range(2, 4096) if (pow12(z, 3) ^ z ^ 1) == 0)
    emb8 = [1, g8, mul12(g8, g8)]
    for a in range(8):
        for b in range(8):
            assert apply_cols(emb8, pm3(a, b)) == mul12(apply_cols(emb8, a), apply_cols(emb8, b))

    def make_gf8_seed(th: int, pts: list, twists: list[int]):
        cols = [mul12(pow12(th, i), e) for i in range(4) for e in emb8]
        to_p = invert_cols(cols)
        places = []
        gf8_triples = []
        for idx, p in enumerate(pts):
            fs = [0, 0, 0]
            for bit in range(12):
                c = apply_cols(to_p, 1 << bit)
                if p is None:
                    val = (c >> 9) & 7
                else:
                    val = 0
                    for j in reversed(range(4)):
                        val = pm3(val, p) ^ ((c >> (3 * j)) & 7)
                for b in range(3):
                    if (val >> b) & 1:
                        fs[b] |= 1 << bit
            gf8_triples.append(tuple(fs))
            places.append((fs, 3, small_gf8_terms(twists[idx])))
        terms = lift_places(places)
        assert len(terms) == 42
        return terms, gf8_triples

    # Seed 1: general generator t=2, 7 points (0,1,2,3,4,5,None), mixed twists
    t_gen = next(x for x in range(2, 4096) if pow12(x, 63) != 1)
    terms_rat, gf8_triples = make_gf8_seed(t_gen, [0, 1, 2, 3, 4, 5, None], [0, 1, 2, 3, 4, 5, 0])

    # Seed 2: exact C2-equivariant using t^64 = t + 1 (since GF(8) subset GF(64)!)
    # Under t -> t + 1: None (inf) is fixed, and {0,1}, {2,3}, {4,5}, {6,7} are 4 pairs!
    th_c2 = next(x for x in range(2, 4096) if (pow12(x, 64) ^ x) == 1)
    terms_c2, _ = make_gf8_seed(th_c2, [None, 0, 1, 2, 3, 4, 5], [0] * 7)
    assert verify_equivariant(terms_c2, frob_u, frob_w, 2)
    return terms_rat, gf8_triples, terms_c2


def build_elliptic_E9_GF4_42() -> list[tuple[int, int, int]]:
    """Genus-1 Chudnovsky-Chudnovsky on supersingular E/GF(4): y^2 + y = x^3.
    9 GF(4)-rational places (9x3=27) + 1 degree-3 place GF(64) (1x15=15) = 42!
    """
    w4 = next(x for x in range(2, 4096) if (mul12(x, x) ^ x ^ 1) == 0)
    emb4 = [1, w4]
    # Also embed GF(64) mod 0x43 inside GF(2^12) and GF(4) inside GF(64)
    w4_in_64 = next(z for z in range(2, 64) if (pm6(z, z) ^ z ^ 1) == 0)
    # 8 affine GF(4)-rational points on y^2 + y = x^3
    aff_pts = []
    for x in range(4):
        x3 = pm2(pm2(x, x), x)
        for y in range(4):
            if (pm2(y, y) ^ y) == x3:
                aff_pts.append((x, y))
    assert len(aff_pts) == 8  # + P_inf = 9 rational points!

    # Find a degree-6 place Q = (xQ, yQ) in E(GF(2^12)) such that ev_Q: L(6 P_inf) -> GF(2^12)
    # has full rank 12 over GF(2), where L(6 P_inf) = span_{GF(4)}{1, x, y, x^2, x*y, x^3}!
    to_L6 = None
    for xQ in range(2, 4096):
        rhs = pow12(xQ, 3)
        # Solve y^2 + y = rhs in GF(2^12) (exists iff Tr12(rhs) == 0)
        if tr12(rhs) != 0:
            continue
        # Find yQ quickly by solving linear map y -> y^2 + y
        # Or trace-half formula: sum_{i=0..11} c_i rhs^{2^i} using any element with Tr=1
        # Simple linear solve once:
        if xQ == 2:
            pass
        # Direct search for yQ via GF(2) solve of y^2 + y = rhs
        yQ = None
        # Precompute y->y^2+y inverse once outside loop? Easy: do it below!
        break

    # Precompute solver for y^2 + y = rhs in GF(2^12)
    as_piv: dict[int, tuple[int, int]] = {}
    for b in range(12):
        y = 1 << b
        v = mul12(y, y) ^ y
        x = v
        sol = y
        while x:
            p = x.bit_length() - 1
            if p not in as_piv:
                as_piv[p] = (x, sol)
                break
            ux, us = as_piv[p]
            x ^= ux
            sol ^= us

    def solve_y2_y(rhs: int):
        x = rhs
        sol = 0
        while x:
            p = x.bit_length() - 1
            if p not in as_piv:
                return None
            ux, us = as_piv[p]
            x ^= ux
            sol ^= us
        assert (mul12(sol, sol) ^ sol) == rhs
        return sol

    for xQ in range(2, 4096):
        if pow12(xQ, 63) == 1 or pow12(xQ, 15) == 1:
            continue
        yQ = solve_y2_y(pow12(xQ, 3))
        if yQ is None:
            continue
        monos = [1, xQ, yQ, mul12(xQ, xQ), mul12(xQ, yQ), pow12(xQ, 3)]
        cols = [mul12(m, e) for m in monos for e in emb4]
        try:
            to_L6 = invert_cols(cols)
            break
        except ValueError:
            continue
    assert to_L6 is not None

    # Find a degree-3 place R = (xR, yR) in E(GF(64)) \ E(GF(4)) such that ev_B has full rank 24!
    # Basis of L(6 P_inf) in GF(4): [1, x, y, x^2, xy, x^3]
    def eval_L6_gf4(coeffs4: list[int], pt) -> int:
        if pt is None:
            return coeffs4[5]  # leading x^3 coefficient = value at P_inf!
        x, y = pt
        x2 = pm2(x, x)
        x3 = pm2(x2, x)
        vals = [1, x, y, x2, pm2(x, y), x3]
        acc = 0
        for c, v in zip(coeffs4, vals):
            acc ^= pm2(c, v)
        return acc

    def emb4_to_64(c: int) -> int:
        return (c & 1) ^ (w4_in_64 if (c & 2) else 0)

    def eval_L6_gf64(coeffs4: list[int], xR: int, yR: int) -> int:
        x2 = pm6(xR, xR)
        x3 = pm6(x2, xR)
        vals = [1, xR, yR, x2, pm6(xR, yR), x3]
        acc = 0
        for c, v in zip(coeffs4, vals):
            acc ^= pm6(emb4_to_64(c), v)
        return acc

    # Precompute GF(4) coeffs of each of the 12 native basis bits
    bit_coeffs = [
        [(apply_cols(to_L6, 1 << bit) >> (2 * j)) & 3 for j in range(6)]
        for bit in range(12)
    ]

    rat_places = []
    for pt in aff_pts + [None]:
        f0 = f1 = 0
        for bit in range(12):
            val = eval_L6_gf4(bit_coeffs[bit], pt)
            if val & 1:
                f0 |= 1 << bit
            if val & 2:
                f1 |= 1 << bit
        rat_places.append(([f0, f1], 2, small_gf4_terms(0)))

    # Search for a valid degree-3 place R = (xR, yR) in E(GF(64)) \ E(GF(4))
    gf4_in_64 = {0, 1, w4_in_64, w4_in_64 ^ 1}
    for xR in range(64):
        x3 = poly_pow(xR, 3, MOD6)
        for yR in range(64):
            if (pm6(yR, yR) ^ yR) != x3:
                continue
            if xR in gf4_in_64 and yR in gf4_in_64:
                continue
            fs = [0] * 6
            for bit in range(12):
                val = eval_L6_gf64(bit_coeffs[bit], xR, yR)
                for b in range(6):
                    if (val >> b) & 1:
                        fs[b] |= 1 << bit
            try:
                terms = lift_places(rat_places + [(fs, 6, small_gf64_terms(0))])
                assert len(terms) == 42
                return terms
            except AssertionError:
                continue
    raise RuntimeError("No valid degree-3 place found on E9/GF(4)")


def build_elliptic_E8_GF4_42() -> list[tuple[int, int, int]]:
    """Genus-1 Chudnovsky-Chudnovsky on E'/GF(4): y^2 + x*y = x^3 + 1.
    8 GF(4)-rational places (8x3=24) + 2 degree-2 places GF(16) (2x9=18) = 42!
    """
    w4 = next(x for x in range(2, 4096) if (mul12(x, x) ^ x ^ 1) == 0)
    emb4 = [1, w4]
    w4_in_16 = 6
    assert (pm4(w4_in_16, w4_in_16) ^ w4_in_16 ^ 1) == 0

    aff_pts = []
    for x in range(4):
        rhs = pm2(pm2(x, x), x) ^ 1
        for y in range(4):
            if (pm2(y, y) ^ pm2(x, y)) == rhs:
                aff_pts.append((x, y))
    assert len(aff_pts) == 7  # + P_inf = 8 rational points!

    # Precompute solver for z^2 + z = r in GF(2^12)
    as_piv: dict[int, tuple[int, int]] = {}
    for b in range(12):
        y = 1 << b
        v = mul12(y, y) ^ y
        x = v
        sol = y
        while x:
            p = x.bit_length() - 1
            if p not in as_piv:
                as_piv[p] = (x, sol)
                break
            ux, us = as_piv[p]
            x ^= ux
            sol ^= us

    def solve_z2_z(rhs: int):
        x = rhs
        sol = 0
        while x:
            p = x.bit_length() - 1
            if p not in as_piv:
                return None
            ux, us = as_piv[p]
            x ^= ux
            sol ^= us
        return sol

    # Find degree-6 place Q = (xQ, yQ) in E'(GF(2^12)) giving full-rank ev_Q on L(6 P_inf)
    to_L6 = None
    for xQ in range(2, 4096):
        if pow12(xQ, 63) == 1 or pow12(xQ, 15) == 1:
            continue
        # Substitute y = xQ * z: z^2 + z = (xQ^3 + 1) / xQ^2
        rhs = mul12(pow12(xQ, 3) ^ 1, INV12[mul12(xQ, xQ)])
        zQ = solve_z2_z(rhs)
        if zQ is None:
            continue
        yQ = mul12(xQ, zQ)
        assert (mul12(yQ, yQ) ^ mul12(xQ, yQ)) == (pow12(xQ, 3) ^ 1)
        monos = [1, xQ, yQ, mul12(xQ, xQ), mul12(xQ, yQ), pow12(xQ, 3)]
        cols = [mul12(m, e) for m in monos for e in emb4]
        try:
            to_L6 = invert_cols(cols)
            break
        except ValueError:
            continue
    assert to_L6 is not None

    bit_coeffs = [
        [(apply_cols(to_L6, 1 << bit) >> (2 * j)) & 3 for j in range(6)]
        for bit in range(12)
    ]

    def eval_L6_gf4(coeffs4: list[int], pt) -> int:
        if pt is None:
            return coeffs4[5]
        x, y = pt
        x2 = pm2(x, x)
        vals = [1, x, y, x2, pm2(x, y), pm2(x2, x)]
        acc = 0
        for c, v in zip(coeffs4, vals):
            acc ^= pm2(c, v)
        return acc

    def emb4_to_16(c: int) -> int:
        return (c & 1) ^ (w4_in_16 if (c & 2) else 0)

    def eval_L6_gf16(coeffs4: list[int], xR: int, yR: int) -> int:
        x2 = pm4(xR, xR)
        vals = [1, xR, yR, x2, pm4(xR, yR), pm4(x2, xR)]
        acc = 0
        for c, v in zip(coeffs4, vals):
            acc ^= pm4(emb4_to_16(c), v)
        return acc

    rat_places = []
    for pt in aff_pts + [None]:
        f0 = f1 = 0
        for bit in range(12):
            val = eval_L6_gf4(bit_coeffs[bit], pt)
            if val & 1:
                f0 |= 1 << bit
            if val & 2:
                f1 |= 1 << bit
        rat_places.append(([f0, f1], 2, small_gf4_terms(0)))

    # Collect all 4 degree-2 places in E'(GF(16)) \ E'(GF(4))
    gf4_in_16 = {0, 1, w4_in_16, w4_in_16 ^ 1}
    deg2_reps = []
    seen = set()
    for xR in range(16):
        rhs = poly_pow(xR, 3, MOD4) ^ 1
        for yR in range(16):
            if (pm4(yR, yR) ^ pm4(xR, yR)) != rhs:
                continue
            if xR in gf4_in_16 and yR in gf4_in_16:
                continue
            if (xR, yR) in seen:
                continue
            conj = (poly_pow(xR, 4, MOD4), poly_pow(yR, 4, MOD4))
            seen.add((xR, yR))
            seen.add(conj)
            deg2_reps.append((xR, yR))
    assert len(deg2_reps) == 4

    for i in range(len(deg2_reps)):
        for j in range(i + 1, len(deg2_reps)):
            extra = []
            for xR, yR in (deg2_reps[i], deg2_reps[j]):
                fs = [0] * 4
                for bit in range(12):
                    val = eval_L6_gf16(bit_coeffs[bit], xR, yR)
                    for b in range(4):
                        if (val >> b) & 1:
                            fs[b] |= 1 << bit
                extra.append((fs, 4, small_gf16_terms(0)))
            try:
                terms = lift_places(rat_places + extra)
                assert len(terms) == 42
                return terms
            except AssertionError:
                continue
    raise RuntimeError("No valid pair of degree-2 places found on E8/GF(4)")


def build_tower_gf64x2_45_C2(frob_u, frob_w) -> list[tuple[int, int, int]]:
    """Normal-basis C2-equivariant GF(64)^2 seed (15 fixed + 15 pairs = 45)."""
    # Embed GF(64) mod 0x43 into GF(2^12): find root of z^6 + z + 1 = 0
    g6 = next(z for z in range(2, 4096) if (pow12(z, 6) ^ z ^ 1) == 0)
    emb6 = [pow12(g6, i) for i in range(6)]
    for a in range(64):
        for b in range(64):
            assert apply_cols(emb6, pm6(a, b)) == mul12(apply_cols(emb6, a), apply_cols(emb6, b))
    # Pick e with e^64 = e + 1 => {e, e+1} is a C2-normal basis of GF(4096)/GF(64)!
    e = next(x for x in range(2, 4096) if (pow12(x, 64) ^ x) == 1)
    eb = e ^ 1
    cols = [mul12(e, v) for v in emb6] + [mul12(eb, v) for v in emb6]
    to_n = invert_cols(cols)
    # 3 GF(64) evaluations: x0, x1, x0^x1
    ev3 = []
    for mode in (0, 1, 2):
        fs = [0] * 6
        for bit in range(12):
            c = apply_cols(to_n, 1 << bit)
            c0, c1 = c & 63, (c >> 6) & 63
            val = c0 if mode == 0 else (c1 if mode == 1 else (c0 ^ c1))
            for b in range(6):
                if (val >> b) & 1:
                    fs[b] |= 1 << bit
        ev3.append(fs)
    terms = lift_places([(fs, 6, small_gf64_terms(0)) for fs in ev3])
    assert len(terms) == 45
    assert verify_equivariant(terms, frob_u, frob_w, 2)
    return terms


def build_p1_gf16_45() -> list[tuple[int, int, int]]:
    """5 rational places on P^1(GF(16)) (5x9 = 45)."""
    g16 = next(z for z in range(2, 4096) if (pow12(z, 4) ^ z ^ 1) == 0)
    emb16 = [pow12(g16, i) for i in range(4)]
    th = next(x for x in range(2, 4096) if pow12(x, 15) != 1 and pow12(x, 63) != 1)
    cols = [mul12(pow12(th, i), v) for i in range(3) for v in emb16]
    to_p = invert_cols(cols)
    places = []
    for idx, p in enumerate((0, 1, 2, 3, None)):
        fs = [0] * 4
        for bit in range(12):
            c = apply_cols(to_p, 1 << bit)
            if p is None:
                val = (c >> 8) & 15
            else:
                val = 0
                for j in reversed(range(3)):
                    val = pm4(val, p) ^ ((c >> (4 * j)) & 15)
            for b in range(4):
                if (val >> b) & 1:
                    fs[b] |= 1 << bit
        places.append((fs, 4, small_gf16_terms(idx % 3)))
    terms = lift_places(places)
    assert len(terms) == 45
    return terms


def build_karatsuba_54_pure_poly() -> list[tuple[int, int, int]]:
    """Pure GF(2)[x] 2-level Karatsuba mod 0x1053 (3x3x6 = 54 terms, ZERO subfield/AG structure)."""
    # 3-bit symmetric polynomial product: 6 terms for deg<3 x deg<3 -> deg<=4
    def poly3_terms(shift: int) -> list[tuple[int, int, int]]:
        # Returns (u_mask, v_mask, deg_poly_mask) for 3-bit slice at bit offset `shift`
        # Products: a0b0 (x^0), a1b1 (x^2), a2b2 (x^4),
        # (a0+a1)(b0+b1) -> x, (a0+a2)(b0+b2) -> x^2, (a1+a2)(b1+b2) -> x^3
        # Output poly bits for each of the 6 terms:
        # a0b0: 1 + x + x^2 = 7? Check:
        # (a0+a1)(b0+b1) = a0b0 + a1b1 + (a0b1+a1b0) => x coeff = (a0+a1)(b0+b1) ^ a0b0 ^ a1b1
        # (a0+a2)(b0+b2) = a0b0 + a2b2 + (a0b2+a2b0) => x^2 coeff = a1b1 ^ (a0+a2)(b0+b2) ^ a0b0 ^ a2b2
        # (a1+a2)(b1+b2) = a1b1 + a2b2 + (a1b2+a2b1) => x^3 coeff = (a1+a2)(b1+b2) ^ a1b1 ^ a2b2
        # So:
        #   a0b0           -> 1 ^ x ^ x^2 = 0b00111
        #   a1b1           -> x ^ x^2 ^ x^3 = 0b01110
        #   a2b2           -> x^2 ^ x^3 ^ x^4 = 0b11100
        #   (a0+a1)(b0+b1) -> x = 0b00010
        #   (a0+a2)(b0+b2) -> x^2 = 0b00100
        #   (a1+a2)(b1+b2) -> x^3 = 0b01000
        b0, b1, b2 = 1 << shift, 2 << shift, 4 << shift
        return [
            (b0, b0, 0b00111),
            (b1, b1, 0b01110),
            (b2, b2, 0b11100),
            (b0 | b1, b0 | b1, 0b00010),
            (b0 | b2, b0 | b2, 0b00100),
            (b1 | b2, b1 | b2, 0b01000),
        ]

    # 6-bit polynomial product = 3 x 3-bit products (lo, hi, lo^hi) -> 18 terms (deg<=10)
    def poly6_terms(base_shift: int) -> list[tuple[int, int, int]]:
        lo = poly3_terms(base_shift)
        hi = poly3_terms(base_shift + 3)
        sm = [(u | (u << 3), v | (v << 3), p) for u, v, p in lo]
        out = []
        # P(x) = lo + x^3*(sm ^ lo ^ hi) + x^6*hi = lo*(1^x^3) ^ hi*(x^3^x^6) ^ sm*(x^3)
        for u, v, p in lo:
            out.append((u, v, p ^ (p << 3)))
        for u, v, p in hi:
            out.append((u, v, (p << 3) ^ (p << 6)))
        for u, v, p in sm:
            out.append((u, v, p << 3))
        return out

    # 12-bit polynomial product = 3 x 6-bit products -> 54 terms (deg<=22), reduced mod 0x1053
    def reduce_poly23(p: int) -> int:
        res = 0
        for deg in range(23):
            if (p >> deg) & 1:
                res ^= pow12(2, deg)
        return res

    lo6 = poly6_terms(0)
    hi6 = poly6_terms(6)
    sm6 = [(u | (u << 6), v | (v << 6), p) for u, v, p in lo6]
    terms = []
    for u, v, p in lo6:
        terms.append((u, v, reduce_poly23(p ^ (p << 6))))
    for u, v, p in hi6:
        terms.append((u, v, reduce_poly23((p << 6) ^ (p << 12))))
    for u, v, p in sm6:
        terms.append((u, v, reduce_poly23(p << 6)))
    assert len(terms) == 54
    ok, mm = verify_scheme_144(terms)
    assert ok, mm
    return terms


def build_p1_gf2_45() -> list[tuple[int, int, int]]:
    """Direct P^1(GF(2)) CRT: 3 deg-1 + 1 deg-2 + 2 deg-3 + 3 deg-4 = deg 23 -> 3+3+12+27 = 45."""
    # Native polynomial basis {1, x, ..., x^11} mod 0x1053 IS already GF(2)[x] of degree < 12!
    places = []
    # 3 deg-1 places: x=0, x=1, x=inf
    places.append(([1], 1, [(1, 1, 1)]))
    places.append(([4095], 1, [(1, 1, 1)]))
    places.append(([1 << 11], 1, [(1, 1, 1)]))
    # 1 deg-2 place: x^2 + x + 1 (root 2 in GF(4) mod 7)
    f2 = [0, 0]
    for bit in range(12):
        val = poly_pow(2, bit, MOD2)
        if val & 1:
            f2[0] |= 1 << bit
        if val & 2:
            f2[1] |= 1 << bit
    places.append((f2, 2, small_gf4_terms(0)))
    # 2 deg-3 places: roots 2 (x^3+x+1) and 3 (x^3+x^2+1) in GF(8) mod 0xB
    for root in (2, 3):
        f3 = [0, 0, 0]
        for bit in range(12):
            val = poly_pow(root, bit, MOD3)
            for b in range(3):
                if (val >> b) & 1:
                    f3[b] |= 1 << bit
        places.append((f3, 3, small_gf8_terms(0)))
    # 3 deg-4 places: 3 Frobenius-distinct degree-4 elements in GF(16) mod 0x13: roots 2, 3, 7?
    # Check orbits under x -> x^2 in GF(16): {2,4,8,3} (mod x^4+x+1), {7,14,13,11}, {5,10} (deg 2!), {9,12,15,6}?
    # Find 3 distinct degree-4 Frobenius orbits programmatically!
    deg4_reps = []
    seen = {0, 1}
    for r in range(2, 16):
        if r in seen:
            continue
        orb = []
        t = r
        while t not in orb:
            orb.append(t)
            t = pm4(t, t)
        for z in orb:
            seen.add(z)
        if len(orb) == 4:
            deg4_reps.append(r)
    assert len(deg4_reps) == 3
    for root in deg4_reps:
        f4 = [0, 0, 0, 0]
        for bit in range(12):
            val = poly_pow(root, bit, MOD4)
            for b in range(4):
                if (val >> b) & 1:
                    f4[b] |= 1 << bit
        places.append((f4, 4, small_gf16_terms(0)))
    terms = lift_places(places)
    assert len(terms) == 45
    return terms


def build_karatsuba_54_pure_poly() -> list[tuple[int, int, int]]:
    """Pure GF(2)[x] 2-level Karatsuba mod 0x1053 (3x3x6 = 54 terms, ZERO subfield/AG structure)."""
    # 3-bit symmetric polynomial product: 6 terms for deg<3 x deg<3 -> deg<=4
    def poly3_terms(shift: int) -> list[tuple[int, int, int]]:
        # Returns (u_mask, v_mask, deg_poly_mask) for 3-bit slice at bit offset `shift`
        # Products: a0b0 (x^0), a1b1 (x^2), a2b2 (x^4),
        # (a0+a1)(b0+b1) -> x, (a0+a2)(b0+b2) -> x^2, (a1+a2)(b1+b2) -> x^3
        # Output poly bits for each of the 6 terms:
        # a0b0: 1 + x + x^2 = 7? Check:
        # (a0+a1)(b0+b1) = a0b0 + a1b1 + (a0b1+a1b0) => x coeff = (a0+a1)(b0+b1) ^ a0b0 ^ a1b1
        # (a0+a2)(b0+b2) = a0b0 + a2b2 + (a0b2+a2b0) => x^2 coeff = a1b1 ^ (a0+a2)(b0+b2) ^ a0b0 ^ a2b2
        # (a1+a2)(b1+b2) = a1b1 + a2b2 + (a1b2+a2b1) => x^3 coeff = (a1+a2)(b1+b2) ^ a1b1 ^ a2b2
        # So:
        #   a0b0           -> 1 ^ x ^ x^2 = 0b00111
        #   a1b1           -> x ^ x^2 ^ x^3 = 0b01110
        #   a2b2           -> x^2 ^ x^3 ^ x^4 = 0b11100
        #   (a0+a1)(b0+b1) -> x = 0b00010
        #   (a0+a2)(b0+b2) -> x^2 = 0b00100
        #   (a1+a2)(b1+b2) -> x^3 = 0b01000
        b0, b1, b2 = 1 << shift, 2 << shift, 4 << shift
        return [
            (b0, b0, 0b00111),
            (b1, b1, 0b01110),
            (b2, b2, 0b11100),
            (b0 | b1, b0 | b1, 0b00010),
            (b0 | b2, b0 | b2, 0b00100),
            (b1 | b2, b1 | b2, 0b01000),
        ]

    # 6-bit polynomial product = 3 x 3-bit products (lo, hi, lo^hi) -> 18 terms (deg<=10)
    def poly6_terms(base_shift: int) -> list[tuple[int, int, int]]:
        lo = poly3_terms(base_shift)
        hi = poly3_terms(base_shift + 3)
        sm = [(u | (u << 3), v | (v << 3), p) for u, v, p in lo]
        out = []
        # P(x) = lo + x^3*(sm ^ lo ^ hi) + x^6*hi = lo*(1^x^3) ^ hi*(x^3^x^6) ^ sm*(x^3)
        for u, v, p in lo:
            out.append((u, v, p ^ (p << 3)))
        for u, v, p in hi:
            out.append((u, v, (p << 3) ^ (p << 6)))
        for u, v, p in sm:
            out.append((u, v, p << 3))
        return out

    # 12-bit polynomial product = 3 x 6-bit products -> 54 terms (deg<=22), reduced mod 0x1053
    def reduce_poly23(p: int) -> int:
        res = 0
        for deg in range(23):
            if (p >> deg) & 1:
                res ^= pow12(2, deg)
        return res

    lo6 = poly6_terms(0)
    hi6 = poly6_terms(6)
    sm6 = [(u | (u << 6), v | (v << 6), p) for u, v, p in lo6]
    terms = []
    for u, v, p in lo6:
        terms.append((u, v, reduce_poly23(p ^ (p << 6))))
    for u, v, p in hi6:
        terms.append((u, v, reduce_poly23((p << 6) ^ (p << 12))))
    for u, v, p in sm6:
        terms.append((u, v, reduce_poly23(p << 6)))
    assert len(terms) == 54
    ok, mm = verify_scheme_144(terms)
    assert ok, mm
    return terms


# =============================================================================
# 6. Pin Prior Sources & Cross-Check Native 42-Term Tensor Against neon_bridge
# =============================================================================
def pin_prior_sources(native_terms: list[tuple[int, int, int]]) -> dict:
    p_bridge = RESEARCH_ROOT / "free_width_arch_30" / "neon_bridge" / "check.py"
    p_walk = RESEARCH_ROOT / "s3_chien_s2_council_01" / "neon_walk" / "check.py"
    p_pol = RESEARCH_ROOT / "source76" / "THEOREM_POLARIZED_GF16_R5.md"
    p_res = STRIKE_ROOT / "dqi_astra76_grandfusion_q889" / "RESULTS.json"
    p_tensor = RESEARCH_ROOT / "source76" / "tensor.py"

    pinned = {}
    for label, path in [
        ("neon_bridge_check", p_bridge),
        ("neon_walk_check", p_walk),
        ("theorem_polarized_gf16", p_pol),
        ("astra76_results_json", p_res),
        ("source76_tensor_py", p_tensor),
    ]:
        assert path.exists(), f"Missing pinned source: {path}"
        pinned[label] = {
            "path": str(path.relative_to(STRIKE_ROOT)).replace("\\", "/"),
            "sha256": sha256_file(path),
        }

    # Verify neon_bridge SHA-256 matches BRIEF.md pin
    assert pinned["neon_bridge_check"]["sha256"] == (
        "1da17fea3f883c931b350dc7baa51e824d7962c390c0bcd677d5c1576d23f05d"
    )
    # Cross-check #76 certified constants from RESULTS.json
    res76 = json.loads(p_res.read_text(encoding="utf-8"))
    assert res76["Q"] == 889 and res76["static_T"] == 325796
    pinned["certified_76_anchor"] = {
        "Q": res76["Q"],
        "static_T": res76["static_T"],
        "mean_T": res76["official_mean_T"],
        "mean_score_B": round(res76["official_mean_score"] / 1e9, 9),
        "sha256": res76["sha256"],
    }
    return pinned


# =============================================================================
# 7. Compile & Execute Clean-Room C++20 Meta Flip-Graph Engine
# =============================================================================
def run_cpp_engine(mode: str, sym: dict, gf4_places, gf8_places, seeds: list[tuple[str, int, list[tuple[int, int, int]]]]) -> dict:
    cpp_src = HERE / "mul12_search.cpp"
    exe_path = HERE / "_mul12_search_transient.exe"
    assert cpp_src.exists()

    env = os.environ.copy()
    env["TEMP"] = str(HERE)
    env["TMP"] = str(HERE)
    env["CUDA_VISIBLE_DEVICES"] = ""

    # Prepare stdin payload
    lines = [
        f"{mode} {MASTER_SEED}",
        " ".join(str(x) for x in sym["g_trace"]),
        " ".join(str(x) for x in sym["g_trace_inv"]),
        " ".join(str(x) for x in sym["frob_w"]),
        " ".join(str(x) for x in sym["frob_u"]),
        str(len(gf4_places)),
    ]
    for f0, f1 in gf4_places:
        lines.append(f"{f0} {f1}")
    lines.append(str(len(gf8_places)))
    for f0, f1, f2 in gf8_places:
        lines.append(f"{f0} {f1} {f2}")
    lines.append(str(len(seeds)))
    for name, sym_ord, terms in seeds:
        lines.append(f"{name} {len(terms)} {sym_ord}")
        for u, v, w in terms:
            lines.append(f"{u} {v} {w}")
    payload = "\n".join(lines) + "\n"

    try:
        comp = subprocess.run(
            ["g++", "-O2", "-std=c++20", "-Wall", "-Wextra", str(cpp_src), "-o", str(exe_path)],
            cwd=str(HERE),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if comp.returncode != 0:
            print(f"g++ exited {comp.returncode}", file=sys.stderr)
            if comp.stderr:
                print("g++ stderr:", comp.stderr[:3000], file=sys.stderr)
            raise subprocess.CalledProcessError(comp.returncode, comp.args)
        if comp.stderr.strip():
            print("g++ stderr:", comp.stderr.strip(), file=sys.stderr)
        proc = subprocess.run(
            [str(exe_path)],
            input=payload,
            cwd=str(HERE),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            print(f"mul12_search exited {proc.returncode}", file=sys.stderr)
            if proc.stderr:
                print("stderr:", proc.stderr[:2000], file=sys.stderr)
            if proc.stdout:
                print("stdout:", proc.stdout[:500], file=sys.stderr)
            raise subprocess.CalledProcessError(proc.returncode, proc.args)
        return json.loads(proc.stdout)
    finally:
        if exe_path.exists():
            exe_path.unlink()


# =============================================================================
# 8. Main Driver & Deterministic Receipt / Handoff Emission
# =============================================================================
def main():
    quick = "--quick" in sys.argv[1:]
    mode = "quick" if quick else "full"

    sym = build_symmetry_structures()
    native_terms, gf4_places = build_native_76_seed()
    pinned = pin_prior_sources(native_terms)

    alt_asym_terms = build_p1_gf4_alt_asym()
    gf4_c2_terms = build_p1_gf4_C2_equiv(sym["frob_u"], sym["frob_w"])
    gf4_c3_terms = build_p1_gf4_C3_equiv(sym["frob_u"], sym["frob_w"])
    gf8_rat_terms, gf8_places, gf8_c2_terms = build_p1_gf8_seeds(sym["frob_u"], sym["frob_w"])
    e9_terms = build_elliptic_E9_GF4_42()
    e8_terms = build_elliptic_E8_GF4_42()
    tower64_c2_terms = build_tower_gf64x2_45_C2(sym["frob_u"], sym["frob_w"])
    gf16_45_terms = build_p1_gf16_45()
    gf2_45_terms = build_p1_gf2_45()
    kara_54_terms = build_karatsuba_54_pure_poly()

    seeds = [
        ("P1_GF4_42_native", 1, native_terms),
        ("P1_GF4_42_alt_asym", 1, alt_asym_terms),
        ("P1_GF4_42_C2_equiv", 2, gf4_c2_terms),
        ("P1_GF4_42_C3_equiv", 3, gf4_c3_terms),
        ("P1_GF8_42_rat", 1, gf8_rat_terms),
        ("P1_GF8_42_C2_equiv", 2, gf8_c2_terms),
        ("E9_GF4_42_genus1_9rat_1deg3", 1, e9_terms),
        ("E8_GF4_42_genus1_8rat_2deg2", 1, e8_terms),
        ("Tower_GF64x2_45_C2_equiv", 2, tower64_c2_terms),
        ("P1_GF16_45_rat", 1, gf16_45_terms),
        ("P1_GF2_45_direct_crt", 1, gf2_45_terms),
        ("Karatsuba_54_pure_poly", 1, kara_54_terms),
    ]

    # Independent 144-column verification of every single seed
    seed_summaries = []
    for name, sym_ord, terms in seeds:
        ok, mm = verify_scheme_144(terms)
        assert ok and mm == 0, (name, mm)
        asym_cnt = sum(1 for u, v, _ in terms if u != v)
        seed_summaries.append({
            "name": name,
            "rank": len(terms),
            "sym_order": sym_ord,
            "column_checks_passed": 144,
            "asymmetric_terms": asym_cnt,
            "sha256": sha256_json_obj(sorted(terms)),
        })

    # Run deterministic C++20 meta flip-graph search
    cpp_res = run_cpp_engine(mode, sym, gf4_places, gf8_places, seeds)

    # Independent Python 144-column re-verification + exact coding-distance invariants!
    best_terms = [tuple(t) for t in cpp_res["global_best_terms"]]
    best_ok, best_mm = verify_scheme_144(best_terms)
    assert best_ok and best_mm == 0, f"Returned best certificate failed 144 check: {best_mm}"
    best_code_dist = code_min_distances(best_terms)

    esc_terms = [tuple(t) for t in cpp_res["max_escaped_42_terms"]]
    esc_ok, esc_mm = verify_scheme_144(esc_terms)
    assert esc_ok and esc_mm == 0, f"Returned max-escaped certificate failed 144 check: {esc_mm}"
    esc_code_dist = code_min_distances(esc_terms)

    # Negative control: perturb 1 bit in output mask w of term 0 -> must fail!
    neg_terms = list(best_terms)
    neg_terms[0] = (neg_terms[0][0], neg_terms[0][1], neg_terms[0][2] ^ 1)
    neg_ok, neg_mm = verify_scheme_144(neg_terms)
    assert (not neg_ok) and neg_mm > 0, "Negative control unexpectedly passed!"

    best_rank = len(best_terms)
    hit_le_41 = best_rank <= 41
    verdict = (
        f"HIT_RANK_{best_rank}_VERIFIED_144_OF_144"
        if hit_le_41
        else "NO_HIT_LE_41_IN_BOUNDED_META_SEARCH_OPTIMALITY_UNPROVED"
    )

    # Exact #76 projection context (strictly labeled PROJECTED, build=false, net_saving=null)
    # Note: In #76, synthesis forward uses sum_{r=2}^{34} (r+2) = 33*(4+36)/2 = 660 raw mul12 calls
    # (27,720 = 660 * 42 T!), plus synthesis return point_products sum_{r=2}^{34} r = 594 + 33 norm12 + 66 conj = 693 calls,
    # plus S1/terminal/S3 unpolarized mul12 sites (~1,600-2,000 total static mul12 sites in #76, distinct from polarized xform sites).
    # We keep net_saving=null and build=false per BRIEF.md regardless of hit.
    receipt = {
        "CERTIFIED": {
            "baseline_76": pinned["certified_76_anchor"],
            "note": "Certified #76 values copied verbatim from dqi_astra76_grandfusion_q889/RESULTS.json.",
        },
        "VERIFIED": {
            "track": "neon_mul12",
            "mode": mode,
            "field": "GF(2^12) = GF(2)[x]/(0x1053)",
            "modulus_hex": "0x1053",
            "master_seed": MASTER_SEED,
            "verdict": verdict,
            "target_rank_le_41": 41,
            "best_rank_achieved": best_rank,
            "target_le_41_hit": hit_le_41,
            "optimality_claimed": False,
            "optimality_note": (
                "No rank <= 41 decomposition was found in this bounded deterministic meta flip-graph "
                "search; absence of a hit does NOT prove mu_2(12) = 42."
                if not hit_le_41
                else f"Exact rank-{best_rank} binary bilinear decomposition verified on all 144 basis pairs."
            ),
            "pinned_sources": pinned,
            "code_digests": {
                "check_py_sha256": sha256_file(HERE / "check.py"),
                "mul12_search_cpp_sha256": sha256_file(HERE / "mul12_search.cpp"),
            },
            "algebraic_symmetries_verified": {
                "s3_trace_dual_symmetric_entries": 1728,
                "normal_basis_generator": sym["normal_basis_generator"],
                "normal_basis_c12_circulant_entries": sym["normal_basis_circulant_checks"],
                "c2_equivariant_seeds_verified": ["P1_GF4_42_C2_equiv", "P1_GF8_42_C2_equiv", "Tower_GF64x2_45_C2_equiv"],
                "c3_equivariant_seeds_verified": ["P1_GF4_42_C3_equiv"],
            },
            "seeds": seed_summaries,
            "search_totals": cpp_res["totals"],
            "distinct_42_vertices": cpp_res["distinct_42_vertices"],
            "distinct_42_factor_sets": cpp_res["distinct_42_factor_sets"],
            "positive_control_gf64_0x43": cpp_res["positive_control_gf64"],
            "tracks": cpp_res["tracks"],
            "phase4_chains": cpp_res["phase4_chains"],
            "verification": {
                "best_certificate_144_column_checks_passed": 144,
                "best_certificate_mismatches": best_mm,
                "max_escaped_certificate_144_column_checks_passed": 144,
                "max_escaped_certificate_mismatches": esc_mm,
                "negative_control_bitflip_mismatches": neg_mm,
                "negative_control_rejected": not neg_ok,
            },
            "best_certificate": {
                "source": cpp_res["global_best_source"],
                "rank": best_rank,
                "sha256": sha256_json_obj(sorted(best_terms)),
                "escape_metrics": cpp_res["global_best_escape"],
                "code_distances": best_code_dist,
                "terms_u_v_w": [list(t) for t in best_terms],
            },
            "max_escaped_42_certificate": {
                "source": cpp_res["max_escaped_42_source"],
                "rank": len(esc_terms),
                "sha256": sha256_json_obj(sorted(esc_terms)),
                "escape_metrics": cpp_res["max_escaped_42_escape"],
                "code_distances": esc_code_dist,
                "terms_u_v_w": [list(t) for t in esc_terms],
            },
        },
        "PROJECTED": {
            "build": False,
            "net_saving": None,
            "formal_tensor_only": True,
            "missing_circuit_work": [
                "A binary bilinear tensor rank reduction (42 -> <=41) is NOT a physical circuit score.",
                "Any candidate tensor requires full reversible CNOT/ancilla/HMR schedule verification, "
                "peak width check (Q <= 889), and >= 102,400-shot verification across all affected #76 sites.",
            ],
            "reference_synthesis_mul12_sites_in_76": {
                "synthesis_forward_mul12_calls": 660,
                "synthesis_forward_static_T": 27720,
                "synthesis_return_point_plus_norm_plus_conj_mul12_calls": 693,
                "note": "Exact site count from source76/sites.py (660 fwd + 693 ret = 1,353 synthesis mul12 calls alone; additional standalone mul12 sites exist in extract/terminal/converter, whereas polarized GF(16) xform blocks do not use standalone 42-T mul12).",
            },
            "hypothetical_per_gate_sensitivity_at_Q889": {
                "required_T_for_300B": 6619.065,
                "required_T_for_290B": 17240.66,
                "projected_synthesis_only_delta_T_per_1_gate": 1353 if hit_le_41 else None,
            },
        },
    }

    handoff = {
        "track": "neon_mul12",
        "mode": mode,
        "build": False,
        "net_saving": None,
        "verdict": verdict,
        "best_rank_achieved": best_rank,
        "target_le_41_hit": hit_le_41,
        "optimality_claimed": False,
        "distinct_42_vertices": cpp_res["distinct_42_vertices"],
        "distinct_42_factor_sets": cpp_res["distinct_42_factor_sets"],
        "max_escaped_42_metrics": cpp_res["max_escaped_42_escape"],
        "search_totals": cpp_res["totals"],
        "best_certificate_sha256": receipt["VERIFIED"]["best_certificate"]["sha256"],
        "best_certificate_144_checks": 144,
        "negative_control_mismatches": neg_mm,
        "check_py_sha256": receipt["VERIFIED"]["code_digests"]["check_py_sha256"],
        "mul12_search_cpp_sha256": receipt["VERIFIED"]["code_digests"]["mul12_search_cpp_sha256"],
        "files": [
            str(HERE / "check.py"),
            str(HERE / "mul12_search.cpp"),
            str(HERE / "receipt.json"),
            str(HERE / "handoff.json"),
            str(HERE / "REPORT.md"),
        ],
    }

    (HERE / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    (HERE / "handoff.json").write_text(json.dumps(handoff, indent=2) + "\n", encoding="utf-8")

    print(
        f"neon_mul12 [{mode}] DONE: best_rank={best_rank}, hit_le_41={hit_le_41}, "
        f"distinct_42={cpp_res['distinct_42_vertices']} (fsets={cpp_res['distinct_42_factor_sets']}), "
        f"flips={cpp_res['totals']['flips']}, meta_jumps={cpp_res['totals']['meta_jumps_accepted']}, "
        f"ldr={cpp_res['totals']['ldr_reductions']}, max_esc={cpp_res['max_escaped_42_escape']}"
    )


if __name__ == "__main__":
    main()
