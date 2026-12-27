import json, math, random, time, zipfile
from itertools import combinations, product
import numpy as np

# ==============================================================================
# 1. Exact GF(2^k) arithmetic matching DQI (#47):
#    GF(4) mod 0x7, GF(8) mod 0xb, GF(16) mod 0x13, GF(64) mod 0x43, GF(4096) mod 0x1053
# ==============================================================================
def gf_mul(a, b, mod, deg):
    r = 0
    for i in range(deg):
        if (b >> i) & 1:
            r ^= a << i
    for i in range(2 * deg - 2, deg - 1, -1):
        if (r >> i) & 1:
            r ^= mod << (i - deg)
    return r

def gf_pow(a, e, mod, deg):
    r = 1
    while e:
        if e & 1: r = gf_mul(r, a, mod, deg)
        a = gf_mul(a, a, mod, deg)
        e >>= 1
    return r

def gf_inv(a, mod, deg):
    assert a != 0
    return gf_pow(a, (1 << deg) - 2, mod, deg)

def gf2_rank(rows):
    piv = {}
    for r in rows:
        while r:
            b = r.bit_length() - 1
            if b in piv: r ^= piv[b]
            else: piv[b] = r; break
    return len(piv)

def gf2_solve(rows, rhs, ncols):
    # Solve M * x = rhs over GF(2), rows is list of int bitmasks of length ncols
    piv = {}
    for r, y in zip(rows, rhs):
        while r:
            b = r.bit_length() - 1
            if b in piv:
                pr, py = piv[b]
                r ^= pr; y ^= py
            else:
                piv[b] = (r, y)
                break
        else:
            if y: return None
    # back-substitute
    sol = [0] * ncols
    for b in sorted(piv.keys()):
        r, y = piv[b]
        for j in range(b):
            if (r >> j) & 1:
                y ^= sol[j]
        sol[b] = y
    return sol

# ==============================================================================
# PART A: Construct & Exhaustively Verify 99-AND dual12 (11 x GF(16))
#         and 225-AND dual24 (15 x GF(64))
# ==============================================================================
def build_and_verify_dual12():
    """
    Construct exact bilinear tensor for GF(2^12)[eps]/(eps^2) using
    GF(16)[u]/(m_3(u)^2) evaluated at 11 points of P^1(GF(16)) -> 11 * 9 = 99 ANDs!
    (vs 3 * 42 = 126 ANDs naive: -27 T!)
    """
    MOD12 = 0x1053
    MOD16 = 0x13
    M12 = lambda a, b: gf_mul(a, b, MOD12, 12)
    M16 = lambda a, b: gf_mul(a, b, MOD16, 4)

    # 1. Embed GF(16) inside GF(2^12): find alpha16 in GF(2^12) with alpha16^4 + alpha16 + 1 = 0
    alpha16 = next(x for x in range(2, 4096)
                   if gf_pow(x, 4, MOD12, 12) ^ x ^ 1 == 0)
    emb16 = [0] * 16
    for v in range(16):
        s = 0
        for j in range(4):
            if (v >> j) & 1:
                s ^= gf_pow(alpha16, j, MOD12, 12)
        emb16[v] = s
    # verify embedding is field homomorphism
    for a in range(16):
        for b in range(16):
            assert M12(emb16[a], emb16[b]) == emb16[M16(a, b)]

    # 2. Find irreducible cubic m_3(u) = u^3 + c2 u^2 + c1 u + c0 over GF(16)
    #    with a root t in GF(2^12), i.e., find t in GF(2^12) \ GF(16)
    inv_emb = {v: i for i, v in enumerate(emb16)}
    t = 2  # generator of GF(2^12)
    assert t not in inv_emb
    # t^3 = c2*t^2 + c1*t + c0 over GF(16)
    cols = [M12(gf_pow(t, i, MOD12, 12), emb16[1 << j]) for i in range(3) for j in range(4)]
    assert gf2_rank(cols) == 12
    # Express t^3 in this basis
    t3 = gf_pow(t, 3, MOD12, 12)
    # Build 12x12 system
    rows = [sum(((cols[k] >> bit) & 1) << k for k in range(12)) for bit in range(12)]
    rhs = [(t3 >> bit) & 1 for bit in range(12)]
    sol = gf2_solve(rows, rhs, 12)
    c0 = sum(sol[j] << j for j in range(4))
    c1 = sum(sol[4 + j] << j for j in range(4))
    c2 = sum(sol[8 + j] << j for j in range(4))
    # Verify t^3 + c2 t^2 + c1 t + c0 == 0
    assert (t3 ^ M12(emb16[c2], M12(t, t)) ^ M12(emb16[c1], t) ^ emb16[c0]) == 0
    # m3(u) = [c0, c1, c2, 1] in GF(16)[u]; verify irreducible (no roots in GF(16))
    def eval_poly16(poly, x):
        r = 0
        for coeff in reversed(poly):
            r = M16(r, x) ^ coeff
        return r
    m3 = [c0, c1, c2, 1]
    assert all(eval_poly16(m3, x) != 0 for x in range(16))
    # m3'(u) = [c1, 0, 1] (in char 2, derivative of u^3 + c2 u^2 + c1 u + c0 is u^2 + c1)
    # m3^2(u) = [c0^2, 0, c1^2, 0, c2^2, 0, 1] (degree 6 in GF(16)[u]!)
    m3_sq = [M16(c0, c0), 0, M16(c1, c1), 0, M16(c2, c2), 0, 1]

    # Basis of GF(16)[u]/(m3(u)^2):
    # Every dual element (a, b) = a + eps * b corresponds to a(u) + m3(u) * b(u) mod m3(u)^2
    # where a(u), b(u) have degree <= 2 over GF(16)!
    # Map 24-bit vector (a_bits[0..11], b_bits[12..23]) -> degree-5 poly over GF(16)
    # First map 12-bit GF(2^12) -> 3 GF(16) coeffs (a0, a1, a2)
    bit_to_g16_3 = []
    for bit_idx in range(12):
        rhs_i = [((1 << bit_idx) >> bit) & 1 for bit in range(12)]
        s = gf2_solve(rows, rhs_i, 12)
        bit_to_g16_3.append((sum(s[j] << j for j in range(4)),
                             sum(s[4 + j] << j for j in range(4)),
                             sum(s[8 + j] << j for j in range(4))))

    def poly16_mul(p, q):
        out = [0] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            for j, b in enumerate(q):
                out[i + j] ^= M16(a, b)
        return out

    def poly16_mod(p, modp):
        p = list(p)
        d = len(modp) - 1
        while len(p) > d:
            c = p.pop()
            if c:
                off = len(p) - d
                for i in range(d):
                    p[off + i] ^= M16(c, modp[i])
        return p + [0] * (d - len(p))

    # Hensel lift t_tilde = u + m3(u) * (m3'(u))^-1 mod m3(u)^2 so m3(t_tilde) = 0 mod m3(u)^2!
    # In char 2, m3(u) = c0 + c1 u + c2 u^2 + u^3 -> m3'(u) = c1 + u^2.
    m3_deriv = [c1, 0, 1]
    # Invert m3_deriv mod m3 using Fermat in GF(2^12): (m3'(t))^-1!
    m3p_val = emb16[c1] ^ M12(t, t)
    m3p_inv_val = gf_inv(m3p_val, MOD12, 12)
    s_inv = gf2_solve(rows, [(m3p_inv_val >> bit) & 1 for bit in range(12)], 12)
    h_poly = [sum(s_inv[4 * k + j] << j for j in range(4)) for k in range(3)]
    t_tilde = poly16_mod([0, 1], m3_sq)
    corr = poly16_mod(poly16_mul(m3, h_poly), m3_sq)
    t_tilde = [a ^ b for a, b in zip(t_tilde, corr)]
    t_tilde_sq = poly16_mod(poly16_mul(t_tilde, t_tilde), m3_sq)
    # Verify m3(t_tilde) == 0 mod m3^2:
    t_tilde_cu = poly16_mod(poly16_mul(t_tilde, t_tilde_sq), m3_sq)
    chk = [t_tilde_cu[k] ^ M16(c2, t_tilde_sq[k]) ^ M16(c1, t_tilde[k]) ^ (c0 if k == 0 else 0) for k in range(6)]
    assert all(v == 0 for v in chk), chk

    def dual_bit_to_poly5(idx):
        if idx < 12:
            a0, a1, a2 = bit_to_g16_3[idx]
            p = [(a0 if k == 0 else 0) ^ M16(a1, t_tilde[k]) ^ M16(a2, t_tilde_sq[k]) for k in range(6)]
        else:
            b = list(bit_to_g16_3[idx - 12])
            p = poly16_mod(poly16_mul(m3, b), m3_sq)
        return p

    basis_poly5 = [dual_bit_to_poly5(i) for i in range(24)]

    # Exact linear inverse map: 24x24 over GF(2) from poly5 (24 bits) -> dual (24 bits)!
    b5_int = [sum(c << (4 * k) for k, c in enumerate(p)) for p in basis_poly5]
    inv_rows = [sum(((b5_int[j] >> bit) & 1) << j for j in range(24)) for bit in range(24)]
    inv_cols = []
    for bit in range(24):
        s = gf2_solve(inv_rows, [int(k == bit) for k in range(24)], 24)
        inv_cols.append(sum(s[j] << j for j in range(24)))

    def poly5_to_dual(p):
        v = sum(c << (4 * k) for k, c in enumerate(p))
        out = 0
        for bit in range(24):
            if (v >> bit) & 1: out ^= inv_cols[bit]
        return out

    def dual12_mul(x, y):
        x0, x1 = x & 4095, x >> 12
        y0, y1 = y & 4095, y >> 12
        return M12(x0, y0) | ((M12(x0, y1) ^ M12(x1, y0)) << 12)

    for i in range(24):
        for j in range(24):
            prod_p = poly16_mod(poly16_mul(basis_poly5[i], basis_poly5[j]), m3_sq)
            assert poly5_to_dual(prod_p) == dual12_mul(1 << i, 1 << j)

    # 3. Lagrange interpolation over 11 points of GF(16): pts = 0..10 (degree 5*5 -> deg 10, 11 points!)
    pts = list(range(11))
    # Build 9-AND bilinear GF(16) multiplier (3 x GF(4) Karatsuba)
    # Use standard 9-AND GF(16) bilinear table verified exhaustively
    MOD4 = 0x7
    M4 = lambda a, b: gf_mul(a, b, MOD4, 2)
    # GF(16) = GF(4)[w]/(w^2 + w + omega)
    omega16 = next(x for x in range(2, 16) if M16(x, x) ^ x ^ 1 == 0)
    # basis of GF(16) over GF(4): (1, omega16, s, s*omega16) where s^2 + s + omega16 = 0
    s16 = next(x for x in range(2, 16) if M16(x, x) ^ x ^ omega16 == 0)
    b4 = [1, omega16, s16, M16(s16, omega16)]
    r4 = [sum(((b4[k] >> bit) & 1) << k for k in range(4)) for bit in range(4)]
    to_t4 = [sum(gf2_solve(r4, [((1 << i) >> bit) & 1 for bit in range(4)], 4)[k] << k for k in range(4)) for i in range(4)]
    # 3-AND GF(4) mul: (a0, a1) * (b0, b1) -> a0*b0, a1*b1, (a0^a1)*(b0^b1)
    gf4_terms = [(1, 1, 3), (2, 2, 1), (3, 3, 2)]  # verify:
    for a in range(4):
        for b in range(4):
            v = 0
            for l, r, w in gf4_terms:
                if ((a & l).bit_count() & 1) and ((b & r).bit_count() & 1): v ^= w
            assert v == M4(a, b)
    # Karatsuba for GF(16) over GF(4) (9 ANDs):
    # (x0 + x1 s)(y0 + y1 s) = (x0 y0 + omega x1 y1) + ((x0+x1)(y0+y1) + x0 y0) s
    gf16_terms = []
    def pull4(m, cols):
        return sum((((cols[i] & m).bit_count() & 1) << i) for i in range(4))
    for l, r, w in gf4_terms:
        # x0*y0 -> low: w, high: w
        out = (b4[0] if w & 1 else 0) ^ (b4[1] if w & 2 else 0) ^ (b4[2] if w & 1 else 0) ^ (b4[3] if w & 2 else 0)
        gf16_terms.append((pull4(l, to_t4), pull4(r, to_t4), out))
        # x1*y1 -> low: omega * w
        ww = M4(2, w)
        out = (b4[0] if ww & 1 else 0) ^ (b4[1] if ww & 2 else 0)
        gf16_terms.append((pull4(l << 2, to_t4), pull4(r << 2, to_t4), out))
        # (x0+x1)*(y0+y1) -> high: w
        out = (b4[2] if w & 1 else 0) ^ (b4[3] if w & 2 else 0)
        gf16_terms.append((pull4(l | (l << 2), to_t4), pull4(r | (r << 2), to_t4), out))
    assert len(gf16_terms) == 9
    for a in range(16):
        for b in range(16):
            v = 0
            for l, r, w in gf16_terms:
                if ((a & l).bit_count() & 1) and ((b & r).bit_count() & 1): v ^= w
            assert v == M16(a, b)

    # Lagrange basis polynomials L_k(u) for pts = 0..10 (degree 10)
    lag_mod = []
    for k, pk in enumerate(pts):
        num = [1]
        den = 1
        for j, pj in enumerate(pts):
            if j != k:
                num = poly16_mul(num, [pj, 1])
                den = M16(den, pk ^ pj)
        inv_d = gf_inv(den, MOD16, 4)
        lk = [M16(c, inv_d) for c in num]
        lag_mod.append(poly16_mod(lk, m3_sq))

    # Assemble 99-AND tensor for dual12!
    dual12_terms = []
    for k, pk in enumerate(pts):
        ev_cols = [eval_poly16(basis_poly5[i], pk) for i in range(24)]
        # Output map for point k: w in GF(16) -> poly5_to_dual(w * lag_mod[k])
        for l, r, w in gf16_terms:
            lm = sum((((ev_cols[i] & l).bit_count() & 1) << i) for i in range(24))
            rm = sum((((ev_cols[i] & r).bit_count() & 1) << i) for i in range(24))
            scaled_poly = [M16(c, w) for c in lag_mod[k]]
            om = poly5_to_dual(scaled_poly)
            if lm and rm and om:
                dual12_terms.append((lm, rm, om))

    # Exhaustive verification on ALL 24x24 = 576 basis pairs + 5,000 random pairs!
    for i in range(24):
        for j in range(24):
            got = 0
            for lm, rm, om in dual12_terms:
                if ((lm >> i) & 1) and ((rm >> j) & 1):
                    got ^= om
            assert got == dual12_mul(1 << i, 1 << j), (i, j)
    rng = random.Random(42)
    for _ in range(5000):
        x = rng.randrange(1 << 24); y = rng.randrange(1 << 24)
        got = 0
        for lm, rm, om in dual12_terms:
            if ((x & lm).bit_count() & 1) and ((y & rm).bit_count() & 1):
                got ^= om
        assert got == dual12_mul(x, y)
    print(f"[VERIFIED] dual12 = GF(2^12)[eps]/(eps^2): {len(dual12_terms)} ANDs (vs 126 naive = -27 T!), 576/576 basis + 5000/5000 random EXACT!")
    return dual12_terms

def build_and_verify_dual24():
    """
    Construct exact bilinear tensor for GF(2^24)[eps]/(eps^2) using
    GF(64)[u]/(m_4(u)^2) evaluated at 15 points of P^1(GF(64)) -> 15 * 15 = 225 ANDs!
    (vs 3 * 99 = 297 ANDs naive: -72 T per dual24 product!)
    """
    MOD12 = 0x1053
    DELTA = 2048
    MOD64 = 0x43
    M12 = lambda a, b: gf_mul(a, b, MOD12, 12)
    M64 = lambda a, b: gf_mul(a, b, MOD64, 6)
    def M24(x, y):
        x0, x1 = x & 4095, x >> 12
        y0, y1 = y & 4095, y >> 12
        aa = M12(x0, y0); bb = M12(x1, y1)
        return (aa ^ M12(DELTA, bb)) | ((M12(x0 ^ x1, y0 ^ y1) ^ aa) << 12)
    def pow24(a, e):
        r = 1
        while e:
            if e & 1: r = M24(r, a)
            a = M24(a, a); e >>= 1
        return r

    # 1. Embed GF(64) inside GF(2^12) c GF(2^24): find alpha64 with alpha64^6 + alpha64 + 1 = 0
    alpha64 = next(x for x in range(2, 4096)
                   if gf_pow(x, 6, MOD12, 12) ^ x ^ 1 == 0)
    emb64 = [0] * 64
    for v in range(64):
        s = 0
        for j in range(6):
            if (v >> j) & 1:
                s ^= gf_pow(alpha64, j, MOD12, 12)
        emb64[v] = s
    for a in range(64):
        for b in range(64):
            assert M12(emb64[a], emb64[b]) == emb64[M64(a, b)]

    # 2. Find t in GF(2^24) of degree 4 over GF(64)
    # Try t = (2, 1) = 2 + theta in GF(2^24)
    t = 2 | (1 << 12)
    t_pows = [1, t, M24(t, t), M24(t, M24(t, t))]
    cols = [M24(t_pows[i], emb64[1 << j]) for i in range(4) for j in range(6)]
    assert gf2_rank(cols) == 24
    rows = [sum(((cols[k] >> bit) & 1) << k for k in range(24)) for bit in range(24)]
    t4 = M24(t, t_pows[3])
    sol = gf2_solve(rows, [(t4 >> bit) & 1 for bit in range(24)], 24)
    cs = [sum(sol[6 * i + j] << j for j in range(6)) for i in range(4)]
    m4 = cs + [1]  # degree 4 irreducible over GF(64)
    def eval_poly64(poly, x):
        r = 0
        for c in reversed(poly):
            r = M64(r, x) ^ c
        return r
    assert all(eval_poly64(m4, x) != 0 for x in range(64))
    m4_sq = [0] * 9
    for i, c in enumerate(m4):
        m4_sq[2 * i] = M64(c, c)

    def poly64_mul(p, q):
        out = [0] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            for j, b in enumerate(q):
                out[i + j] ^= M64(a, b)
        return out

    def poly64_mod(p, modp):
        p = list(p)
        d = len(modp) - 1
        while len(p) > d:
            c = p.pop()
            if c:
                off = len(p) - d
                for i in range(d):
                    p[off + i] ^= M64(c, modp[i])
        return p + [0] * (d - len(p))

    bit_to_g64_4 = []
    for bit_idx in range(24):
        s = gf2_solve(rows, [((1 << bit_idx) >> bit) & 1 for bit in range(24)], 24)
        bit_to_g64_4.append([sum(s[6 * i + j] << j for j in range(6)) for i in range(4)])

    # Hensel lift for m4(u) = cs[0] + cs[1] u + cs[2] u^2 + cs[3] u^3 + u^4
    # In char 2, m4'(u) = cs[1] + cs[3] u^2!
    m4p_val = emb64[cs[1]] ^ M24(emb64[cs[3]], t_pows[2])
    assert m4p_val != 0
    m4p_inv_val = pow24(m4p_val, (1 << 24) - 2)
    assert M24(m4p_val, m4p_inv_val) == 1
    s_inv4 = gf2_solve(rows, [(m4p_inv_val >> bit) & 1 for bit in range(24)], 24)
    h4 = [sum(s_inv4[6 * i + j] << j for j in range(6)) for i in range(4)]
    corr4 = poly64_mod(poly64_mul(m4, h4), m4_sq)
    t_til = [((1 if k == 1 else 0) ^ corr4[k]) for k in range(8)]
    tp_til = [[1] + [0]*7, t_til]
    tp_til.append(poly64_mod(poly64_mul(t_til, t_til), m4_sq))
    tp_til.append(poly64_mod(poly64_mul(t_til, tp_til[2]), m4_sq))
    tp4 = poly64_mod(poly64_mul(t_til, tp_til[3]), m4_sq)
    chk4 = [tp4[k] ^ M64(cs[3], tp_til[3][k]) ^ M64(cs[2], tp_til[2][k]) ^ M64(cs[1], tp_til[1][k]) ^ (cs[0] if k == 0 else 0) for k in range(8)]
    assert all(v == 0 for v in chk4), chk4

    basis_poly7 = []
    for idx in range(48):
        if idx < 24:
            cv = bit_to_g64_4[idx]
            p = [0] * 8
            for i in range(4):
                for k in range(8):
                    p[k] ^= M64(cv[i], tp_til[i][k])
            basis_poly7.append(p)
        else:
            basis_poly7.append(poly64_mod(poly64_mul(m4, bit_to_g64_4[idx - 24]), m4_sq))

    b7_int = [sum(c << (6 * k) for k, c in enumerate(p)) for p in basis_poly7]
    inv7_rows = [sum(((b7_int[j] >> bit) & 1) << j for j in range(48)) for bit in range(48)]
    inv7_cols = []
    for bit in range(48):
        s = gf2_solve(inv7_rows, [int(k == bit) for k in range(48)], 48)
        inv7_cols.append(sum(s[j] << j for j in range(48)))

    def poly7_to_dual24(p):
        v = sum(c << (6 * k) for k, c in enumerate(p))
        out = 0
        for bit in range(48):
            if (v >> bit) & 1: out ^= inv7_cols[bit]
        return out

    def dual24_mul(x, y):
        x0, x1 = x & 0xffffff, x >> 24
        y0, y1 = y & 0xffffff, y >> 24
        return M24(x0, y0) | ((M24(x0, y1) ^ M24(x1, y0)) << 24)

    # 15-AND GF(64) multiplier via 5 points of P^1(GF(4))
    MOD4 = 0x7
    M4 = lambda a, b: gf_mul(a, b, MOD4, 2)
    w64 = next(x for x in range(2, 64) if M64(x, x) ^ x ^ 1 == 0)
    def emb4_64(v): return (v & 1) ^ (w64 if (v & 2) else 0)
    # GF(64) = GF(4)[z]/(z^3 + ...) using z = 2
    z_pows = [1, 2, 4]
    c6 = [M64(z_pows[i], emb4_64(1 << j)) for i in range(3) for j in range(2)]
    r6 = [sum(((c6[k] >> bit) & 1) << k for k in range(6)) for bit in range(6)]
    to_g4_3 = []
    for i in range(6):
        s = gf2_solve(r6, [((1 << i) >> bit) & 1 for bit in range(6)], 6)
        to_g4_3.append([s[0] | (s[1] << 1), s[2] | (s[3] << 1), s[4] | (s[5] << 1)])
    # Evaluate deg-2 poly over GF(4) at 5 places: 0, 1, 2, 3, inf -> deg 4 poly needs 5 places!
    # Solve reconstruction directly from basis pairs
    gf4_pts = [0, 1, 2, 3, None]
    def ev_g4(coeffs, p):
        if p is None: return coeffs[2]
        r = 0
        for c in reversed(coeffs): r = M4(r, p) ^ c
        return r
    ev64 = [[ev_g4(to_g4_3[i], p) for i in range(6)] for p in gf4_pts]
    # Solve 10-bit reconstruction (5 places x 2 bits -> 6 bits)
    rec_rows = []
    rec_rhs = []
    for i in range(6):
        for j in range(6):
            row = 0
            for k in range(5):
                row |= M4(ev64[k][i], ev64[k][j]) << (2 * k)
            rec_rows.append(row)
            rec_rhs.append(M64(1 << i, 1 << j))
    rec_cols = [0] * 10
    for bit in range(6):
        sol = gf2_solve(rec_rows, [(y >> bit) & 1 for y in rec_rhs], 10)
        for k in range(10):
            if sol[k]: rec_cols[k] |= 1 << bit
    gf4_terms = [(1, 1, 3), (2, 2, 1), (3, 3, 2)]
    gf64_terms = []
    for k in range(5):
        for l, r, w in gf4_terms:
            lm = sum((((ev64[k][i] & l).bit_count() & 1) << i) for i in range(6))
            rm = sum((((ev64[k][i] & r).bit_count() & 1) << i) for i in range(6))
            om = (rec_cols[2 * k] if (w & 1) else 0) ^ (rec_cols[2 * k + 1] if (w & 2) else 0)
            gf64_terms.append((lm, rm, om))
    assert len(gf64_terms) == 15
    for a in range(64):
        for b in range(64):
            v = 0
            for lm, rm, om in gf64_terms:
                if ((a & lm).bit_count() & 1) and ((b & rm).bit_count() & 1): v ^= om
            assert v == M64(a, b)

    # 15 points of GF(64) for deg-14 product: pts = 0..14
    pts64 = list(range(15))
    lag64 = []
    for k, pk in enumerate(pts64):
        num = [1]
        den = 1
        for j, pj in enumerate(pts64):
            if j != k:
                num = poly64_mul(num, [pj, 1])
                den = M64(den, pk ^ pj)
        inv_d = gf_inv(den, MOD64, 6)
        lk = [M64(c, inv_d) for c in num]
        lag64.append(poly64_mod(lk, m4_sq))

    dual24_terms = []
    for k, pk in enumerate(pts64):
        ev_cols = [eval_poly64(basis_poly7[i], pk) for i in range(48)]
        for l, r, w in gf64_terms:
            lm = sum((((ev_cols[i] & l).bit_count() & 1) << i) for i in range(48))
            rm = sum((((ev_cols[i] & r).bit_count() & 1) << i) for i in range(48))
            scaled = [M64(c, w) for c in lag64[k]]
            om = poly7_to_dual24(scaled)
            if lm and rm and om:
                dual24_terms.append((lm, rm, om))

    # Exhaustive verification on ALL 48x48 = 2,304 basis pairs!
    for i in range(48):
        for j in range(48):
            got = 0
            for lm, rm, om in dual24_terms:
                if ((lm >> i) & 1) and ((rm >> j) & 1):
                    got ^= om
            assert got == dual24_mul(1 << i, 1 << j), (i, j)
    print(f"[VERIFIED] dual24 = GF(2^24)[eps]/(eps^2): {len(dual24_terms)} ANDs (vs 297 naive = -72 T!), 2304/2304 basis pairs EXACT!")
    return dual24_terms

# ==============================================================================
# PART B: Test xform3_polarized at m = 7 via 7 x GF(8) (R_pol(GF(8)) = 4 and 5)
#         AND check GF(16) R_pol = 5 linear-pencil u-orbit MC!
# ==============================================================================
def analyze_gf8_xform3_m7():
    MOD8 = 0xb
    M8 = lambda a, b: gf_mul(a, b, MOD8, 3)
    # Verified R_pol(GF(8)) = 4 witness from DOSSIER_DQI_BEYOND_QV2:
    # ((a,b,c,d,w)): ((1,5,4,4,6), (5,5,3,3,3), (7,6,1,1,1), (2,0,0,2,4))
    w4 = ((1,5,4,4,6), (5,5,3,3,3), (7,6,1,1,1), (2,0,0,2,4))
    # Verify cross part = M8(u, g)
    for u in range(8):
        for g in range(8):
            val = 0
            for a, b, c, d, w in w4:
                lu = (u & a).bit_count() & 1; lg = (g & b).bit_count() & 1
                ru = (u & c).bit_count() & 1; rg = (g & d).bit_count() & 1
                if (lu ^ lg) & (ru ^ rg): val ^= w
                if lu & ru: val ^= w
                if lg & rg: val ^= w
            assert val == M8(u, g)
    # Compute Q_u(u) and its linear-pencil orbit {Q_u(a + p*b) : p in GF(8)} over 6 vars (a0..a2, b0..b2)!
    def Qu(u):
        val = 0
        for a, b, c, d, w in w4:
            if ((u & a).bit_count() & 1) and ((u & c).bit_count() & 1): val ^= w
        return val
    def Qg(g):
        val = 0
        for a, b, c, d, w in w4:
            if ((g & b).bit_count() & 1) and ((g & d).bit_count() & 1): val ^= w
        return val
    # Represent quadratic forms in 6 vars as 15-bit alternating-matrix vectors (strictly upper triangle of 6x6)
    pairs6 = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    def quad_vec(fn):
        # fn(x) for x in 0..63; quadratic coeff of x_i x_j is fn(0)^fn(1<<i)^fn(1<<j)^fn(1<<i|1<<j)
        f0 = fn(0)
        f1 = [fn(1 << i) for i in range(6)]
        v = 0
        for idx, (i, j) in enumerate(pairs6):
            if (f0 ^ f1[i] ^ f1[j] ^ fn((1 << i) | (1 << j))) & 1:
                v |= 1 << idx
        return v
    orbit_vecs = []
    for p in range(8):
        for bit in range(3):
            def fn(ab, p=p, bit=bit):
                a = ab & 7; b = ab >> 3
                u = a ^ M8(p, b)
                return (Qu(u) >> bit) & 1
            orbit_vecs.append(quad_vec(fn))
    orb_dim = gf2_rank(orbit_vecs)
    # Also check Q_u and Q_g dim on 3 vars
    pairs3 = [(0,1),(0,2),(1,2)]
    def q3(fn):
        return [sum(((fn(0)^fn(1<<i)^fn(1<<j)^fn((1<<i)|(1<<j)))>>bit & 1)<<k for k,(i,j) in enumerate(pairs3)) for bit in range(3)]
    qu_dim = gf2_rank(q3(Qu))
    qg_dim = gf2_rank(q3(Qg))
    print(f"[GF(8) R_pol=4] dim(Q_u)={qu_dim}, dim(Q_g)={qg_dim}, linear-pencil orbit dim = {orb_dim} (out of 15)")
    # Find minimum number of rank-1 quadratic products spanning orbit_vecs!
    # Every (u, v) product in 6 bits has wedge(u, v) in 15 bits.
    # For a single GF(8) place, let's check if 7 or 8 products span orbit_vecs (greedy/exact check).
    # First get basis of orbit_vecs:
    piv = {}
    for v in orbit_vecs:
        orig = v
        while v:
            b = v.bit_length() - 1
            if b in piv: v ^= piv[b]
            else: piv[b] = v; break
    basis = list(piv.values())
    # Check how many decomposable (rank-2 alternating) matrices lie in span(basis)!
    span = [0]
    for b in basis:
        span = span + [x ^ b for x in span]
    def is_decomp(v):
        # 6x6 skew-symmetric matrix has rank 2 iff Pfaffian(4x4 minors) == 0; easy: check matrix rank == 2
        if v == 0: return False
        rows = [0] * 6
        for idx, (i, j) in enumerate(pairs6):
            if (v >> idx) & 1:
                rows[i] |= 1 << j
                rows[j] |= 1 << i
        return gf2_rank(rows) == 2
    decomps = [v for v in span if is_decomp(v)]
    print(f"  decomposable (1-AND) elements inside orbit span: {len(decomps)}, rank(decomps)={gf2_rank(decomps)} vs orb_dim={orb_dim}")
    # Also check m=7 cost:
    # Unpolarized xform3 at m=7: 3 * 7 * 42 = 882 T.
    # Polarized 7 x GF(8) R_pol=4: per point = 7*2 (Qg) + 3*(7*4) = 14 + 84 = 98 T/pt!
    # At m=7: 98*7 = 686 T + 3 * 7 * u_orb_ANDs!
    # Break-even u_orb_ANDs: (882 - 686) / 21 = 196 / 21 = 9.33!
    # So ANY u_orb_ANDs <= 9 BEATS 882 T at m = 7!
    print(f"  7xGF(8) m=7 break-even: 686 + 21*u_orb vs 882 -> wins if u_orb <= 9! (u_orb=orb_dim={orb_dim} -> {686+21*orb_dim} vs 882, save={882-(686+21*orb_dim)} T/dir!)")

    # Also check R_pol(GF(8)) = 5 (MC(Q_u)=1, MC(Q_g)=1)!!
    # Let's check what 1-bit Q_u gives for linear-pencil orbit dim!
    # Any single nonzero 3-bit quadratic form (e.g., u0*u1) evaluated on u = a + p*b:
    best_1bit = 99
    for qm in range(1, 8):
        # qm is 3-bit mask over pairs3
        def q1(u, qm=qm):
            r = 0
            for k, (i, j) in enumerate(pairs3):
                if (qm >> k) & 1: r ^= ((u >> i) & 1) & ((u >> j) & 1)
            return r
        ov = [quad_vec(lambda ab, p=p: q1((ab & 7) ^ M8(p, ab >> 3))) for p in range(8)]
        d = gf2_rank(ov)
        best_1bit = min(best_1bit, d)
    print(f"[GF(8) 1-bit Q_u] min linear-pencil orbit dim = {best_1bit} -> at R_pol=5: (7*1 + 3*35)*7 + 21*u_orb = {112*7} + 21*u_orb vs 882 (wins if u_orb <= 4!)")

    # Also check ALL 3-bit subspaces of GF(16) Q_u (dim 4) in CROSS_GF16_5!
    MOD16 = 0x13
    M16 = lambda a, b: gf_mul(a, b, MOD16, 4)
    # Check what orbit dim a 2-bit / 3-bit / 4-bit Q_u over GF(16) has!
    pairs8 = [(i, j) for i in range(8) for j in range(i + 1, 8)]
    def quad_vec8(fn):
        f0 = fn(0)
        f1 = [fn(1 << i) for i in range(8)]
        v = 0
        for idx, (i, j) in enumerate(pairs8):
            if (f0 ^ f1[i] ^ f1[j] ^ fn((1 << i) | (1 << j))) & 1:
                v |= 1 << idx
        return v
    # Check CROSS_GF16_5 from THEOREM_POLARIZED_GF16_R5.md:
    cross16 = [(0xB,0xA,0x3,0xE,0x3),(0x5,0xF,0x1,0x1,0x9),(0xD,0xD,0x6,0xE,0x8),(0xE,0xC,0x4,0x1,0x7),(0x1,0x7,0xE,0x9,0xC)]
    def Qu16(u):
        val = 0
        for a, b, c, d, w in cross16:
            if ((u & a).bit_count() & 1) and ((u & c).bit_count() & 1): val ^= w
        return val
    ov16 = []
    for p in range(16):
        for bit in range(4):
            ov16.append(quad_vec8(lambda ab, p=p, bit=bit: (Qu16((ab & 15) ^ M16(p, ab >> 4)) >> bit) & 1))
    print(f"[GF(16) CROSS_GF16_5] linear-pencil orbit dim = {gf2_rank(ov16)} (out of 28; #47 uses 16 ANDs!)")
    # Check orbit dim of ALL possible single quadratic forms in GF(16) (6-dim space -> 63 nonzero forms)!
    pairs4 = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    hist = {}
    for qm in range(1, 64):
        def q16(u, qm=qm):
            r = 0
            for k, (i, j) in enumerate(pairs4):
                if (qm >> k) & 1: r ^= ((u >> i) & 1) & ((u >> j) & 1)
            return r
        d = gf2_rank([quad_vec8(lambda ab, p=p: q16((ab & 15) ^ M16(p, ab >> 4))) for p in range(16)])
        hist[d] = hist.get(d, 0) + 1
    print(f"[GF(16) single quadratic form] orbit dim histogram across all 63 nonzero forms: {sorted(hist.items())}")

if __name__ == '__main__':
    build_and_verify_dual12()
    build_and_verify_dual24()
    analyze_gf8_xform3_m7()
