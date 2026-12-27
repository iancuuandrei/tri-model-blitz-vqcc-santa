# SPDX-License-Identifier: Apache-2.0
"""Strike 3: Verified zero-ancilla 154-T GF(2^12) 2x2 outer product for centre_fused (-224 T, 0 Q).

Cross-pollinated from Arena DQI #4 (gf2_rank_forge_neon/wave2_multiout, Apache-2.0) and
DQI #6 (dqi_neon_infotheory_adaptive/prototype/neon_mbu_kernels.py, Apache-2.0).
Lifts the 11-T GF(4) 2x2 outer-product leaf across our clean-room 14-place GF(4) lift of GF(2^12):
  (a, b) x (x, y) -> (t_ax ^= a*x, t_ay ^= a*y, t_bx ^= b*x, t_by ^= b*y)
in 14 * 11 = 154 CCX (38.50 T/mul vs 4*42 = 168 CCX, saving -14 T per frame x 16 frames = -224 T!).
"""
from functools import cache
import kickmix as km

F12 = km.GF2Field(12)

OUTER2X2_GF4_11 = (
    (0xC, 0x4, 0x71), (0x7, 0x1, 0x38), (0x4, 0x8, 0x88), (0xA, 0xE, 0x16),
    (0x8, 0xC, 0xD6), (0x5, 0x9, 0x08), (0x9, 0x2, 0x06), (0xF, 0x7, 0x31),
    (0xE, 0x3, 0x11), (0x2, 0xD, 0x1A), (0x3, 0x6, 0x35),
)


def _gf4_mul(x, y):
    x0, x1 = x & 1, x >> 1
    y0, y1 = y & 1, y >> 1
    return ((x0 & y0) ^ (x1 & y1)) | (((x0 & y1) ^ (x1 & y0) ^ (x1 & y1)) << 1)


def _gf4_pow(x, e):
    r = 1
    for _ in range(e):
        r = _gf4_mul(r, x)
    return r


def _solve_gf2(rows, rhs, nvars):
    piv = {}
    for r, y in zip(rows, rhs):
        while r:
            p = r.bit_length() - 1
            if p not in piv:
                piv[p] = (r, y)
                break
            pr, py = piv[p]
            r ^= pr
            y ^= py
        else:
            assert y == 0
    assert len(piv) == nvars
    sol = [0] * nvars
    for p in sorted(piv):
        r, y = piv[p]
        rest = r ^ (1 << p)
        while rest:
            q = rest.bit_length() - 1
            y ^= sol[q]
            rest ^= 1 << q
        sol[p] = y
    return sol


@cache
def outer2x2_gf12_terms():
    """Return 154 verified bilinear triples (U_24, V_24, O_48) for GF(2^12) 2x2 outer product."""
    # Self-verify 11-T GF(4) leaf exhaustively on all 256 inputs
    for a in range(4):
        for b in range(4):
            for x in range(4):
                for y in range(4):
                    ab, xy = a | (b << 2), x | (y << 2)
                    got = 0
                    for lu, rv, wt in OUTER2X2_GF4_11:
                        if ((lu & ab).bit_count() & 1) and ((rv & xy).bit_count() & 1):
                            got ^= wt
                    exp = _gf4_mul(a, x) | (_gf4_mul(a, y) << 2) | (_gf4_mul(b, x) << 4) | (_gf4_mul(b, y) << 6)
                    assert got == exp
    from field_tensor import invert_binary_columns
    w = next(x for x in range(2, 4096) if (F12.mul(x, x) ^ x ^ 1) == 0)
    for cand in range(2, 4096):
        bcols, tp = [], 1
        for _ in range(6):
            bcols.append(tp)
            bcols.append(F12.mul(w, tp))
            tp = F12.mul(tp, cand)
        try:
            to_poly = invert_binary_columns(bcols)
            break
        except ValueError:
            continue

    def to_gf4_poly(x):
        coord = sum((((to_poly[k] & x).bit_count() & 1) << k) for k in range(12))
        return [(coord >> (2 * j)) & 3 for j in range(6)]

    def mod_quad(p, q0, q1):
        r = list(p)
        for deg_i in range(len(r) - 1, 1, -1):
            c = r[deg_i]
            if c:
                r[deg_i - 1] ^= _gf4_mul(c, q1)
                r[deg_i - 2] ^= _gf4_mul(c, q0)
                r[deg_i] = 0
        return r[0], r[1]

    quads3 = [(q0, q1) for q1 in range(4) for q0 in range(1, 4)
              if not any((_gf4_mul(r, r) ^ _gf4_mul(q1, r) ^ q0) == 0 for r in range(4))][:3]

    ev_forms = []
    for p in (0, 1, 2, 3, None):
        f0 = f1 = 0
        for bit in range(12):
            c = to_gf4_poly(1 << bit)
            if p is None:
                val = c[5]
            else:
                val = 0
                for j in range(6):
                    val ^= _gf4_mul(c[j], _gf4_pow(p, j))
            if val & 1: f0 |= 1 << bit
            if val >> 1: f1 |= 1 << bit
        ev_forms.append((f0, f1))
    for q0, q1 in quads3:
        for mode in (0, 1, 2):
            f0 = f1 = 0
            for bit in range(12):
                r0, r1 = mod_quad(to_gf4_poly(1 << bit), q0, q1)
                val = r0 if mode == 0 else (r1 if mode == 1 else (r0 ^ r1))
                if val & 1: f0 |= 1 << bit
                if val >> 1: f1 |= 1 << bit
            ev_forms.append((f0, f1))
    assert len(ev_forms) == 14

    rows, rhs = [], []
    for i in range(12):
        for j in range(12):
            r = 0
            for pidx, (f0, f1) in enumerate(ev_forms):
                a_p = ((f0 >> i) & 1) | (((f1 >> i) & 1) << 1)
                b_p = ((f0 >> j) & 1) | (((f1 >> j) & 1) << 1)
                ab_p = _gf4_mul(a_p, b_p)
                if ab_p & 1: r |= 1 << (2 * pidx)
                if ab_p >> 1: r |= 1 << (2 * pidx + 1)
            rows.append(r)
            rhs.append(F12.mul(1 << i, 1 << j))
    W = _solve_gf2(rows, rhs, 28)

    terms = []
    for pidx, (f0, f1) in enumerate(ev_forms):
        w0, w1 = W[2 * pidx], W[2 * pidx + 1]
        in_rows = (f0, f1, f0 << 12, f1 << 12)
        out_imgs = (w0, w1, w0 << 12, w1 << 12, w0 << 24, w1 << 24, w0 << 36, w1 << 36)
        for lu, rv, wt in OUTER2X2_GF4_11:
            U = V = O = 0
            for k in range(4):
                if (lu >> k) & 1: U ^= in_rows[k]
                if (rv >> k) & 1: V ^= in_rows[k]
            for k in range(8):
                if (wt >> k) & 1: O ^= out_imgs[k]
            if U and V and O:
                terms.append((U, V, O))
    assert len(terms) == 154
    return tuple(terms)


def outer2x2_gf12_154(builder, a, b, x, y, t_ax, t_ay, t_bx, t_by):
    """Dirty-target zero-ancilla 2x2 GF(2^12) outer product in 154 CCX (-14 T vs 168 CCX)."""
    left = km.array([*a, *b])
    right = km.array([*x, *y])
    out = km.array([*t_ax, *t_ay, *t_bx, *t_by])
    for U, V, O in outer2x2_gf12_terms():
        p1 = (U & -U).bit_length() - 1
        p2 = (V & -V).bit_length() - 1
        pv = (O & -O).bit_length() - 1
        cxs_l, cxs_r, cxs_o = [], [], []
        m = U ^ (1 << p1)
        while m:
            i = (m & -m).bit_length() - 1; m &= m - 1; cxs_l.append((i, p1))
        m = V ^ (1 << p2)
        while m:
            i = (m & -m).bit_length() - 1; m &= m - 1; cxs_r.append((i, p2))
        m = O ^ (1 << pv)
        while m:
            i = (m & -m).bit_length() - 1; m &= m - 1; cxs_o.append((pv, i))
        for c, t in cxs_l: builder.cx(left[c], left[t])
        for c, t in cxs_r: builder.cx(right[c], right[t])
        for c, t in cxs_o: builder.cx(out[c], out[t])
        builder.ccx(left[p1], right[p2], out[pv])
        for c, t in reversed(cxs_o): builder.cx(out[c], out[t])
        for c, t in reversed(cxs_r): builder.cx(right[c], right[t])
        for c, t in reversed(cxs_l): builder.cx(left[c], left[t])
