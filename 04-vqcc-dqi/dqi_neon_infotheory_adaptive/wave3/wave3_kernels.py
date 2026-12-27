# SPDX-License-Identifier: Apache-2.0
"""Wave 3 Clean-from-Source Algebraic & MBU Kernel Library (Arena DQI #6 / #14).

Combines all verified Wave 2 kernels (`wave2_kernels.py`) with Wave 3 strikes:
  - W3-1: Polarized GF(16) R=5 `xform3_polarized` over P^1(GF(16)) (-1,056 T in fwalk, 0 ancillas;
          from Arena DQI #8 `polarized_gf16_kernels.py`, Apache-2.0).
  - W3-2: `hoist_block4_opt` live-T + degree-2 HMR elimination of V3 (-168 T, peak 888 Q;
          from Arena DQI #8 `polarized_gf16_kernels.py`, Apache-2.0).
  - W3-5: Clean-Room Rational-Map Twisted Karatsuba `jb186_terms_for_pair` (3 x 62 = 186 T,
          0 ancillas, 0 decoded binary tables — derived purely from the 2-to-1 degree-2 rational
          map f(r + theta) = (r + theta) + c/(r + theta) on P^1(GF(2^12)) + clean 62-T
          `minorcircuit_22187.json`, verified 576/576 on all 31/31 (a, b) pairs and in Kickmix!).
"""
import importlib.util
import json
import sys
from functools import cache
from pathlib import Path
import kickmix as km

WAVE2_DIR = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2")
DQI8_DIR = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_elliptic_sub300b")
MC62_PATH = DQI8_DIR / "stack/fixed_input/runs/20261119T020200Z-return-payments/minorcircuit_22187.json"

if str(WAVE2_DIR) not in sys.path:
    sys.path.insert(0, str(WAVE2_DIR))

import wave2_kernels as W2  # noqa: E402

# Load polarized_gf16_kernels directly by file path without adding DQI8_DIR to sys.path
# (avoids shadowing dqi_neon_clean_q890/kernels/neon_kernels.py).
_pg_spec = importlib.util.spec_from_file_location("polarized_gf16_kernels", str(DQI8_DIR / "polarized_gf16_kernels.py"))
PG16 = importlib.util.module_from_spec(_pg_spec)
_pg_spec.loader.exec_module(PG16)

# Re-export Wave 2 & DQI #8 verified primitives
from wave2_kernels import (  # noqa: E402, F401
    outer2x2_gf12_154,
    pair70_multi_scalar,
    init_norm_with_phase_lift,
    quotient_phase_lifted_70,
    fused_conj_and_chart_154,
    endnode_f10_karatsuba_126,
    final_cell_karatsuba_fwd_297,
    final_cells_rev_sq2,
    phase_quotients12_lifted_79,
    compact_inverse_twelve_59,
    compact_inverse_twelve_61,
    gf24_inverse_deferred_171,
    gf24_inverse_closed_a0_233,
)
gf16_subfield_embedding = PG16.gf16_subfield_embedding
xform3_polarized = PG16.xform3_polarized
hoist_block4_opt = PG16.hoist_block4_opt

F12 = km.GF2Field(12)
DELTA = 2048


def _sq12(x: int) -> int:
    return F12.mul(x, x)


def _inv12(x: int) -> int:
    return F12.invert(x) if x else 0


def _sqrt12(x: int) -> int:
    return F12.pow(x, 2048) if x else 0


def _kappa(i: int) -> int:
    t = 2 * i
    return DELTA ^ F12.mul(t, t) ^ t


def _mul24(a: int, b: int) -> int:
    a0, a1 = a & 4095, a >> 12
    b0, b1 = b & 4095, b >> 12
    aa, bb = F12.mul(a0, b0), F12.mul(a1, b1)
    return (aa ^ F12.mul(DELTA, bb)) | ((F12.mul(a0 ^ a1, b0 ^ b1) ^ aa) << 12)


def _inv24(a: int) -> int:
    a0, a1 = a & 4095, a >> 12
    n = _sq12(a0) ^ F12.mul(a0, a1) ^ F12.mul(DELTA, _sq12(a1))
    ni = _inv12(n)
    return F12.mul(a0 ^ a1, ni) | (F12.mul(a1, ni) << 12)


def _inv_gf2(cols, n: int):
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(n)) for i in range(n)]
    aug = [(rows[i], 1 << i) for i in range(n)]
    for c in range(n):
        p = next(i for i in range(c, n) if (aug[i][0] >> c) & 1)
        aug[c], aug[p] = aug[p], aug[c]
        for i in range(n):
            if i != c and ((aug[i][0] >> c) & 1):
                aug[i] = (aug[i][0] ^ aug[c][0], aug[i][1] ^ aug[c][1])
    return [aug[i][1] for i in range(n)]


def _pull(m: int, cols, nbits: int = 24) -> int:
    return sum((((cols[i] & m).bit_count() & 1) << i) for i in range(nbits))


@cache
def _mc62_x2_terms():
    """Load clean-from-source 62-T (x*y, x^2*y) terms from minorcircuit_22187.json."""
    raw = json.loads(MC62_PATH.read_text())["terms"]
    # minorcircuit_22187 computes (x*y, x*y^2); swap (a, b) so (u, v) computes (u*v, u^2*v)!
    terms = tuple((b, a, w) for a, b, w in raw)
    assert len(terms) == 62
    return terms


@cache
def jb186_terms_for_pair(a: int, b: int):
    """100% clean-from-source 186-term (3 x 62) bilinear tensor for confluent_ext.Ext.joint_half('B', b, a):
    Takes head (24-bit coefficient view) and n (24-bit), outputs (d_delta, e_delta) (48-bit) where:
      d_delta = P(alpha_a) * n = (c0 + (2a + theta)*c1) * n
      e_delta = (sqrt(c0) + g0*sqrt(c1) + sqrt(c1)*theta) * n
    Derived algebraically via 2-to-1 collision on f(r + theta) = (r + theta) + c/(r + theta) in P^1(GF(2^12))
    + clean 62-T (x*y, x^2*y) leaf. Zero ancillas, zero decoded binary tables.
    """
    c = _kappa(a) ^ _kappa(b)
    g0_sc = _sqrt12((2 * a) ^ _kappa(a) ^ _kappa(b) ^ DELTA)

    def head_to_Z(h: int) -> int:
        c0, c1 = h & 4095, h >> 12
        sc0, sc1 = _sqrt12(c0), _sqrt12(c1)
        return (sc0 ^ F12.mul(g0_sc, sc1)) | (sc1 << 12)

    Z_of_head_cols = [head_to_Z(1 << i) for i in range(24)]

    seen = {}
    g0 = g1 = eta0 = eta1 = 0
    for r in range(4096):
        g = r | (1 << 12)
        eta = (_sq12(r) ^ DELTA ^ c) | (1 << 12)
        q = _mul24(eta, _inv24(g))
        q0, q1 = q & 4095, q >> 12
        pr = None if q1 == 0 else F12.mul(q0, _inv12(q1))
        if pr in seen:
            r0 = seen[pr]
            g0 = r0 | (1 << 12)
            g1 = g
            eta0 = (_sq12(r0) ^ DELTA ^ c) | (1 << 12)
            eta1 = eta
            break
        seen[pr] = r
    assert g0 and g1

    rg = _mul24(g1, _inv24(g0))
    rg2 = _mul24(rg, rg)
    lam = _mul24(_mul24(eta1, _inv24(eta0)), _inv24(rg)) & 4095
    lami = _inv12(lam)
    lam2 = _sq12(lam)

    Z_cols = [_mul24(1 << j, g0) for j in range(12)] + [_mul24(1 << j, g1) for j in range(12)]
    u_from_Z = _inv_gf2(Z_cols, 24)
    u_of_head = [
        sum((((u_from_Z[k] & Z_of_head_cols[i]).bit_count() & 1) << k) for k in range(24))
        for i in range(24)
    ]

    n_cols = [1 << j for j in range(12)] + [_mul24(1 << j, rg) for j in range(12)]
    m_from_n = _inv_gf2(n_cols, 24)
    m_of_n = [
        sum((((m_from_n[k] >> i) & 1) << k) for k in range(24))
        for i in range(24)
    ]

    slots = (
        ([x & 4095 for x in u_of_head], [x & 4095 for x in m_of_n],
         _mul24(eta0, 1 ^ _mul24(lami, rg)), _mul24(g0, 1 ^ _mul24(lami, rg))),
        ([x >> 12 for x in u_of_head], [x >> 12 for x in m_of_n],
         _mul24(eta0, _mul24(lam2, rg) ^ _mul24(lam, rg2)), _mul24(g0, _mul24(lam, rg) ^ rg2)),
        ([(x & 4095) ^ F12.mul(lam, x >> 12) for x in u_of_head],
         [(x & 4095) ^ F12.mul(lam, x >> 12) for x in m_of_n],
         _mul24(eta0, _mul24(lami, rg)), _mul24(g0, _mul24(lami, rg))),
    )
    mc_x2 = _mc62_x2_terms()
    terms = []
    for xcols, ycols, cd, ce in slots:
        for am, bm, w in mc_x2:
            um = _pull(am, xcols)
            vm = _pull(bm, ycols)
            wp = w & 4095
            wq = w >> 12
            terms.append((um, vm, _mul24(wq, cd) | (_mul24(wp, ce) << 24)))
    assert len(terms) == 186
    return tuple(terms)


def install_wave3_converter_polarized(f):
    """Install GF(16) evaluation points + polarized R=5 xform3_polarized (n-2 >= 9) into converter scope `f`,
    preserving ALL Wave 2 hooks (outer2x2_154 centre_fused, scalar_div 59T+multi_qphase, coupled GF(4)
    norm-phase lift in restore_divide/restore_multi/rwsn, pair70 border, and Karatsuba/sq2 final_cells)!
    """
    M = f["M"]
    _, _, pts, _ = gf16_subfield_embedding()

    def _mpow(x, j):
        if j == 0:
            return 1
        return 0 if x == 0 else M.EXP[(M.LOG[x] * j) % 4095]

    @cache
    def ev_gf16(n):
        return tuple(tuple(_mpow(pts[i], j) for j in range(n)) for i in range(n))

    f["ev"] = ev_gf16
    f["chart"].cache_clear()
    f["ext_evaluate"].cache_clear()

    def xform_gf16(b, dest, unit, other, delta, reverse):
        for i, t in enumerate(dest):
            point = pts[i]
            den = M.mul(point, point) ^ point ^ delta
            f["scaleview"](b, t, den if reverse else M.inv(den))
            co = f["ext_evaluate"](len(other), delta, i)
            j = next(jj for jj, v in enumerate(co) if v)
            x = other[j]
            for k, c_val in enumerate(co):
                if k != j:
                    f["axpy"](b, other[k], x, M.div(c_val, co[j]))
            f["axpy"](b, unit[1], unit[0], point)
            fac = co[j] if reverse else M.div(co[j], den)
            f["scaleview"](b, x, fac)
            f["xor_product"](b, unit[0], x, t)
            f["scaleview"](b, x, M.inv(fac))
            f["axpy"](b, unit[1], unit[0], point)
            for k, c_val in enumerate(co):
                if k != j:
                    f["axpy"](b, other[k], x, M.div(c_val, co[j]))

    f["xform"] = xform_gf16

    def fwalk_wave3(b, A, B, Y, n0, reverse, prior, frames=()):
        n = len(A) - 1
        if n == 1:
            return {"leaf": f["centre_fused"](b, B, Y, frames, reverse, prior["leaf"] if reverse else None)}
        i = (n0 - n) // 2
        size = (n0 - 1) // 2
        d = f["places"][i].d
        ca = f["chart"](n + 1, d)
        cb = f["chart"](n, d)
        cc = f["chart"](n - 1, d)
        f["transform"](b, A, ca)
        f["transform"](b, B, cb)
        if not reverse:
            for row in Y:
                f["transform"](b, row, cb)
        r, c = A[:2], A[2:]
        q, e = B[:2], B[2:]
        h = [row[:2] for row in Y]
        low = [row[2:] for row in Y]
        rw = f["flat"](r)
        qw = f["flat"](q)
        hw = [f["flat"](p) for p in h]
        f["native_place"](b, [q, r, *h], d)
        if reverse:
            R, = f["restore_divide"](b, qw, list(zip(hw, prior["up"])), [rw])
            f["O"].A.repay_product_input(b, rw, prior["post_r"])
        else:
            R = f["O"].divide_deferred(b, qw, rw)
        f["native_place"](b, [q, r, *h], d)
        f["xform"](b, c, r, B, d, False)
        f["transform"](b, c, f["ev"](n - 1), True)
        f["transform"](b, c, cc)
        cw = f["flat"](c[:2])
        f["native_place"](b, [c[:2], q, *h], d)
        if reverse:
            Q = f["source_reentry"](b, cw, qw, prior["post_q"])
        else:
            Q, *lower = f["multi_div"](b, cw, [qw, *hw])
        f["native_place"](b, [c[:2], q, *h], d)
        if reverse:
            f["direct_cross"](b, c, q, Y, i, size, True)
            f["xform"](b, e, q, c, d, False)
            f["transform"](b, e, f["ev"](n - 2), True)
        else:
            if n - 2 >= 9:
                xform3_polarized(b, [*low, e], [*h, q], c, d, False, f)
                for tail in (*low, e):
                    f["transform"](b, tail, f["ev"](n - 2), True)
            else:
                for tail, head in zip(low, h):
                    f["xform"](b, tail, head, c, d, False)
                    f["transform"](b, tail, f["ev"](n - 2), True)
                f["xform"](b, e, q, c, d, False)
                f["transform"](b, e, f["ev"](n - 2), True)
        f["transform"](b, c, cc, True)
        child = f["fwalk"](b, c, e, low, n0, reverse, prior["child"] if reverse else None, (*frames, (r, q, h, d)))
        f["transform"](b, c, cc)
        if reverse:
            if n - 2 >= 9:
                for tail in (*low, e):
                    f["transform"](b, tail, f["ev"](n - 2))
                xform3_polarized(b, [*low, e], [*h, q], c, d, True, f)
            else:
                f["transform"](b, e, f["ev"](n - 2))
                f["xform"](b, e, q, c, d, True)
                for tail, head in zip(low, h):
                    f["transform"](b, tail, f["ev"](n - 2))
                    f["xform"](b, tail, head, c, d, True)
        else:
            f["transform"](b, e, f["ev"](n - 2))
            f["xform"](b, e, q, c, d, True)
            f["direct_cross"](b, c, q, Y, i, size, False)
        f["native_place"](b, [c[:2], q, *h], d)
        if reverse:
            f["CE"].restore_multi(f["O"], b, cw, [(qw, Q), *zip(hw, prior["lower"])], [], [])
        else:
            post_q = f["source_return"](b, cw, qw, Q)
        f["native_place"](b, [c[:2], q, *h], d)
        f["transform"](b, c, cc, True)
        f["transform"](b, c, f["ev"](n - 1))
        f["xform"](b, c, r, B, d, True)
        f["native_place"](b, [q, r, *h], d)
        if reverse:
            f["O"].restore_with_shared_norm(b, qw, rw, R)
        else:
            post_r, up = f["source_to_payloads"](b, qw, rw, R, hw)
        f["native_place"](b, [q, r, *h], d)
        if reverse:
            for row in Y:
                f["transform"](b, row, cb, True)
        f["transform"](b, B, cb, True)
        f["transform"](b, A, ca, True)
        return {} if reverse else dict(child=child, up=up, post_q=post_q, post_r=post_r, lower=lower)

    f["fwalk"] = fwalk_wave3
