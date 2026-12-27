# SPDX-License-Identifier: Apache-2.0
"""Strike 6: Clean-room 186-T algebraic J_B kernel for all 14 early B-half calls (-168 T, 0 Q).

Algebraic derivation (100% clean-room, Apache-2.0):
  For early extractor nodes a in {1, 3, 4, 5}, b in {0..a-1} (not hoisted):
    d ^= PB(alpha_a) * n
    e ^= (sqrt(c0) + g0*sqrt(c1) + sqrt(c1)*theta) * n
  where g0 = sqrt(2a ^ kap(a) ^ kap(b) ^ DELTA).
  Setting Z = sqrt(c0) + g0*sqrt(c1) + sqrt(c1)*theta in K = GF(2^24):
    e ^= Z * n
    d ^= L_c(Z) * n,   where L_c(Z) = Z^2 + c * Z_hi^2,  c = kap(a) ^ kap(b) in {6, 92, 90}!
  Choosing F-basis {p, q'} of K such that L_c(p) * q' == L_c(q') * p (guaranteed by pigeonhole
  on P^1(K/F): t1, t2 in F with (L_c(p)/p) / (L_c(q)/q) = alpha in F*, set q' = alpha * q!):
    Z = x*p + y*q',  n = r*p + s*q'  (x, y, r, s in F = GF(2^12))
    e = (x*r)*p^2 + (y*s)*q'^2 + (x*s + y*r)*(p*q')
    d = (x^2*r)*(L_c(p)*p) + (y^2*s)*(L_c(q')*q') + (x^2*s + y^2*r)*(L_c(p)*q')!
  Computing ONLY THREE 62-T GF(2^12) Frobenius pairs (minorcircuit_22187.json):
    (x*r, x^2*r),  (y*s, y^2*s),  ((x+y)*(r+s), (x^2+y^2)*(r+s))
  computes BOTH d and e simultaneously in 3 * 62 = 186 CCX (vs 99 + 99 = 198 CCX), 0 ancillas!
  Saves -12 T per call x 14 calls (7 pairs x fwd+ret) = -168 T at Q = 889!
"""
from functools import cache
import json
from pathlib import Path
import kickmix as km

F = km.GF2Field(12)
DELTA = 2048


def _sqrt(x):
    return F.pow(x, 2048) if x else 0


def _kappa(i):
    t = 2 * i
    return DELTA ^ F.mul(t, t) ^ t


def _kmul(x, y):
    a0, a1 = x
    b0, b1 = y
    aa, bb = F.mul(a0, b0), F.mul(a1, b1)
    return (aa ^ F.mul(DELTA, bb), F.mul(a0 ^ a1, b0 ^ b1) ^ aa)


def _kinv(x):
    a0, a1 = x
    n = F.mul(a0, a0) ^ F.mul(a0, a1) ^ F.mul(DELTA, F.mul(a1, a1))
    ni = F.invert(n)
    return (F.mul(a0 ^ a1, ni), F.mul(a1, ni))


def _L(c, z):
    z2 = _kmul(z, z)
    return (z2[0] ^ F.mul(c, F.mul(z[1], z[1])), z2[1])


def _sc(x, s):
    return (F.mul(x[0], s), F.mul(x[1], s))


def _pack(x):
    return x[0] | (x[1] << 12)


def _coords(v, p, q):
    det = F.mul(p[0], q[1]) ^ F.mul(p[1], q[0])
    assert det != 0
    return (F.div(F.mul(v[0], q[1]) ^ F.mul(v[1], q[0]), det),
            F.div(F.mul(v[1], p[0]) ^ F.mul(v[0], p[1]), det))


def _pull(mask12, cols24):
    return sum((((mask12 & x).bit_count() & 1) << i) for i, x in enumerate(cols24))


@cache
def _find_aligned_basis(c):
    """Find F-basis (p, q') of K satisfying L_c(p) * q' == L_c(q') * p."""
    seen = {}
    for t in range(4096):
        z = (t, 1)
        r = _kmul(_L(c, z), _kinv(z))
        key = None if r[1] == 0 else F.div(r[0], r[1])
        if key in seen:
            p = (seen[key], 1)
            q0 = (t, 1)
            rp = _kmul(_L(c, p), _kinv(p))
            rq = _kmul(_L(c, q0), _kinv(q0))
            ratio = _kmul(rp, _kinv(rq))
            assert ratio[1] == 0 and ratio[0] != 0
            q = _sc(q0, ratio[0])
            assert _kmul(_L(c, p), q) == _kmul(_L(c, q), p)
            return p, q
        seen[key] = t
    raise ValueError(f"No Karatsuba-aligned basis for c={c}")


@cache
def jb186_terms(a, b, pair_file):
    """Build & exhaustively verify (all 576 basis pairs!) the 186-T tensor for early B-half (a, b).
    Input 1 (head, 24 bits): PB in standard coefficient view (c0, c1).
    Input 2 (n, 24 bits): K register n in standard (n0, n1) view.
    Output (48 bits): [d (bits 0..23), e (bits 24..47)] where:
      d = (c0 + (2a + theta)*c1) * n
      e = (sqrt(c0) + g0*sqrt(c1) + sqrt(c1)*theta) * n
    """
    c = _kappa(a) ^ _kappa(b)
    g0 = _sqrt((2 * a) ^ c ^ DELTA)
    p, q = _find_aligned_basis(c)
    pair62 = json.loads(Path(pair_file).read_text())['terms']
    assert len(pair62) == 62

    # Map basis vectors of head = (c0, c1) -> Z = (sqrt c0 + g0*sqrt c1, sqrt c1) -> (x, y) in {p, q}
    z_xy = []
    for i in range(24):
        c0 = (1 << i) if i < 12 else 0
        c1 = (1 << (i - 12)) if i >= 12 else 0
        z = (_sqrt(c0) ^ F.mul(g0, _sqrt(c1)), _sqrt(c1))
        z_xy.append(_coords(z, p, q))

    # Map basis vectors of n = (n0, n1) -> (r, s) in {p, q}
    n_rs = []
    for j in range(24):
        nv = ((1 << j), 0) if j < 12 else (0, (1 << (j - 12)))
        n_rs.append(_coords(nv, p, q))

    p2 = _kmul(p, p)
    q2 = _kmul(q, q)
    pq = _kmul(p, q)
    Lp_p = _kmul(_L(c, p), p)
    Lq_q = _kmul(_L(c, q), q)
    Lp_q = _kmul(_L(c, p), q)

    # Three Karatsuba minor62 calls:
    #   call 0: (x, x^2) * r       -> e gets (p^2 + p*q)*xr,   d gets (Lp_p + Lp_q)*x2r
    #   call 1: (y, y^2) * s       -> e gets (q^2 + p*q)*ys,   d gets (Lq_q + Lp_q)*y2s
    #   call 2: (x+y, x^2+y^2)*(r+s) -> e gets (p*q)*(x+y)(r+s), d gets (Lp_q)*(x^2+y^2)(r+s)
    # Note minorcircuit_22187.json: (nm, hm, out) where out_lo = nm*hm (linear), out_hi = nm*hm^2 (square)!
    calls = [
        ([v[0] for v in z_xy], [v[0] for v in n_rs], (p2[0] ^ pq[0], p2[1] ^ pq[1]), (Lp_p[0] ^ Lp_q[0], Lp_p[1] ^ Lp_q[1])),
        ([v[1] for v in z_xy], [v[1] for v in n_rs], (q2[0] ^ pq[0], q2[1] ^ pq[1]), (Lq_q[0] ^ Lp_q[0], Lq_q[1] ^ Lp_q[1])),
        ([v[0] ^ v[1] for v in z_xy], [v[0] ^ v[1] for v in n_rs], pq, Lp_q),
    ]
    terms = []
    for hcols, ncols, e_wt, d_wt in calls:
        for nm, hm, out in pair62:
            lin_part = out & 4095
            sq_part = out >> 12
            u24 = _pull(hm, hcols)
            v24 = _pull(nm, ncols)
            w48 = _pack(_sc(d_wt, sq_part)) | (_pack(_sc(e_wt, lin_part)) << 24)
            if u24 and v24 and w48:
                terms.append((u24, v24, w48))
    assert len(terms) == 186

    # Exhaustive verification on ALL 576 binary basis pairs!
    for i in range(24):
        c0 = (1 << i) if i < 12 else 0
        c1 = (1 << (i - 12)) if i >= 12 else 0
        pa = (c0 ^ F.mul(2 * a, c1), c1)
        z = (_sqrt(c0) ^ F.mul(g0, _sqrt(c1)), _sqrt(c1))
        for j in range(24):
            nv = ((1 << j), 0) if j < 12 else (0, (1 << (j - 12)))
            exp = _pack(_kmul(pa, nv)) | (_pack(_kmul(z, nv)) << 24)
            got = 0
            for u, v, w in terms:
                if ((u >> i) & 1) and ((v >> j) & 1):
                    got ^= w
            assert got == exp, f"JB186 mismatch at (a={a},b={b},i={i},j={j})"
    return tuple(terms)


def install(CE, pair_file, counts=None):
    """Patch Ext.joint_half to use our clean-room 186-T J_B kernel on early B-halves (a < 6)!"""
    from field_tensor import accumulate_product
    orig_joint_half = CE.Ext.joint_half
    pf = str(pair_file)

    def joint_half_jb186(self, kind, head, n, d, e, b, a, reverse=False):
        if a not in CE.ALIGNED and kind == 'B':
            kp = _kappa(b) ^ _kappa(a)
            terms = jb186_terms(a, b, pf)
            if reverse:
                self.b.swap(n, d)
                self.RQ.public_scale(self.b, d, kp)
            accumulate_product(self.b, head, n, km.array([*d, *e]), terms)
            if not reverse:
                self.RQ.public_scale(self.b, d, F.invert(kp))
                self.b.swap(n, d)
            if counts is not None:
                counts['early_jb186'] += 1
            return
        return orig_joint_half(self, kind, head, n, d, e, b, a, reverse=reverse)

    CE.Ext.joint_half = joint_half_jb186
