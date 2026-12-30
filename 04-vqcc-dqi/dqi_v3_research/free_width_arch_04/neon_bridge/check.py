# SPDX-License-Identifier: Apache-2.0
"""Cross-Bezout, dual-residual bridge, and single bilinear form analysis for
both t=3 transfer sites (m=18 and m=28) on the fixed DQI RS [4095,4025,71]
benchmark over GF(4096). Run only via: python -I -B ../guard.py check.py
"""
import collections
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import four as j

from chart import equal, pack, powrow, vdm
from opening import triangular_nonunit
from pivot import bitpack, g, xorprod
from unit import couple, mask, scale

np, mul, sq, I = j.np, j.mul, j.sq, j.I
LIVE_BITS = 853  # 71 words (852 bits) + 1 control bit
FREE_BITS = 36   # 889 - 853 = 36 clean ancilla bits (3 words)
PEAK_Q = LIVE_BITS + FREE_BITS  # 889

# Pinned direct3.json digests for cross-verification of fixture integrity.
PINNED_DIRECT3 = {
    "weighted": {
        "18": "62fa18b5c8ba6925f096931c8284b142fc26a543925f7733348d44ce3d6200d5",
        "28": "f6ddcf5c609868bf1b911d42f4113e70fcfdabdb1dab22f517ba7f23f065b266",
    },
    "historical": {
        "18": "4091e09820425d785fc33544d8fa746a213f6f6c3681bb45bd84ce90e39fee7e",
        "28": "ffc91adce0784082106d976bd07d90cd1226db5e972371f80c91777eea0ae390",
    },
    "directed": {
        "18": "81f96eae5065163126c5c645878a85275eecf6731a39c54e99ba0da27dddb40a",
        "28": "2cd2d8381e5467f084938bde8d295444991b0bfa8a6da6b3d32b7b50db615160",
    },
}


# ---------------- Bilinear middle-product helpers (word-level) ----------------

def middle_k(x, y, out_len):
    """Exact Vandermonde middle product: return coefficients [ly-1 : ly-1+out_len]
    of x*y where len(x) = len(y) + out_len - 1. Uses exactly len(x) field muls.
    """
    ly = len(y)
    lx = len(x)
    assert lx == ly + out_len - 1
    w = x.shape[1]
    res = j.blank(out_len, w)
    for pt, row in enumerate(vdm(lx)):
        a = np.bitwise_xor.reduce(mul(np.asarray(row, np.int32)[:, None], x), axis=0)
        b = np.bitwise_xor.reduce(
            mul(np.asarray(powrow(pt, ly)[::-1], np.int32)[:, None], y), axis=0
        )
        v = mul(a, b)
        p = 1
        for k in range(out_len):
            res[k] ^= mul(p, v) if p != 1 else v
            p = j.M.mul(p, pt)
    return res


def single_bilinear_aHT(a, H, T):
    """Exact rank-9 single bilinear form computing [z^6, z^7](a*(H + z^6*T)).
    Uses 8 products via middle_k(a[0:8], [H0..H5, T0], 2) plus 1 product a0*T1.
    """
    assert len(a) == 8 and len(H) == 6 and len(T) == 2
    ext = np.vstack((H, T[:1]))  # length 7: [H0..H5, T0]
    r = middle_k(a, ext, 2)      # 8 field products
    r[1] ^= mul(a[0], T[1])      # 1 field product -> 9 total
    return r


def route_r1_forward_and_eta(a, b, T, n0):
    """Optimized right-boundary algorithm R1 using ONLY (a[0:8], b[0:6], T[0:2]).
    Improvements over direct3.py:
      - d1[0:4] via vdm(5) middle product: 5 muls (was 8)
      - d0[0:2] at m=28 via vdm(3) middle product: 3 muls (was 4)
      - r0..r3 via r = a*r^2: 5 muls (was 6)
    Total products/direction: 39 (m=18, 3 inv) and 42 (m=28, 4 inv) = 81 (-9 vs 90).
    """
    # 1. f3 = a/b mod z^2: 3 muls + 1 inv
    ib0 = I[b[0]]
    assert ib0.all()
    f3_0 = mul(a[0], ib0)
    f3_1 = mul(a[1] ^ mul(f3_0, b[1]), ib0)
    f3 = np.stack((f3_0, f3_1))

    # 2. d1[0:4] = (a + f3*b)[2:6]: 5 muls via middle_k(b[1:6], f3, 4)
    d1 = a[2:6] ^ middle_k(b[1:6], f3, 4)

    # 3. f2 = b/d1 mod z^2: 3 muls + 1 inv
    id1 = I[d1[0]]
    assert id1.all()
    f2_0 = mul(b[0], id1)
    f2_1 = mul(b[1] ^ mul(f2_0, d1[1]), id1)
    f2 = np.stack((f2_0, f2_1))

    # 4. d0[0:2] = (b + f2*d1)[2:4]: 2 muls (m=18) or 3 muls (m=28)
    if n0:
        d0_0 = np.ones_like(a[0])
        d0_1 = b[3] ^ mul(f2_0, d1[3]) ^ mul(f2_1, d1[2])
        d0 = np.stack((d0_0, d0_1))
    else:
        d0 = b[2:4] ^ middle_k(d1[1:4], f2, 2)

    # 5. u = f3*f2 + z^2: 3 muls (Karatsuba)
    p = mul(f3_0, f2_0)
    q = mul(f3_1, f2_1)
    u = np.stack((p, p ^ q ^ mul(f3_0 ^ f3_1, f2_0 ^ f2_1), q ^ 1))

    # 6. r0..r3 of 1/a via r = a*r^2: 5 muls + 1 inv
    r0 = I[a[0]]
    assert r0.all()
    r0_sq = sq(r0)
    r1 = mul(a[1], r0_sq)
    r1_sq = sq(r1)
    r2 = mul(a[2], r0_sq) ^ mul(a[0], r1_sq)
    r3 = mul(a[3], r0_sq) ^ mul(a[1], r1_sq)
    h = np.stack((r0_sq, r1_sq, sq(r2), sq(r3)))

    # 7. r4..r7 (two parity middle products): 5 + 5 = 10 muls
    w = a.shape[1]
    v = j.blank(4, w)
    zero = j.blank(1, w)
    for p0 in (0, 1):
        v[p0::2] = middle_k(np.vstack((zero, a[p0:8:2])), h, 2)

    # 8. eta = [z^6, z^7](u*r): 4 muls
    eta = middle_k(v, u, 2)

    # 9. Y = a*(T + eta)/d0 mod z^2: 3 + (1 or 3) muls (+ 0 or 1 inv)
    s = T ^ eta
    z0 = mul(a[0], s[0])
    z1 = mul(a[0], s[1]) ^ mul(a[1], s[0])
    if n0:
        Y = np.stack((z0, z1 ^ mul(d0[1], z0)))
    else:
        id0 = I[d0[0]]
        assert id0.all()
        y0 = mul(z0, id0)
        y1 = mul(z1 ^ mul(d0[1], y0), id0)
        Y = np.stack((y0, y1))

    # Reverse check using same (d0, eta, r0)
    t_num0 = mul(d0[0], Y[0]) if not n0 else Y[0]
    t_num1 = (mul(d0[0], Y[1]) ^ mul(d0[1], Y[0])) if not n0 else (Y[1] ^ mul(d0[1], Y[0]))
    t0 = mul(t_num0, r0)
    t1 = mul(t_num1 ^ mul(a[1], t0), r0)
    T_back = np.stack((t0, t1)) ^ eta
    return Y, T_back, eta, d0, u, f3, f2, d1


def route_r2_projective(a, b, T, n0):
    """Projective Cross-Bezout elimination R2 using f2*a + u*b = z^4*d0 with
    f2_tilde = 1 + alpha*z (lambda = 1/f2_0 = d1_0/b_0). Eliminates d1[2:4]
    and explicit f2 completely. Verifies resultant lambda = u_tilde(alpha).
    Products/dir: 42 (m=18, 3 inv) and 44 (m=28, 4 inv) = 86 (-4 vs 90).
    """
    ib0 = I[b[0]]
    f3_0 = mul(a[0], ib0)
    b1_norm = mul(b[1], ib0)
    f3_1 = mul(a[1], ib0) ^ mul(f3_0, b1_norm)
    f3 = np.stack((f3_0, f3_1))

    # Only d1[0:2] needed (3 muls)
    d1_01 = a[2:4] ^ middle_k(b[1:4], f3, 2)
    id1 = I[d1_01[0]]
    alpha = b1_norm ^ mul(d1_01[1], id1)
    lam = mul(d1_01[0], ib0)

    ut0 = f3_0
    ut1 = f3_1 ^ mul(alpha, f3_0)
    ut2 = lam ^ mul(alpha, f3_1)
    ut = np.stack((ut0, ut1, ut2))

    # Exact resultant identity: ut(alpha) == lam
    res_check = ut2 ^ mul(alpha, ut1) ^ mul(sq(alpha), ut0)
    j.eq(res_check, lam)

    # d0_tilde = [z^4, z^5]((1 + alpha*z)*a + ut*b)
    if n0:
        d0t0 = lam
        d0t1 = a[5] ^ mul(alpha, a[4]) ^ mul(ut0, b[5]) ^ mul(ut1, b[4]) ^ mul(ut2, b[3])
        d0t = np.stack((d0t0, d0t1))
    else:
        a_part = np.stack((a[4] ^ mul(alpha, a[3]), a[5] ^ mul(alpha, a[4])))
        d0t = a_part ^ middle_k(b[2:6], ut, 2)

    # r0..r7 of 1/a: 5 + 10 = 15 muls + 1 inv
    r0 = I[a[0]]
    r0_sq = sq(r0)
    r1 = mul(a[1], r0_sq)
    r1_sq = sq(r1)
    r2 = mul(a[2], r0_sq) ^ mul(a[0], r1_sq)
    r3 = mul(a[3], r0_sq) ^ mul(a[1], r1_sq)
    h = np.stack((r0_sq, r1_sq, sq(r2), sq(r3)))
    w = a.shape[1]
    v = j.blank(4, w)
    zero = j.blank(1, w)
    for p0 in (0, 1):
        v[p0::2] = middle_k(np.vstack((zero, a[p0:8:2])), h, 2)

    eta_t = middle_k(v, ut, 2)  # lambda * eta

    if n0:
        ilam = mul(b[0], id1)  # 1/lambda = f2_0, no 4th inverse
        eta = mul(eta_t, ilam)
        d0_1 = mul(d0t[1], ilam)
        s = T ^ eta
        z0 = mul(a[0], s[0])
        z1 = mul(a[0], s[1]) ^ mul(a[1], s[0])
        Y = np.stack((z0, z1 ^ mul(d0_1, z0)))
    else:
        s = mul(lam, T) ^ eta_t
        z0 = mul(a[0], s[0])
        z1 = mul(a[0], s[1]) ^ mul(a[1], s[0])
        id0t = I[d0t[0]]
        y0 = mul(z0, id0t)
        y1 = mul(z1 ^ mul(d0t[1], y0), id0t)
        Y = np.stack((y0, y1))
    return Y


# ---------------- Dual-residual & Cross-Bezout word suite ----------------

def verify_dual_and_bezout(v, m, counters):
    """Verify all 7 Cross-Bezout & dual-residual identities on active columns,
    and return the exact dual-residual step inputs (c0_67, e1_23, e2_1, eta)
    for the gate-level prototypes.
    """
    act = v["active"]
    w_all = len(act)
    # Prepare full-width arrays with deterministic occupied values off-branch.
    c0_67_all = np.vstack((v["a"][6] ^ 0x5A3, v["a"][7] ^ 0xA35)).copy()
    e1_23_all = np.vstack((v["b"][4] ^ 0x3C9, v["b"][5] ^ 0xC93)).copy()
    e2_1_all = (v["a"][1] ^ 0x71D).copy()
    eta_all = np.vstack((v["a"][4] ^ 0x1B7, v["a"][5] ^ 0xB71)).copy()
    # Inject explicit zero off-branch cases to stress zero-input safety.
    off_idx = np.flatnonzero(~act)
    if len(off_idx):
        c0_67_all[:, off_idx[::3]] = 0
        e1_23_all[:, off_idx[::3]] = 0
        e2_1_all[off_idx[::3]] = 0
        eta_all[:, off_idx[::3]] = 0

    if not act.any():
        return c0_67_all, e1_23_all, e2_1_all, eta_all, None

    a = v["a"][:, act]
    b = v["b"][:, act]
    T = v["T"][:, act]
    Y_ref = v["Y"][:, act]
    d0 = v["d0"][:, act]
    H = v["H"][:, act]
    u = v["u"][:, act]
    f2 = v["f2"][:, act]
    f3 = v["f3"][:, act]
    d1 = v["d1"][:, act]
    f1 = v["f1"][:, act]
    n0 = (m == 18)

    # 1. Transition matrix M3 = [[v, z^2 u], [w, z^2 f2]], det = v*f2 + u*w = z^4.
    vp = j.prod(u, f1)
    assert len(vp) == 4
    vp[2:4] ^= f3
    wp = j.prod(f2, f1)
    assert len(wp) == 3
    wp[2] ^= 1
    det = j.prod(vp, f2) ^ j.prod(u, wp)
    assert not det[:4].any() and (det[4] == 1).all()

    # 2. Dual residual c0[0:8] = (v / a) mod z^8 (Cross-Bezout 2a: a*c0 == v mod z^8).
    c0 = j.ag.solve(j.cut(vp, 8), a, 8)
    # Check c0[0:2] == 1/d0 mod z^2.
    one2 = j.blank(2, a.shape[1])
    one2[0] = 1
    j.eq(c0[:2], j.ag.solve(one2, d0, 2))
    if n0:
        assert (d0[0] == 1).all() and (c0[0] == 1).all()
        j.eq(c0[1], d0[1])

    # 3. Division-free 3-step dual-residual shear: z^2 e_{j+1} = f_{j+1} e_j + c_j, c_{j+1} = e_j.
    e0 = np.vstack((H, T))  # length 8
    e1_full = (j.prod(f1, e0)[:8] ^ c0)[2:8]  # e1[0:6]
    e2_full = (j.prod(f2, e1_full)[:6] ^ e0[:6])[2:6]  # e2[0:4]
    e3_full = (j.prod(f3, e2_full)[:4] ^ e1_full[:4])[2:4]  # e3[0:2]
    j.eq(e3_full, Y_ref)
    # Check e1[0:2] == 1/b mod z^2 and e2[0:2] == 1/a mod z^2.
    j.eq(e1_full[:2], j.ag.solve(one2, b, 2))
    j.eq(e2_full[:2], j.ag.solve(one2, a, 2))

    # 4. Direct 3-step shear formula (3): Y = [z^6, z^7](v*e0 + u*c0).
    y_shear = (j.prod(vp, e0)[6:8]) ^ (j.prod(u, c0)[6:8])
    j.eq(y_shear, Y_ref)

    # 5. Step-by-step in-place 2-word bridge T -> e1[4:6] -> e2[2:4] -> Y.
    r1_0 = mul(f1[0], T[0]) ^ mul(f1[1], H[5]) ^ c0[6]
    r1_1 = mul(f1[0], T[1]) ^ mul(f1[1], T[0]) ^ c0[7]
    j.eq(np.stack((r1_0, r1_1)), e1_full[4:6])
    r2_0 = mul(f2[0], r1_0) ^ mul(f2[1], e1_full[3]) ^ H[4]
    r2_1 = mul(f2[0], r1_1) ^ mul(f2[1], r1_0) ^ H[5]
    j.eq(np.stack((r2_0, r2_1)), e2_full[2:4])
    r3_0 = mul(f3[0], r2_0) ^ mul(f3[1], e2_full[1]) ^ e1_full[2]
    r3_1 = mul(f3[0], r2_1) ^ mul(f3[1], r2_0) ^ e1_full[3]
    j.eq(np.stack((r3_0, r3_1)), Y_ref)

    # 6. Cross-Bezout row elimination: f2*a + u*b = z^4*d0 mod z^6, and
    #    partial-fraction identities f2*d1 + b = z^2*d0 mod z^4.
    cb_row = j.prod(f2, a)[:6] ^ j.prod(u, b)[:6]
    assert not cb_row[:4].any()
    j.eq(cb_row[4:6], d0)
    cb_step = j.prod(f2, d1)[:4] ^ b[:4]
    assert not cb_step[:2].any()
    j.eq(cb_step[2:4], d0)

    # 7. Inverse dual-residual identities with c3 = e2:
    #    a*c3 + z^2*b*Y == 1 mod z^4  and  u*c3 + z^2*f2*Y == H[0:4] mod z^4.
    lhs_a = j.prod(a[:4], e2_full)[:4]
    lhs_a[2:4] ^= j.prod(b[:2], Y_ref)[:2]
    assert (lhs_a[0] == 1).all() and not lhs_a[1:4].any()
    lhs_u = j.prod(u, e2_full)[:4]
    lhs_u[2:4] ^= j.prod(f2, Y_ref)[:2]
    j.eq(lhs_u, H[:4])

    # 8. Exact rank-9 single bilinear form replacing a*T + high(a*H).
    num_aHT = single_bilinear_aHT(a, H, T)
    j.eq(num_aHT, j.prod(d0, Y_ref)[:2])

    # 9. Optimized right-boundary routes R1 (39/42 muls) and R2 (42/44 muls).
    Y_r1, T_r1, eta, d0_r1, u_r1, f3_r1, f2_r1, d1_r1 = route_r1_forward_and_eta(a, b, T, n0)
    j.eq(Y_r1, Y_ref)
    j.eq(T_r1, T)
    j.eq(d0_r1, d0)
    j.eq(u_r1, u)
    j.eq(f3_r1, f3)
    j.eq(f2_r1, f2)
    j.eq(d1_r1, d1)
    Y_r2 = route_r2_projective(a, b, T, n0)
    j.eq(Y_r2, Y_ref)

    # Nonzero statistics for offset/term necessity.
    counters["active"] += int(a.shape[1])
    counters["nonzero_eta"] += j.pop(eta.any(axis=0))
    counters["nonzero_c0_67"] += j.pop(c0[6:8].any(axis=0))
    counters["nonzero_e0_45"] += j.pop(H[4:6].any(axis=0))
    counters["nonzero_e1_23"] += j.pop(e1_full[2:4].any(axis=0))
    counters["zero_f1_1"] += j.pop(f1[1] == 0)
    counters["zero_f2_1"] += j.pop(f2[1] == 0)
    counters["zero_f3_1"] += j.pop(f3[1] == 0)
    counters["zero_u_2"] += j.pop(u[2] == 0)
    counters["zero_v_3"] += j.pop(vp[3] == 0)

    c0_67_all[:, act] = c0[6:8]
    e1_23_all[:, act] = e1_full[2:4]
    e2_1_all[act] = e2_full[1]
    eta_all[:, act] = eta
    return c0_67_all, e1_23_all, e2_1_all, eta_all, np.vstack((eta, d0, Y_ref))


# ---------------- Gate-level prototypes (all exact peak <= 889 Q) ----------------

def _two_word_poly(sim, c, p0, p1, T, mult):
    """In-place controlled multiply (mult=True) or divide (mult=False) of 2-word
    register T by p0 + p1*z mod z^2. Exact T = 264, peak ancillas = 36 (889 Q).
    """
    inv = j.ag.reciprocal(sim, p0, on=c)
    diag, drop = mask(sim, c, p0)

    def sanitize():
        sim.x(c)
        sim.cx(c, diag[0])
        sim.cx(c, inv[0])
        sim.x(c)

    sanitize()
    triangular_nonunit(sim, c, [p1], diag, inv, T, mult)
    sanitize()
    drop()
    j.ag.reciprocal(sim, p0, on=c, discard=inv)


def _two_word_unit_poly(sim, c, p1, T):
    """In-place controlled multiply/divide (self-inverse in char 2) of 2-word
    register T by 1 + p1*z mod z^2. Exact T = 54, peak ancillas = 12 (865 Q).
    """
    m1, drop = mask(sim, c, p1)
    xorprod(sim, m1, T[0], T[1])
    drop()


def eta_apply_gate(sim, c, a0, a1, d0_0, d0_1, eta, T, n0, back=False):
    """Gate prototype 1: T -> a*(T + eta)/d0 mod z^2 at exact 889 Q.
    Forward T = return T = 342 (m=18) / 552 (m=28).
    """
    def add_eta():
        for src, dst in zip(eta, T):
            for x, y in zip(src, dst):
                sim.ccx(c, x, y)

    def mul_a():
        _two_word_poly(sim, c, a0, a1, T, not back)

    def div_d0():
        if n0:
            _two_word_unit_poly(sim, c, d0_1, T)
        else:
            _two_word_poly(sim, c, d0_0, d0_1, T, back)

    ops = (div_d0, mul_a, add_eta) if back else (add_eta, mul_a, div_d0)
    for fn in ops:
        fn()


def bilinear_bridge_gate(sim, c, a, H, d0_0, d0_1, T, n0, back=False):
    """Gate prototype 2: in-place T -> (a*T + floor(a*H/z^6))/d0 mod z^2 at 889 Q.
    Forward T = return T = 696 (m=18) / 906 (m=28).
    """
    def mul_a():
        _two_word_poly(sim, c, a[0], a[1], T, not back)

    def add_high():
        couple(sim, c, a[1:8], H, T)

    def div_d0():
        if n0:
            _two_word_unit_poly(sim, c, d0_1, T)
        else:
            _two_word_poly(sim, c, d0_0, d0_1, T, back)

    ops = (div_d0, add_high, mul_a) if back else (mul_a, add_high, div_d0)
    for fn in ops:
        fn()


def _dual_shear_step(sim, c, L, M, adj, off, R, back=False):
    """One division-free dual-residual bridge step on 2-word tail register R:
      R_0' = L*R_0 + M*adj + off_0
      R_1' = L*R_1 + M*R_0 + off_1
    Standalone controlled with arbitrary off-branch data: 342 T, peak 889 Q.
    """
    def add_off():
        for src, dst in zip(off, R):
            for x, y in zip(src, dst):
                sim.ccx(c, x, y)

    def add_adj():
        mm, drop = mask(sim, c, M)
        xorprod(sim, mm, adj, R[0])
        drop()

    def apply_mat():
        inv = j.ag.reciprocal(sim, L, on=c)
        diag, drop = mask(sim, c, L)

        def sanitize():
            sim.x(c)
            sim.cx(c, diag[0])
            sim.cx(c, inv[0])
            sim.x(c)

        sanitize()
        if not back:
            scale(sim, diag, inv, R[1], False)
            mm, drop_m = mask(sim, c, M)
            xorprod(sim, mm, R[0], R[1])
            drop_m()
            scale(sim, diag, inv, R[0], False)
        else:
            scale(sim, diag, inv, R[0], True)
            mm, drop_m = mask(sim, c, M)
            xorprod(sim, mm, R[0], R[1])
            drop_m()
            scale(sim, diag, inv, R[1], True)
        sanitize()
        drop()
        j.ag.reciprocal(sim, L, on=c, discard=inv)

    ops = (add_off, add_adj, apply_mat) if back else (apply_mat, add_adj, add_off)
    for fn in ops:
        fn()


def dual_bridge_3step_gate(sim, c, f1, f2, f3, c0_67, e0_45, e1_23, e2_1, R, back=False):
    """Gate prototype 3: 3-step parent-to-child dual-residual bridge propagating
    T = e0[6:8] -> e1[4:6] -> e2[2:4] -> e3[0:2] = Y in-place at exact 889 Q.
    Shares e0[5] = e0_45[1] and e1[3] = e1_23[1] (15 port words + c).
    Forward T = return T = 3 * 342 = 1026 T (standalone controlled).
    """
    steps = (
        (f1[0], f1[1], e0_45[1], c0_67),
        (f2[0], f2[1], e1_23[1], e0_45),
        (f3[0], f3[1], e2_1, e1_23),
    )
    if back:
        for L, M, adj, off in reversed(steps):
            _dual_shear_step(sim, c, L, M, adj, off, R, True)
    else:
        for L, M, adj, off in steps:
            _dual_shear_step(sim, c, L, M, adj, off, R, False)


def run_gate_batch(name, arr, flag, expected_T, call_fn):
    """Execute forward + phase probe + reverse on ExactGateSim at 889 Q."""
    n_words, lanes = arr.shape
    c = 12 * n_words
    bit = int.from_bytes(np.packbits(flag.astype(np.uint8), bitorder="little").tobytes(), "little")
    sim = g.ExactGateSim(pack(arr) + [bit], lanes, FREE_BITS, LIVE_BITS)
    regs = [list(range(12 * k, 12 * (k + 1))) for k in range(n_words)]
    before = sim.v.copy()

    call_fn(sim, c, regs, False)
    sim.check_clean()
    expected_arr = arr.copy()
    expected_arr[-2:] = expected_T
    equal(sim, regs, expected_arr)
    assert sim.v[c] == bit

    fwd_T = sim.t_count()
    fwd_ops = sim.ops.copy()
    fwd_mids = sim.next_mid
    phase = j.ag.phase_probe(sim, c + 1)
    after_phase_ops = sim.ops.copy()

    call_fn(sim, c, regs, True)
    sim.check_clean()
    ret_T = sim.t_count() - fwd_T
    assert ret_T == fwd_T
    res = j.ag.measurement(sim, before, phase, fwd_ops, fwd_mids, lanes, fwd_T, ret_T, after_phase_ops)
    assert res["peak_Q"] == PEAK_Q, (name, res["peak_Q"])
    return res


def update_gate_summary(acc, res):
    if not acc:
        acc.update(
            rows=res["rows"],
            forward_T=res["forward_T"],
            return_T=res["return_T"],
            peak_Q=res["peak_Q"],
            HMR_forward=res["HMR_forward"],
            HMR_return=res["HMR_return"],
            sign_lane_pairs=res["sign_lane_pairs"],
            forward_ops=res["forward_ops"],
            return_ops=res["return_ops"],
            failed_values=0,
            failed_phases=0,
            unclean_scratch=0,
        )
    else:
        assert acc["forward_T"] == res["forward_T"]
        assert acc["return_T"] == res["return_T"]
        assert acc["HMR_forward"] == res["HMR_forward"]
        assert acc["HMR_return"] == res["HMR_return"]
        acc["rows"] += res["rows"]
        acc["peak_Q"] = max(acc["peak_Q"], res["peak_Q"])
        acc["sign_lane_pairs"] += res["sign_lane_pairs"]


# ---------------- Whole-budget and width-sensitivity audit ----------------

def budget_audit():
    room_889 = j.room4(889, 300)
    base_no_t3 = 85962
    ref_t3_both = 2 * (467 + 563)  # 2060 T

    # Check exact room4(q, 300) across q = 889..1150 (no extra words vs +1, +2, +6, +7 words).
    q_table = {}
    first_zero_fail_q = None
    for q in range(889, 1151):
        r = j.room4(q, 300)
        b0 = j.project4(0, q)
        if first_zero_fail_q is None and r <= 0:
            first_zero_fail_q = q
        if q in (889, 895, 896, 901, 913, 925, 961, 973):
            q_table[str(q)] = dict(
                extra_words=(q - 889) / 12.0,
                room4_300_T=round(r, 6),
                score_if_t3_zero_B=round(b0, 6),
            )

    def proj_entry(T_both, q=889, note=""):
        return dict(
            T_both=T_both,
            q=q,
            whole_B=round(j.project4(T_both, q), 6),
            margin_300_T=round(j.room4(q, 300) - T_both, 6),
            passes_300=bool(T_both < j.room4(q, 300)),
            note=note,
        )

    # Consistent whole-block budget when relocating work across [m, m+1, m+3] + [m+1, m+2, m+3] + [m, m+3, m+4].
    # In the 88022 T tree, the four existing left-subtree transfers cost:
    #   m=18: 963 + 696 = 1659 T/dir;  m=28: 1380 + 696 = 2076 T/dir  -> 3735 T/dir = 7470 T both dirs.
    existing_left_transfers_both = 2 * (963 + 696 + 1380 + 696)  # 7470 T
    whole_block_room_both = room_889 + existing_left_transfers_both  # 12368.054 T

    # Unroll-3 step-by-step cascade delta over the existing 3735 T/dir:
    #   m=18: (1779 + 1380 + 696) - 1659 = 2196 T/dir
    #   m=28: (2280 + 1380 + 696) - 2076 = 2280 T/dir  -> 4476 T/dir = 8952 T both dirs.
    unroll3_delta_both = 2 * (2196 + 2280)
    # Optimistic unroll-3 with step-2 reciprocals + y granted free (-294 T/site/dir):
    unroll3_step2_free_rec_both = unroll3_delta_both - 2 * 2 * 294

    # Right-boundary scenarios (fixed 85962 T base):
    direct3_prod_only = 2 * 90 * 42          # 7560 T
    r1_prod_only = 2 * 81 * 42               # 6804 T
    r1_with_7_rec = r1_prod_only + 2 * 7 * 114  # 8400 T
    r2_prod_only = 2 * 86 * 42               # 7224 T
    # Common-terms counterfactual: grant all 29 common muls + 5 invs free -> 25+27 = 52 new muls/dir
    new_only_prod = 2 * 52 * 42              # 4368 T
    # Add ONLY the verified eta_apply_gate overhead over product-only (342+552 - 420 = 474 T/dir):
    new_only_plus_eta_gate_overhead = new_only_prod + 2 * ((342 + 552) - 10 * 42)  # 5316 T

    # Verified gate floors:
    eta_apply_both = 2 * (342 + 552)         # 1788 T
    bilinear_bridge_both = 2 * (696 + 906)   # 3204 T
    dual_3step_standalone_both = 2 * (1026 + 1026)  # 4104 T
    dual_3step_fused_core_both = 2 * (660 + 702)    # 2724 T

    # Full 8-word dual-residual shear (replaces whole 6-transfer block: 7470 T + room4 = 12368 T budget):
    # Propagation core = 15 muls/site/dir = 630 T/site/dir = 2520 T both sites both dirs.
    # Input c0[2:8] (>=34 + 38 = 72 muls/dir = 6048 T) + cleanup (e2[2:4] >=7, e1[4:6] >=15, T >=39/42 -> 61+64 = 125 muls/dir = 10500 T).
    # Plus +6 extra words (+72 Q -> 961 Q!).
    full_dual_shear_prods_only_both = 2 * (15 + 15 + 34 + 38 + 61 + 64) * 42  # 227*84 = 19068 T
    # Adjusted to 85962 T frame by subtracting the replaced 7470 T left transfers:
    full_dual_shear_net_t3_both = full_dual_shear_prods_only_both - existing_left_transfers_both

    # In-place 2-word dual bridge + priced input/cleanup of c0[6:8] (>=2*25 muls/site/dir) +
    # preserving e0[4:6], e1[2:4] via transfer reversal (m=18: 2*963+2*696; m=28: 2*1380+2*696):
    c0_67_in_out_prods_both = 2 * (2 * 25 + 2 * 27) * 42  # 104*84 = 8736 T (word lower bound, free inv)
    inplace_dual_with_c0_only_both = dual_3step_fused_core_both + c0_67_in_out_prods_both

    return dict(
        base_without_t3_T=base_no_t3,
        ref_t3_placeholder_T=ref_t3_both,
        room4_889_300_T=round(room_889, 6),
        existing_left_transfers_both_T=existing_left_transfers_both,
        whole_block_budget_889_300_T=round(whole_block_room_both, 6),
        first_width_failing_300B_even_at_zero_t3_T=first_zero_fail_q,
        width_sensitivity=q_table,
        scenarios=dict(
            ref_placeholder=proj_entry(ref_t3_both, 889, "Forced unroll-2 tree placeholder (467+563 T/dir)"),
            direct3_products_only=proj_entry(direct3_prod_only, 889, "90 muls/dir, free inv/ctrl/cleanup"),
            route_R1_products_only=proj_entry(r1_prod_only, 889, "81 muls/dir (-9 vs direct3), free inv/ctrl/cleanup"),
            route_R1_with_7_reciprocals=proj_entry(r1_with_7_rec, 889, "81 muls + 7 controlled inv/dir, free ctrl/cleanup"),
            route_R2_projective_products_only=proj_entry(r2_prod_only, 889, "86 muls/dir (no d1[2:4]), free inv/ctrl/cleanup"),
            common_terms_free_products_only=proj_entry(new_only_prod, 889, "Counterfactual: 29 common muls + all inv/ctrl/cleanup FREE -> 52 new muls/dir"),
            common_terms_free_plus_verified_eta_apply_overhead=proj_entry(
                new_only_plus_eta_gate_overhead, 889,
                "52 new muls/dir + ONLY verified eta_apply_gate control/inv overhead (+474 T/dir); still free eta-cleanup"
            ),
            verified_eta_apply_floor_only=proj_entry(eta_apply_both, 889, "Verified 889 Q floor for T->a(T+eta)/d0 GIVEN free (eta, d0)"),
            verified_bilinear_bridge_floor_only=proj_entry(bilinear_bridge_both, 889, "Verified 889 Q floor for T->(aT+high(aH))/d0 GIVEN free (H, d0)"),
            verified_dual_3step_core_standalone_only=proj_entry(dual_3step_standalone_both, 889, "Verified 889 Q propagation core ONLY, free (f1,f2,f3,c0[6:8],e0[4:6],e1[2:4])"),
            dual_3step_core_fused_only=proj_entry(dual_3step_fused_core_both, 889, "Projected fused core inside high0..2 ONLY, free offsets"),
            dual_3step_fused_plus_c0_67_io=proj_entry(inplace_dual_with_c0_only_both, 889, "Fused core + c0[6:8] compute/uncompute only (still grants e0[4:6], e1[2:4] free)"),
            full_8word_dual_shear_889_ignore_Q=proj_entry(full_dual_shear_net_t3_both, 889, "Whole-block 8-word dual shear (input+prop+cleanup), ignoring +72 Q penalty"),
            full_8word_dual_shear_961_true_Q=proj_entry(full_dual_shear_net_t3_both, 961, "Whole-block 8-word dual shear at actual peak 961 Q (+6 words)"),
            unroll3_literal_delta=proj_entry(unroll3_delta_both, 889, "Literal step-by-step cascade delta (2196+2280 T/dir)"),
            unroll3_step2_free_reciprocals=proj_entry(unroll3_step2_free_rec_both, 889, "Step-by-step cascade with step-2 reciprocals & y free"),
        ),
        product_breakdown=dict(
            direct3_m18=dict(ratios=6, d1=8, d0=2, u=3, r0_3=6, r4_7=10, eta=4, mul_a=3, div_d0=1, total=43, inv=3),
            direct3_m28=dict(ratios=6, d1=8, d0=4, u=3, r0_3=6, r4_7=10, eta=4, mul_a=3, div_d0=3, total=47, inv=4),
            route_R1_m18=dict(f3=3, d1_vdm5=5, f2=3, d0_1=2, u=3, r0_3_frob=5, r4_7=10, eta=4, mul_a=3, div_d0=1, total=39, inv=3),
            route_R1_m28=dict(f3=3, d1_vdm5=5, f2=3, d0_vdm3=3, u=3, r0_3_frob=5, r4_7=10, eta=4, mul_a=3, div_d0=3, total=42, inv=4),
            route_R2_m18=dict(f3_b1=4, d1_01=3, alpha_lam_ut=4, d0t_1=4, r0_3_frob=5, r4_7=10, eta_t=4, unscale_and_apply=8, total=42, inv=3),
            route_R2_m28=dict(f3_b1=4, d1_01=3, alpha_lam_ut=4, d0t_01=6, r0_3_frob=5, r4_7=10, eta_t=4, scale_and_apply=8, total=44, inv=4),
            truly_common_with_steps_0_2_in_R1=dict(
                m18=dict(f3=3, d1=5, f2=3, d0=2, r0_1=1, total=14, inv=3),
                m28=dict(f3=3, d1=5, f2=3, d0=3, r0_1=1, total=15, inv=3, extra_shared_inv_d0_0_from_high0=1),
                genuinely_new_m18=25,
                genuinely_new_m28=27,
                genuinely_new_both=52,
            ),
            single_bilinear_form_aHT=dict(
                out_of_place_exact_rank=9,
                in_place_reversible_products=10,
                reason="Ja'Ja'-Grigoriev rank of J_8(0) pencil is 9; in-place HMR cannot pay cubic (1/a0)*high(a*H) at 0 T, forcing 3+7=10 products.",
            ),
        ),
    )


# ---------------- Main runner ----------------

def process_site(m):
    n0 = (m == 18)
    cohorts = {
        name: dict(
            rows=0,
            counters=collections.Counter(),
            direct3_sha=hashlib.sha256(),
            out_Y_sha=hashlib.sha256(),
            dual_c0_sha=hashlib.sha256(),
            eta_gate={},
            bilinear_gate={},
            dual3_gate={},
        )
        for name in ("weighted", "historical", "directed")
    }

    def run_slice(cname, pos_label, v_sub):
        c = cohorts[cname]
        lanes = len(v_sub["active"])
        c["rows"] += lanes
        c0_67, e1_23, e2_1, eta, d3_pack = verify_dual_and_bezout(v_sub, m, c["counters"])
        if d3_pack is not None:
            c["direct3_sha"].update(j.canonical_bytes(d3_pack))
        act = v_sub["active"]
        exp_Y = np.where(act[None, :], v_sub["Y"], v_sub["T"])
        c["out_Y_sha"].update(j.canonical_bytes(exp_Y))
        c["dual_c0_sha"].update(j.canonical_bytes(c0_67[:, act])) if act.any() else None

        # Gate prototype 1: eta_apply_gate (8 words + c -> 889 Q)
        arr1 = np.vstack((v_sub["a"][:2], v_sub["d0"], eta, v_sub["T"])).astype(np.uint16)
        res1 = run_gate_batch(
            f"eta_apply_m{m}",
            arr1,
            act,
            exp_Y,
            lambda sim, ctrl, r, bk: eta_apply_gate(
                sim, ctrl, r[0], r[1], r[2], r[3], r[4:6], r[6:8], n0, bk
            ),
        )
        update_gate_summary(c["eta_gate"], res1)

        # Gate prototype 2: bilinear_bridge_gate (18 words + c -> 889 Q)
        arr2 = np.vstack((v_sub["a"], v_sub["H"], v_sub["d0"], v_sub["T"])).astype(np.uint16)
        res2 = run_gate_batch(
            f"bilinear_bridge_m{m}",
            arr2,
            act,
            exp_Y,
            lambda sim, ctrl, r, bk: bilinear_bridge_gate(
                sim, ctrl, r[0:8], r[8:14], r[14], r[15], r[16:18], n0, bk
            ),
        )
        update_gate_summary(c["bilinear_gate"], res2)

        # Gate prototype 3: dual_bridge_3step_gate (15 words + c -> 889 Q)
        # Layout: f1(2), f2(2), f3(2), c0_67(2), e0_45(2), e1_23(2), e2_1(1), R=T(2)
        arr3 = np.vstack(
            (v_sub["f1"], v_sub["f2"], v_sub["f3"], c0_67, v_sub["H"][4:6], e1_23, e2_1[None, :], v_sub["T"])
        ).astype(np.uint16)
        res3 = run_gate_batch(
            f"dual_bridge_3step_m{m}",
            arr3,
            act,
            exp_Y,
            lambda sim, ctrl, r, bk: dual_bridge_3step_gate(
                sim, ctrl, r[0:2], r[2:4], r[4:6], r[6:8], r[8:10], r[10:12], r[12], r[13:15], bk
            ),
        )
        update_gate_summary(c["dual3_gate"], res3)

    def subview(v, sl):
        return {k: (arr[sl] if arr.ndim == 1 else arr[:, sl]) for k, arr in v.items()}

    for pos, v in j.batches4(m, cohort="all", size=4096):
        w = len(v["active"])
        end = pos + w
        if end <= 102400:
            run_slice("weighted", pos, v)
        else:
            # Split across exact cohort boundaries 102400 (historical) and 102414 (directed).
            for cname, lo, hi in (("weighted", 0, 102400), ("historical", 102400, 102414), ("directed", 102414, 103078)):
                s = max(pos, lo)
                e = min(end, hi)
                if s < e:
                    run_slice(cname, s, subview(v, slice(s - pos, e - pos)))

    out = {}
    for cname in ("weighted", "historical", "directed"):
        c = cohorts[cname]
        d3_hex = c["direct3_sha"].hexdigest()
        assert d3_hex == PINNED_DIRECT3[cname][str(m)], (m, cname, d3_hex)
        out[cname] = dict(
            rows=c["rows"],
            stats=dict(sorted(c["counters"].items())),
            direct3_pinned_sha=d3_hex,
            output_Y_sha=c["out_Y_sha"].hexdigest(),
            dual_c0_67_active_sha=c["dual_c0_sha"].hexdigest(),
            gate_eta_apply=c["eta_gate"],
            gate_bilinear_bridge=c["bilinear_gate"],
            gate_dual_bridge_3step=c["dual3_gate"],
        )

    assert out["weighted"]["rows"] == 102400
    assert out["historical"]["rows"] == 14
    assert out["directed"]["rows"] == 664
    exp_active = {18: (102293, 14, 185), 28: (64708, 10, 145)}[m]
    assert (
        out["weighted"]["stats"]["active"],
        out["historical"]["stats"]["active"],
        out["directed"]["stats"]["active"],
    ) == exp_active
    return out


def main():
    t0 = time.monotonic()
    assert (HERE / "REPORT.md").is_file(), "Save REPORT.md before running check.py"

    sites = {}
    fixture_shas = {}
    for m in (18, 28):
        fixture_shas[f"site{m}_sha"] = j.digest(HERE.parent / "tmp" / f"site{m}.npy")
        sites[str(m)] = process_site(m)
        w = sites[str(m)]["weighted"]
        print(
            f"VERIFIED site{m} active={w['stats']['active']}/{w['rows']} "
            f"eta_T={w['gate_eta_apply']['forward_T']} "
            f"bilinear_T={w['gate_bilinear_bridge']['forward_T']} "
            f"dual3_T={w['gate_dual_bridge_3step']['forward_T']} "
            f"peak_Q={w['gate_dual_bridge_3step']['peak_Q']} "
            f"elapsed={round(time.monotonic() - t0, 2)}s",
            flush=True,
        )

    audit = budget_audit()

    total_hmr_eta = sum(
        sites[str(m)][c]["gate_eta_apply"]["sign_lane_pairs"]
        for m in (18, 28)
        for c in ("weighted", "historical", "directed")
    )
    total_hmr_bilinear = sum(
        sites[str(m)][c]["gate_bilinear_bridge"]["sign_lane_pairs"]
        for m in (18, 28)
        for c in ("weighted", "historical", "directed")
    )
    total_hmr_dual3 = sum(
        sites[str(m)][c]["gate_dual_bridge_3step"]["sign_lane_pairs"]
        for m in (18, 28)
        for c in ("weighted", "historical", "directed")
    )
    total_hmr_all = total_hmr_eta + total_hmr_bilinear + total_hmr_dual3

    verified = dict(
        scope=(
            "Fixed DQI RS [4095,4025,71] over GF(4096) at both t=3 sites (m=18, m=28). "
            "All 102,400 weighted + 14 historical + 664 directed rows checked in order per site (206,156 rows total). "
            "Word-level verification of 7 Cross-Bezout & dual-residual identities, rank-9 single bilinear form for a*T+high(a*H), "
            "optimized right-boundary routes R1 (39/42 muls) and R2 (42/44 muls), pinned against direct3.json digests. "
            "Exact gate-level verification (values, reverse, all HMR signs, external phase, clean scratch, exact peak 889 Q) "
            "of three primitives: eta_apply_gate (342/552 T), bilinear_bridge_gate (696/906 T), and dual_bridge_3step_gate (1026/1026 T). "
            "Active control bit supplied; off-branch returns exact identity on arbitrary occupied/zero words."
        ),
        fixtures=fixture_shas,
        total_rows_per_site=103078,
        total_rows_both_sites=206156,
        exact_peak_Q=PEAK_Q,
        total_HMR_sign_lane_pairs=dict(
            eta_apply=total_hmr_eta,
            bilinear_bridge=total_hmr_bilinear,
            dual_bridge_3step=total_hmr_dual3,
            all_three_primitives=total_hmr_all,
        ),
        sites=sites,
        script_sha=j.digest(Path(__file__)),
    )

    projected = dict(
        scope=(
            "Consistent whole-budget accounting via four.project4 and four.room4 at 889 Q and widths 889..1150 Q. "
            "Strictly prices input generation, persistent state width, and reversible cleanup for every parent-to-child dual-residual chart "
            "and every right-boundary Cross-Bezout/bilinear variant. Grants remaining non-t3 nodes their baseline retree.py tariffs; no build."
        ),
        verdict="SCOPED_NEGATIVE_FOR_SUB300B_AT_889Q_WITH_THREE_VERIFIED_889Q_PRIMITIVES",
        budget_audit=audit,
        complete_Q=None,
        HMR=None,
        charged_T=None,
        new_score=None,
        net_saving=None,
        build=False,
    )

    receipt_doc = json.dumps(dict(VERIFIED=verified, PROJECTED=projected), ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    receipt_path = HERE / "receipt.json"
    receipt_path.write_text(receipt_doc, encoding="utf-8")

    handoff = dict(
        track="neon_bridge",
        input="At right boundary: active bit c, a=d3[0:8], b=q3[0:6]=d2[0:6], T=e0[6:8] (embedded in 853 live qubits, 36 clean ancillas at 889 Q). For parent-to-child dual-residual bridge: additionally f1,f2,f3 and the three band-{2m+4,2m+5} offsets (c0[6:8], e0[4:6], e1[2:4]).",
        output="In-place updated 2-word residual Y=e3[0:2] on active branch (identity Y=T off-branch), exact inverse restoring T and all scratch.",
        compatible_with=[
            "free_width_arch_04/four.py (exact pinned direct3.json digests matched across all 6 site x cohort splits)",
            "free_width_arch_03/chair/retree.py (consistent 85,962 T base and 4,898.054 T room4 budget at 889 Q)",
            "free_width_arch_03/astra_gauge/check.py & cascade.py (853 live bits + 36 ancillas = 889 Q ExactGateSim convention)",
        ],
        forward_T=dict(
            eta_apply_m18=342,
            eta_apply_m28=552,
            bilinear_bridge_m18=696,
            bilinear_bridge_m28=906,
            dual_bridge_3step_m18=1026,
            dual_bridge_3step_m28=1026,
        ),
        return_T=dict(
            eta_apply_m18=342,
            eta_apply_m28=552,
            bilinear_bridge_m18=696,
            bilinear_bridge_m28=906,
            dual_bridge_3step_m18=1026,
            dual_bridge_3step_m28=1026,
        ),
        peak_Q=dict(
            eta_apply=889,
            bilinear_bridge=889,
            dual_bridge_3step=889,
        ),
        HMR=dict(
            eta_apply_total_lanes=total_hmr_eta,
            bilinear_bridge_total_lanes=total_hmr_bilinear,
            dual_bridge_3step_total_lanes=total_hmr_dual3,
            all_primitives_total_lanes=total_hmr_all,
        ),
        scope=(
            "Cross-Bezout, dual-residual, and single-bilinear-form attack on both t=3 transfer sites (m=18, m=28) "
            "over all 206,156 fixture rows. Proves (1) absolute-index non-closure of carrying a 2-word slice of a second residue natively, "
            "(2) +1 extra persistent word (+12 Q -> 901 Q) already fails 300 B even if both t=3 transfers cost 0 T, "
            "(3) rank-9 out-of-place vs 10-product in-place gap for [z^6,z^7](a*(H+z^6*T)), "
            "(4) optimized right-boundary R1 reduces 90 -> 81 muls/dir (still 6804 T > 4898 T even with free inv/ctrl/cleanup), "
            "(5) exact quantification of 29 common muls vs 52 genuinely new muls/dir, and "
            "(6) gate-verified 889 Q floors (1788 T for eta_apply, 3204 T for bilinear_bridge, 4104 T standalone / 2724 T fused propagation core for dual_bridge_3step before input/cleanup)."
        ),
        verified=dict(
            rows_per_site=103078,
            rows_both_sites=206156,
            active_m18=dict(weighted=102293, historical=14, directed=185),
            active_m28=dict(weighted=64708, historical=10, directed=145),
            all_6_direct3_pinned_digests_matched=True,
            route_R1_products_each_dir=dict(m18=39, m28=42, sum=81, delta_vs_direct3=-9),
            route_R2_products_each_dir=dict(m18=42, m28=44, sum=86, delta_vs_direct3=-4),
            single_bilinear_rank_out_of_place=9,
            single_bilinear_products_in_place=10,
            gate_verified_peak_Q=889,
            zero_value_phase_hmr_scratch_errors=True,
            receipt_sha=j.digest(receipt_path),
        ),
        projected=dict(
            verdict=projected["verdict"],
            room4_889_300_T=audit["room4_889_300_T"],
            first_width_failing_300B_at_zero_t3=audit["first_width_failing_300B_even_at_zero_t3_T"],
            route_R1_products_only_B_889=audit["scenarios"]["route_R1_products_only"]["whole_B"],
            common_terms_free_plus_eta_overhead_B_889=audit["scenarios"]["common_terms_free_plus_verified_eta_apply_overhead"]["whole_B"],
            dual_3step_fused_plus_c0_io_B_889=audit["scenarios"]["dual_3step_fused_plus_c0_67_io"]["whole_B"],
            full_8word_dual_shear_961Q_B=audit["scenarios"]["full_8word_dual_shear_961_true_Q"]["whole_B"],
            complete_Q=None,
            new_score=None,
        ),
        missing=[
            "Reversible synthesis and uncomputation of (eta, d0) from (a, b) inside 36 clean ancillas at 889 Q below 3,110 T both directions combined",
            "Zero-ancilla reversible access/cleanup of the three band-{2m+4,2m+5} dual-residual offsets (c0[6:8], e0[4:6], e1[2:4]) without width increase",
            "Coherent control-bit generation, long-jump/gap routing, remaining unimplemented long nodes (e.g. [18,28,35]), and terminal Q->N / S3 interface",
        ],
        net_saving=None,
        build=False,
    )
    handoff_doc = json.dumps(handoff, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    handoff_path = HERE / "handoff.json"
    handoff_path.write_text(handoff_doc, encoding="utf-8")

    print(
        f"DONE neon_bridge total_HMR={total_hmr_all} "
        f"receipt_sha={j.digest(receipt_path)} handoff_sha={j.digest(handoff_path)} "
        f"elapsed={round(time.monotonic() - t0, 3)}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
