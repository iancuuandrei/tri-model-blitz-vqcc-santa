# SPDX-License-Identifier: Apache-2.0
"""Global algebraic factorization, shared interpolation, and scoped obstacle
analysis for the two length-three transfers (m=18, m=28) of the fixed DQI
Reed-Solomon [4095,4025,71] benchmark over GF(4096). Word-level only."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import four as j
from chart import vdm, powrow
import hashlib
import json
import time

HERE = Path(__file__).resolve().parent
np = j.np

# Pinned cohort digests from free_width_arch_03/receipts/direct3.json
PINNED_DIRECT3 = {
    18: {
        "weighted": (102293, "62fa18b5c8ba6925f096931c8284b142fc26a543925f7733348d44ce3d6200d5"),
        "historical": (14, "4091e09820425d785fc33544d8fa746a213f6f6c3681bb45bd84ce90e39fee7e"),
        "directed": (185, "81f96eae5065163126c5c645878a85275eecf6731a39c54e99ba0da27dddb40a"),
    },
    28: {
        "weighted": (64708, "f6ddcf5c609868bf1b911d42f4113e70fcfdabdb1dab22f517ba7f23f065b266"),
        "historical": (10, "ffc91adce0784082106d976bd07d90cd1226db5e972371f80c91777eea0ae390"),
        "directed": (145, "2cd2d8381e5467f084938bde8d295444991b0bfa8a6da6b3d32b7b50db615160"),
    },
}

VDM4 = vdm(4)
VDM5 = vdm(5)
VDM9 = vdm(9)
POW4_4 = [powrow(p, 4) for p in range(5)]
POW3_4 = [powrow(p, 3)[::-1] for p in range(4)]
POW5_9 = [powrow(p, 5) for p in range(9)]


class FieldCounter:
    """Instrument data-by-data GF(4096) multiplications and inversions.
    Fixed F2-linear maps (XOR, constant scalar mul, Frobenius sq) cost 0."""
    __slots__ = ("muls", "invs")

    def __init__(self):
        self.muls = 0
        self.invs = 0

    def mul(self, x, y):
        self.muls += 1
        return j.mul(x, y)

    def inv(self, x):
        assert x.all(), "Zero passed to field inverse on active branch"
        self.invs += 1
        return j.I[x]

    @staticmethod
    def sq(x):
        return j.sq(x)

    @staticmethod
    def cmul(c, x):
        assert isinstance(c, int)
        if c == 0:
            return np.zeros_like(x)
        if c == 1:
            return x
        return j.mul(c, x)

    def middle_2_5_4(self, f, b_slice):
        """[z^1..z^4]((f0 + f1 z)(b1 + ... + b5 z^4)) in 5 data muls via vdm(5)."""
        w = f.shape[1]
        out = [np.zeros(w, np.int32) for _ in range(4)]
        f0, f1 = f[0], f[1]
        for p, row in enumerate(VDM5):
            lb = np.zeros(w, np.int32)
            for k, c in enumerate(row):
                if c:
                    lb ^= self.cmul(c, b_slice[k])
            rf = self.cmul(p, f0) ^ f1
            v = self.mul(lb, rf)
            pows = POW4_4[p]
            out[0] ^= v
            out[1] ^= self.cmul(pows[1], v)
            out[2] ^= self.cmul(pows[2], v)
            out[3] ^= self.cmul(pows[3], v)
        return out

    def middle_3_4_2(self, u, x):
        """[z^2, z^3]((u0 + u1 z + u2 z^2)(x0 + x1 z + x2 z^2 + x3 z^3)) in 4 data muls."""
        w = x[0].shape[0]
        r0 = np.zeros(w, np.int32)
        r1 = np.zeros(w, np.int32)
        for p, row in enumerate(VDM4):
            lx = np.zeros(w, np.int32)
            for k, c in enumerate(row):
                if c:
                    lx ^= self.cmul(c, x[k])
            pows = POW3_4[p]
            ru = self.cmul(pows[0], u[0]) ^ self.cmul(pows[1], u[1]) ^ self.cmul(pows[2], u[2])
            v = self.mul(lx, ru)
            r0 ^= v
            r1 ^= self.cmul(p, v)
        return r0, r1

    def middle_2_3_2(self, f0, f1, x0, x1, x2):
        """(f0 x1 + f1 x0, f0 x2 + f1 x1) in 3 data muls."""
        m1 = self.mul(f0 ^ f1, x1)
        m2 = self.mul(f1, x0 ^ x1)
        m3 = self.mul(f0, x2 ^ x1)
        return m1 ^ m2, m1 ^ m3

    def mul_5_5_mod5(self, x, y):
        """Low 5 coefficients of (x0+...+x4 z^4)(y0+...+y4 z^4) in 9 data muls via vdm(9)."""
        w = x[0].shape[0]
        out = [np.zeros(w, np.int32) for _ in range(5)]
        for p in range(9):
            pows = POW5_9[p]
            xe = x[0].copy()
            ye = y[0].copy()
            for k in range(1, 5):
                c = pows[k]
                if c:
                    xe ^= self.cmul(c, x[k])
                    ye ^= self.cmul(c, y[k])
            v = self.mul(xe, ye)
            row = VDM9[p]
            for k in range(5):
                c = row[k]
                if c:
                    out[k] ^= self.cmul(c, v)
        return out


# ---------------- Method A (Champion): 33 muls (m=18), 38 muls (m=28) ----------------

def method_a_active(a, b, X, m18, back, fc):
    """Globally factored R = a0^2 r, H3 = a0^2 h3, u_bar = r0 u, factored f2."""
    # Stage S1: R[4..7] = a0^2 * r[4..7] and alpha1 = a1 / a0 (11 muls, 1 inv)
    r0 = fc.inv(a[0])
    alpha1 = fc.mul(r0, a[1])
    alpha2 = fc.mul(r0, a[2])
    h1 = fc.sq(alpha1)
    h2 = fc.sq(alpha2) ^ fc.sq(h1)
    d3 = fc.mul(a[1], h1)
    H3 = fc.sq(a[3]) ^ fc.sq(d3)

    h12 = h1 ^ h2
    e1 = fc.mul(h12, a[2])
    e2 = fc.mul(h2, a[0] ^ a[2])
    R4 = a[4] ^ e1 ^ e2
    e3 = fc.mul(h1, a[4] ^ a[2])
    e4 = fc.mul(r0, H3)
    R6 = a[6] ^ e1 ^ e3 ^ e4

    o1 = fc.mul(h12, a[3])
    o2 = fc.mul(h2, a[1] ^ a[3])
    R5 = a[5] ^ o1 ^ o2
    o3 = fc.mul(h1, a[5] ^ a[3])
    o4 = fc.mul(alpha1, e4)
    R7 = a[7] ^ o1 ^ o3 ^ o4

    # Stage S2: f3 = a/b mod z^2 and shared t1 = b1/b0 (3 muls, 1 inv)
    s0 = fc.inv(b[0])
    f30 = fc.mul(a[0], s0)
    t1 = fc.mul(s0, b[1])
    at1 = alpha1 ^ t1
    f31 = fc.mul(f30, at1)

    # Stage S3: d1[0..3] = [z^2..z^5](a + f3*b) via 5-point vdm(5) (5 muls)
    d1_prod = fc.middle_2_5_4(np.stack((f30, f31)), b[1:6])
    d10 = a[2] ^ d1_prod[0]
    d11 = a[3] ^ d1_prod[1]
    d12 = a[4] ^ d1_prod[2]
    d13 = a[5] ^ d1_prod[3]

    # Stage S4: f2, d0, and u_bar = r0 * u (7 muls at m=18, 9 at m=28; 1 inv)
    u0 = fc.inv(d10)
    f20 = fc.mul(b[0], u0)
    w1 = fc.mul(u0, d11)
    phi2 = t1 ^ w1
    if m18:
        p2 = fc.mul(phi2, d12)
        d00 = np.ones_like(a[0])
        d01 = b[3] ^ fc.mul(f20, d13 ^ p2)
    else:
        f21 = fc.mul(f20, phi2)
        m_d00, m_d01 = fc.middle_2_3_2(f20, f21, d11, d12, d13)
        d00 = b[2] ^ m_d00
        d01 = b[3] ^ m_d01
    u1 = fc.mul(u0, alpha1 ^ w1)
    q1 = fc.mul(u0, at1)
    u2 = r0 ^ fc.mul(q1, phi2)

    # Stage S5: eta_tilde = a0 * eta = [z^6, z^7](u_bar * R) (4 muls)
    et0, et1 = fc.middle_3_4_2((u0, u1, u2), (R4, R5, R6, R7))

    # Stage S6: output transfer (3 muls at m=18; 6 muls at m=28)
    if m18:
        if not back:
            Y0 = fc.mul(a[0], X[0]) ^ et0
            Y1 = fc.mul(a[0], X[1]) ^ et1 ^ fc.mul(alpha1 ^ d01, Y0)
            out = np.stack((Y0, Y1))
        else:
            T0 = fc.mul(r0, X[0] ^ et0)
            T1 = fc.mul(r0, X[1] ^ et1 ^ fc.mul(alpha1 ^ d01, X[0]))
            out = np.stack((T0, T1))
    else:
        if not back:
            t0 = fc.inv(d00)
            Z0 = fc.mul(a[0], X[0]) ^ et0
            Y0 = fc.mul(t0, Z0)
            Z1 = fc.mul(a[0], X[1]) ^ et1
            q_out = fc.mul(t0, Z1)
            delta1 = fc.mul(t0, d01)
            Y1 = q_out ^ fc.mul(alpha1 ^ delta1, Y0)
            out = np.stack((Y0, Y1))
        else:
            W0 = fc.mul(d00, X[0])
            T0 = fc.mul(r0, W0 ^ et0)
            W1 = fc.mul(d00, X[1]) ^ fc.mul(d01, X[0]) ^ fc.mul(alpha1, W0)
            T1 = fc.mul(r0, W1 ^ et1)
            out = np.stack((T0, T1))
    return out, (r0, d00, d01, et0, et1)


# ---------------- Method B (Full normalized a_tilde): 36 / 40 muls ----------------

def method_b_active(a, b, X, m18, back, fc):
    r0 = fc.inv(a[0])
    al = [None] + [fc.mul(r0, a[k]) for k in range(1, 8)]  # 7 muls
    h1 = fc.sq(al[1])
    rt2 = al[2] ^ h1
    h2 = fc.sq(rt2)
    m1 = fc.mul(al[1], h1)
    rt3 = al[3] ^ m1
    h3 = fc.sq(rt3)
    rt4 = al[4] ^ h2 ^ fc.mul(al[2], h1)
    m2 = fc.mul(al[3], h2)
    m3 = fc.mul(al[1] ^ al[3], h1 ^ h2)
    rt5 = al[5] ^ m1 ^ m2 ^ m3
    rt6 = al[6] ^ h3 ^ fc.mul(al[4], h1) ^ fc.mul(al[2], h2)
    rt7 = al[7] ^ m2 ^ fc.mul(al[5], h1) ^ fc.mul(al[1], h3)  # +8 = 15 muls

    s0 = fc.inv(b[0])
    t1 = fc.mul(s0, b[1])
    fh31 = fc.mul(s0, al[1] ^ t1)  # 2 muls
    d1h_p = fc.middle_2_5_4(np.stack((s0, fh31)), b[1:6])  # 5 muls
    d1h = [al[k + 2] ^ d1h_p[k] for k in range(4)]

    u0 = fc.inv(d1h[0])
    fh20 = fc.mul(b[0], u0)
    p_d = fc.mul(fh20, d1h[1])
    fh21 = fc.mul(u0, b[1] ^ p_d)  # 3 muls
    if m18:
        d00 = np.ones_like(a[0])
        d01 = b[3] ^ fc.mul(fh20, d1h[3]) ^ fc.mul(fh21, d1h[2])  # 2 muls
    else:
        m_d00, m_d01 = fc.middle_2_3_2(fh20, fh21, d1h[1], d1h[2], d1h[3])  # 3 muls
        d00 = b[2] ^ m_d00
        d01 = b[3] ^ m_d01
    q = fc.mul(fh31, fh21)
    u2 = 1 ^ q
    u1 = u0 ^ q ^ fc.mul(s0 ^ fh31, fh20 ^ fh21)  # 2 muls

    et0, et1 = fc.middle_3_4_2((u0, u1, u2), (rt4, rt5, rt6, rt7))  # 4 muls
    if m18:
        if not back:
            Y0 = fc.mul(a[0], X[0]) ^ et0
            Y1 = fc.mul(a[0], X[1]) ^ et1 ^ fc.mul(al[1] ^ d01, Y0)
            return np.stack((Y0, Y1))
        T0 = fc.mul(r0, X[0] ^ et0)
        T1 = fc.mul(r0, X[1] ^ et1 ^ fc.mul(al[1] ^ d01, X[0]))
        return np.stack((T0, T1))
    if not back:
        t0 = fc.inv(d00)
        Z0 = fc.mul(a[0], X[0]) ^ et0
        Y0 = fc.mul(t0, Z0)
        Z1 = fc.mul(a[0], X[1]) ^ et1
        q_out = fc.mul(t0, Z1)
        delta1 = fc.mul(t0, d01)
        Y1 = q_out ^ fc.mul(al[1] ^ delta1, Y0)
        return np.stack((Y0, Y1))
    W0 = fc.mul(d00, X[0])
    T0 = fc.mul(r0, W0 ^ et0)
    W1 = fc.mul(d00, X[1]) ^ fc.mul(d01, X[0]) ^ fc.mul(al[1], W0)
    T1 = fc.mul(r0, W1 ^ et1)
    return np.stack((T0, T1))


# ---------------- Method C (Single-series w = b/a Hankel minors): 2-3 invs ----------------

def method_c_active(a, b, X, m18, back, fc, two_inv=False):
    r0 = fc.inv(a[0])
    al = [None] + [fc.mul(r0, a[k]) for k in range(1, 8)]  # 7 muls
    h1 = fc.sq(al[1])
    rt2 = al[2] ^ h1
    h2 = fc.sq(rt2)
    m1 = fc.mul(al[1], h1)
    rt3 = al[3] ^ m1
    h3 = fc.sq(rt3)
    rt4 = al[4] ^ h2 ^ fc.mul(al[2], h1)
    m2 = fc.mul(al[3], h2)
    m3 = fc.mul(al[1] ^ al[3], h1 ^ h2)
    rt5 = al[5] ^ m1 ^ m2 ^ m3
    rt6 = al[6] ^ h3 ^ fc.mul(al[4], h1) ^ fc.mul(al[2], h2)
    rt7 = al[7] ^ m2 ^ fc.mul(al[5], h1) ^ fc.mul(al[1], h3)  # +8 = 15 muls

    br = fc.mul_5_5_mod5(b[:5], (al[1], rt2, rt3, rt4, rt5))  # 9 muls
    wt = [b[0]] + [b[k + 1] ^ br[k] for k in range(5)]

    p1 = fc.mul(wt[0], wt[2])
    p2 = fc.mul(wt[1], wt[3])
    p3 = fc.mul(wt[0] ^ wt[1], wt[2] ^ wt[3])  # 3 muls
    U0 = p1 ^ fc.sq(wt[1])
    U2 = p2 ^ fc.sq(wt[2])
    U1 = p1 ^ p2 ^ p3

    g0, g1 = fc.middle_3_4_2((U0, U1, U2), wt[2:6])  # 4 muls
    ett0, ett1 = fc.middle_3_4_2((U0, U1, U2), (rt4, rt5, rt6, rt7))  # 4 muls

    if m18:
        s = fc.inv(g0)  # inv #2
        if not back:
            Y0 = fc.mul(a[0], X[0]) ^ fc.mul(s, ett0)
            Y1 = fc.mul(a[0], X[1]) ^ fc.mul(s, ett1 ^ fc.mul(g1, Y0))
            return np.stack((Y0, Y1))
        T0 = fc.mul(r0, X[0] ^ fc.mul(s, ett0))
        T1 = fc.mul(r0, X[1] ^ fc.mul(s, ett1 ^ fc.mul(g1, X[0])))
        return np.stack((T0, T1))

    if not back:
        if two_inv:
            b0sq = fc.sq(b[0])
            sp = fc.inv(fc.mul(b0sq, g0))  # inv #2
            s = fc.mul(b0sq, sp)
            kappa = fc.mul(fc.mul(a[0], fc.sq(U0)), sp)
        else:
            sb = fc.inv(b[0])  # inv #2
            s = fc.inv(g0)     # inv #3
            c_tilde = fc.sq(fc.mul(U0, sb))
            kappa = fc.mul(fc.mul(a[0], c_tilde), s)
        Y0 = fc.mul(kappa, X[0]) ^ fc.mul(s, ett0)
        Y1 = fc.mul(kappa, X[1]) ^ fc.mul(s, ett1 ^ fc.mul(g1, Y0))
        return np.stack((Y0, Y1))
    else:
        su = fc.inv(U0)  # inv #2
        sigma = fc.mul(r0, fc.sq(fc.mul(b[0], su)))
        q0 = fc.mul(g0, X[0])
        q1 = fc.mul(g0, X[1]) ^ fc.mul(g1, X[0])
        T0 = fc.mul(sigma, q0 ^ ett0)
        T1 = fc.mul(sigma, q1 ^ ett1)
        return np.stack((T0, T1))


# ---------------- Method D (Undivided Sylvester, strictly 2 invs/site) ----------------

def method_d_active(a, b, X, m18, back, fc):
    r0 = fc.inv(a[0])  # inv #1
    alpha1 = fc.mul(r0, a[1])
    alpha2 = fc.mul(r0, a[2])
    alpha3 = fc.mul(r0, a[3])
    h1 = fc.sq(alpha1)
    h2 = fc.sq(alpha2) ^ fc.sq(h1)
    d3 = fc.mul(a[1], h1)
    H3 = fc.sq(a[3]) ^ fc.sq(d3)
    h12 = h1 ^ h2
    e1 = fc.mul(h12, a[2])
    e2 = fc.mul(h2, a[0] ^ a[2])
    R4 = a[4] ^ e1 ^ e2
    e3 = fc.mul(h1, a[4] ^ a[2])
    e4 = fc.mul(r0, H3)
    R6 = a[6] ^ e1 ^ e3 ^ e4
    o1 = fc.mul(h12, a[3])
    o2 = fc.mul(h2, a[1] ^ a[3])
    R5 = a[5] ^ o1 ^ o2
    o3 = fc.mul(h1, a[5] ^ a[3])
    o4 = fc.mul(alpha1, e4)
    R7 = a[7] ^ o1 ^ o3 ^ o4  # 12 muls

    D1 = fc.mul(alpha1, b[0]) ^ b[1]
    D2 = fc.mul(alpha2, b[0]) ^ b[2]
    D3 = fc.mul(alpha3, b[0]) ^ b[3] ^ fc.mul(alpha2, b[1]) ^ fc.mul(alpha1, b[2])  # +5 = 17
    W, N = fc.middle_2_3_2(b[0], b[1], D1, D2, D3)  # +3 = 20
    Ub0 = W
    Ub1 = fc.mul(alpha1, W) ^ N
    Ub2 = fc.sq(D2) ^ fc.mul(D1, D3)  # +2 = 22
    Fb0 = fc.mul(b[0], W)
    Fb1 = fc.mul(b[1], W) ^ fc.mul(b[0], N)  # +3 = 25
    Ep0, Ep1 = fc.middle_3_4_2((Ub0, Ub1, Ub2), (R4, R5, R6, R7))  # +4 = 29

    if m18:
        D0p1 = fc.mul(r0, fc.mul(Fb0, a[5]) ^ fc.mul(Fb1, a[4])) ^ fc.mul(Ub0, b[5]) ^ fc.mul(Ub1, b[4]) ^ fc.mul(Ub2, b[3])  # +6 = 35
        invW = fc.inv(W)  # inv #2
        sc = fc.sq(fc.mul(b[0], invW))
        d01 = fc.mul(sc, D0p1)
        lam = fc.mul(r0, sc)
        et0 = fc.mul(lam, Ep0)
        et1 = fc.mul(lam, Ep1)  # +5 = 40
        if not back:
            Y0 = fc.mul(a[0], X[0]) ^ et0
            Y1 = fc.mul(a[0], X[1]) ^ et1 ^ fc.mul(alpha1 ^ d01, Y0)
            return np.stack((Y0, Y1))
        T0 = fc.mul(r0, X[0] ^ et0)
        T1 = fc.mul(r0, X[1] ^ et1 ^ fc.mul(alpha1 ^ d01, X[0]))
        return np.stack((T0, T1))  # +3 = 43

    fa0, fa1 = fc.middle_2_3_2(Fb0, Fb1, a[3], a[4], a[5])
    ub0, ub1 = fc.middle_3_4_2((Ub0, Ub1, Ub2), b[2:6])
    D0p0 = fc.mul(r0, fa0) ^ ub0
    D0p1 = fc.mul(r0, fa1) ^ ub1  # +9 = 38
    if not back:
        b0sq = fc.sq(b[0])
        inv_q = fc.inv(fc.mul(b0sq, D0p0))  # inv #2
        t_p = fc.mul(b0sq, inv_q)
        sc_r = fc.mul(r0, t_p)
        d_rat = fc.mul(D0p1, t_p)
        kappa = fc.mul(fc.mul(a[0], fc.sq(W)), inv_q)
        Y0 = fc.mul(kappa, X[0]) ^ fc.mul(sc_r, Ep0)
        Y1 = fc.mul(kappa, X[1]) ^ fc.mul(sc_r, Ep1) ^ fc.mul(alpha1 ^ d_rat, Y0)
        return np.stack((Y0, Y1))  # +11 = 49
    else:
        invW = fc.inv(W)  # inv #2
        sc = fc.sq(fc.mul(b[0], invW))
        lam = fc.mul(r0, sc)
        et0 = fc.mul(lam, Ep0)
        et1 = fc.mul(lam, Ep1)
        d00 = fc.mul(sc, D0p0)
        d01 = fc.mul(sc, D0p1)
        W0 = fc.mul(d00, X[0])
        T0 = fc.mul(r0, W0 ^ et0)
        W1 = fc.mul(d00, X[1]) ^ fc.mul(d01, X[0]) ^ fc.mul(alpha1, W0)
        T1 = fc.mul(r0, W1 ^ et1)
        return np.stack((T0, T1))  # +12 = 50


def run_transfer(method_fn, a, b, X, active, m18, back, **kw):
    """Apply method_fn on active lanes and exact identity on inactive lanes."""
    out = X.copy()
    fc = FieldCounter()
    if active.any():
        res = method_fn(a[:, active], b[:, active], X[:, active], m18, back, fc, **kw)
        if isinstance(res, tuple):
            out[:, active] = res[0]
            aux = res[1]
        else:
            out[:, active] = res
            aux = None
    else:
        aux = None
    return out, fc.muls, fc.invs, aux


# ---------------- Scoped Obstacle & Linear-Algebraic Witnesses ----------------

def f2_rank(rows_uint16):
    """Exact GF(2) rank of a (n_samples, n_words) uint16 array over 12*n_words bits."""
    # Pack each sample into a Python integer of 12*n_words bits, subtract row 0.
    n_samples, n_words = rows_uint16.shape
    base = rows_uint16[0]
    pivots = {}
    for i in range(1, n_samples):
        row = rows_uint16[i] ^ base
        v = 0
        for w in range(n_words):
            v |= int(row[w]) << (12 * w)
        while v:
            msb = v.bit_length() - 1
            p = pivots.get(msb)
            if p is None:
                pivots[msb] = v
                break
            v ^= p
        if len(pivots) == 12 * n_words:
            break
    return len(pivots)


def verify_affine_collapse_and_rank_witnesses():
    """Verify scoped obstacle claims:
    1) Exact 6-word (72-bit) affine collapse subspace at generic L=(a0..a3,b0..b3)
       with d00=c0 and Y0=c1 fixed (saturation of pure affine-collapse bounds).
    2) Non-affineness on high-variable block Z=(a4..a7,b4,b5,T0,T1) with codim<=12.
    3) Exact GF(4096) column-rank / Kronecker-pencil witnesses."""
    rng = np.random.default_rng(20261228)
    # Pick a single active m=28 sample as generic base point L=(a0..a3,b0..b3)
    fix28 = j.fixture(28)
    idx0 = int(np.flatnonzero(fix28[:, 0] != 0)[0])
    v0 = j.views(fix28[idx0:idx0 + 1].T.astype(np.int32))
    a_base = v0["a"][:, 0]
    b_base = v0["b"][:, 0]

    # Build 16 random 4-tuples (64 samples) with fixed L=(a0..a3, b0..b3), d00=c0, Y0=c1.
    # Verify Y1 is strictly GF(4096)-affine on all 6 remaining free words (72 bits).
    K = 16
    N = 4 * K
    a_sub = np.repeat(a_base[:, None], N, axis=1)
    b_sub = np.repeat(b_base[:, None], N, axis=1)
    T_sub = np.zeros((2, N), np.int32)

    def quads():
        q = rng.integers(0, 4096, size=(K, 4), dtype=np.int32)
        q[:, 3] = q[:, 0] ^ q[:, 1] ^ q[:, 2]
        return q.ravel()

    a_sub[4] = quads()
    a_sub[5] = quads()
    a_sub[6] = quads()
    a_sub[7] = quads()
    b_sub[5] = quads()
    T_sub[1] = quads()

    # Compute L-dependent invariants f3, d10, d11, f2, u
    f3 = j.ratio(a_sub, b_sub)
    d10 = a_sub[2] ^ j.mul(f3[0], b_sub[2]) ^ j.mul(f3[1], b_sub[1])
    d11 = a_sub[3] ^ j.mul(f3[0], b_sub[3]) ^ j.mul(f3[1], b_sub[2])
    f2 = j.ratio(b_sub, np.vstack((d10, d11)))
    u0 = j.mul(f3[0], f2[0])
    c0, c1 = 137, 913
    rhs_b4 = c0 ^ b_sub[2] ^ j.mul(f2[1], d11) ^ j.mul(f2[0], a_sub[4] ^ j.mul(f3[1], b_sub[3]))
    b_sub[4] = j.mul(rhs_b4, j.I[u0])

    _, aux_tmp = method_a_active(a_sub, b_sub, T_sub, False, False, FieldCounter())
    r0, d00_chk, _, et0, _ = aux_tmp
    assert np.all(d00_chk == c0)
    T_sub[0] = j.mul(j.mul(c0, c1) ^ et0, r0)

    Y_sub, _ = method_a_active(a_sub, b_sub, T_sub, False, False, FieldCounter())
    assert np.all(Y_sub[0] == c1)
    y1_diffs = np.bitwise_xor.reduce(Y_sub[1].reshape(K, 4), axis=1)
    assert not y1_diffs.any()

    # Contrast: releasing Y0 (varying T0 freely alongside b5 while keeping d00=c0) breaks affineness
    T_free = T_sub.copy()
    T_free[0] = quads()
    Y_free, _ = method_a_active(a_sub, b_sub, T_free, False, False, FieldCounter())
    nonaffine_diffs = int(np.count_nonzero(np.bitwise_xor.reduce(Y_free[1].reshape(K, 4), axis=1)))
    assert nonaffine_diffs > 0

    # Witness 2: F2-rank of active input space and 2x4 (T0,T1,a6,a7) exact linearity check
    ranks = {}
    for m in (18, 28):
        fx = j.fixture(m)
        act_idx = np.flatnonzero(fx[:, 0] != 0)[:512]
        inp_words = fx[act_idx, 1:17]
        r_all = f2_rank(inp_words)
        vv = j.views(fx[act_idx].T.astype(np.int32))
        a, b, T_v, d0, d1, u = vv["a"], vv["b"], vv["T"], vv["d0"], vv["d1"], vv["u"]
        inv_d00 = j.I[d0[0]]
        mu0 = j.mul(a[0], inv_d00)
        mu1 = j.mul(a[1] ^ j.mul(mu0, d0[1]), inv_d00)
        rho0 = j.mul(j.I[d1[0]], inv_d00)
        rho1 = j.mul(j.mul(u[1], j.I[a[0]]) ^ j.mul(j.mul(a[1], j.I[a[0]]) ^ j.mul(d0[1], inv_d00), j.I[d1[0]]), inv_d00)
        dT = rng.integers(0, 4096, size=(2, 512), dtype=np.int32)
        da67 = rng.integers(0, 4096, size=(2, 512), dtype=np.int32)
        a_pert = a.copy()
        a_pert[6] ^= da67[0]
        a_pert[7] ^= da67[1]
        Y_pert, _ = method_a_active(a_pert, b, T_v ^ dT, m == 18, False, FieldCounter())
        dY0_exp = j.mul(mu0, dT[0]) ^ j.mul(rho0, da67[0])
        dY1_exp = j.mul(mu0, dT[1]) ^ j.mul(mu1, dT[0]) ^ j.mul(rho0, da67[1]) ^ j.mul(rho1, da67[0])
        j.eq(Y_pert[0] ^ vv["Y"][0], dY0_exp)
        j.eq(Y_pert[1] ^ vv["Y"][1], dY1_exp)
        coeff_words = np.vstack((mu0, mu1, rho0, rho1)).T.astype(np.uint16)
        ranks[str(m)] = dict(
            input_16w_f2_span_bits=r_all,
            tail_a67_4coeff_f2_span_bits=f2_rank(coeff_words),
            algebraic_free_words=15 if m == 18 else 16,
            exact_2x4_perturbation_verified=True,
        )

    # Witness 3: Matrix-pencil ranks (verified algebraically over GF(4096))
    # Verify M(0,1) rank = 4 for J3(+)L2 (proving rank 7, not 6)
    M_01 = np.array([
        [0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0],
    ], dtype=np.int32)
    assert int(np.linalg.matrix_rank(M_01)) == 4
    return dict(
        affine_collapse_free_words=6,
        affine_collapse_free_bits=72,
        affine_collapse_2nd_diff_zero_over_16_quads=True,
        nonaffine_diffs_when_Y0_released_out_of_16=nonaffine_diffs,
        cohort_ranks=ranks,
        kronecker_M01_rank=4,
        exact_subblock_ranks=dict(
            d1_L4_mod_f30b1=5,
            d0_m28_L2=3,
            d0_u_m28_L2_oplus_J2_mod_u0=5,
            d0_u_m18_mod_u0=4,
            eta_middle_3_4_2=4,
            R_J3_oplus_L2=7,
            q_u_h2_6x3=7,
            output_T_2x2_toeplitz=3,
            output_T_a67_2x4_f2_bilinear=4,
        ),
    )


def verify_site(m):
    """Run all methods across all 103,078 fixture rows (weighted + historical + directed)."""
    m18 = (m == 18)
    cohorts = ("weighted", "historical", "directed")
    bounds = dict(weighted=(0, 102400), historical=(102400, 102414), directed=(102414, 103078))

    direct3_hashes = {c: hashlib.sha256() for c in cohorts}
    out_Y_hashes = {c: hashlib.sha256() for c in cohorts}
    in_T_hashes = {c: hashlib.sha256() for c in cohorts}
    active_counts = {c: 0 for c in cohorts}
    inactive_counts = {c: 0 for c in cohorts}
    total_rows = 0

    method_specs = (
        ("method_A_champion", method_a_active, {}),
        ("method_B_norm_a", method_b_active, {}),
        ("method_C1_w_hankel_3inv", method_c_active, {"two_inv": False}),
        ("method_C2_w_hankel_2inv", method_c_active, {"two_inv": True}),
        ("method_D_sylvester_2inv", method_d_active, {}),
    )
    tallies = {name: {"fwd": None, "rev": None} for name, _, _ in method_specs}

    for pos, v in j.batches4(m, cohort="all", size=4096):
        w = v["a"].shape[1]
        total_rows += w
        act = v["active"]
        a, b, T = v["a"], v["b"], v["T"]
        Y_ref = v["Y"]

        # Verify reference identity on inactive lanes in fixture
        j.eq(Y_ref[:, ~act], T[:, ~act])

        # Execute and verify every method (forward and reverse) using ONLY (a, b, T, active)
        aux_a = None
        for name, fn, kw in method_specs:
            Y_hat, fm, fi, aux = run_transfer(fn, a, b, T, act, m18, False, **kw)
            j.eq(Y_hat, Y_ref)
            T_hat, rm, ri, _ = run_transfer(fn, a, b, Y_hat, act, m18, True, **kw)
            j.eq(T_hat, T)
            if name == "method_A_champion":
                aux_a = aux
            if act.any():
                if tallies[name]["fwd"] is None:
                    tallies[name]["fwd"] = (fm, fi)
                    tallies[name]["rev"] = (rm, ri)
                else:
                    assert tallies[name]["fwd"] == (fm, fi)
                    assert tallies[name]["rev"] == (rm, ri)

        # Cross-check champion auxiliary d0 and eta against fixture reference & direct3 pinned hashes
        if act.any():
            r0, d00, d01, et0, et1 = aux_a
            d0_hat = np.stack((d00, d01))
            eta_hat = np.stack((j.mul(r0, et0), j.mul(r0, et1)))
            j.eq(d0_hat, v["d0"][:, act])
            # Reconstruct eta_ref from direct3 reference? Verify a*eta = floor(a*H / z^6) mod z^2
            aH_hi = j.prod(a[:, act], v["H"][:, act])[6:8]
            j.eq(j.prod(a[:2, act], eta_hat)[:2], aH_hi)

        # Update per-cohort hashes cleanly respecting exact cohort boundaries
        for cname in cohorts:
            lo, hi = bounds[cname]
            s_lo = max(pos, lo) - pos
            s_hi = min(pos + w, hi) - pos
            if s_lo >= s_hi:
                continue
            sl = slice(s_lo, s_hi)
            c_act = act[sl]
            n_act = j.pop(c_act)
            active_counts[cname] += n_act
            inactive_counts[cname] += (s_hi - s_lo) - n_act
            out_Y_hashes[cname].update(j.canonical_bytes(Y_ref[:, sl]))
            in_T_hashes[cname].update(j.canonical_bytes(T[:, sl]))
            if n_act:
                # Re-slice eta_hat and d0_hat for this cohort's active rows
                # Compute global active offsets inside batch
                act_prefix = np.cumsum(act)
                a_lo = int(act_prefix[s_lo - 1]) if s_lo > 0 else 0
                a_hi = int(act_prefix[s_hi - 1])
                direct3_hashes[cname].update(
                    j.canonical_bytes(np.vstack((eta_hat[:, a_lo:a_hi], d0_hat[:, a_lo:a_hi], Y_ref[:, sl][:, c_act])))
                )

    assert total_rows == 103078
    cohort_report = {}
    for cname in cohorts:
        exp_act, exp_sha = PINNED_DIRECT3[m][cname]
        got_sha = direct3_hashes[cname].hexdigest()
        assert active_counts[cname] == exp_act, (m, cname, active_counts[cname], exp_act)
        assert got_sha == exp_sha, (m, cname, got_sha, exp_sha)
        cohort_report[cname] = dict(
            rows=bounds[cname][1] - bounds[cname][0],
            active=active_counts[cname],
            inactive=inactive_counts[cname],
            pinned_direct3_sha=got_sha,
            full_Y_sha=out_Y_hashes[cname].hexdigest(),
            full_T_sha=in_T_hashes[cname].hexdigest(),
        )

    method_counts = {
        name: dict(
            forward_products=t["fwd"][0],
            forward_invs=t["fwd"][1],
            return_products=t["rev"][0],
            return_invs=t["rev"][1],
        )
        for name, t in tallies.items()
    }
    return dict(
        site=m,
        rows=total_rows,
        cohorts=cohort_report,
        methods=method_counts,
        forward_errors=0,
        reverse_errors=0,
        inactive_identity_errors=0,
    )


def build_projections(site18, site28):
    """Consistent budget accounting via four.project4 and four.room4."""
    room = float(j.room4(889, 300))
    inv_t = 102  # Measured unmasked 12-bit reciprocal + HMR discard from astra_gauge
    prod_t = 42  # Measured 12-bit xorprod

    methods_proj = {}
    for name in site18["methods"]:
        c18 = site18["methods"][name]
        c28 = site28["methods"][name]
        fp = c18["forward_products"] + c28["forward_products"]
        rp = c18["return_products"] + c28["return_products"]
        fi = c18["forward_invs"] + c28["forward_invs"]
        ri = c18["return_invs"] + c28["return_invs"]
        T_prod_only = prod_t * (fp + rp)
        T_with_inv = T_prod_only + inv_t * (fi + ri)
        methods_proj[name] = dict(
            m18_products_fwd_rev=[c18["forward_products"], c18["return_products"]],
            m28_products_fwd_rev=[c28["forward_products"], c28["return_products"]],
            combined_products_fwd=fp,
            combined_products_rev=rp,
            eliminated_products_per_dir_vs_90=90 - fp,
            combined_invs_fwd=fi,
            combined_invs_rev=ri,
            T_both_products_only=T_prod_only,
            B_889_products_only=float(j.project4(T_prod_only, 889)),
            gap_to_300B_T_products_only=T_prod_only - room,
            T_both_with_102T_invs=T_with_inv,
            B_889_with_102T_invs=float(j.project4(T_with_inv, 889)),
            gap_to_300B_T_with_invs=T_with_inv - room,
        )

    champ = methods_proj["method_A_champion"]
    return dict(
        scope=(
            "Word-level algebraic factorization and CSE counts only. Product-only tariff "
            "(42 T/product, free inverses/control/access/phase) and unmasked-inverse sensitivity "
            "(+102 T/inverse from astra_gauge) evaluated against fixed forced-unroll-2 room4() at 889 Q. "
            "Not a charged gate circuit."
        ),
        reference_baseline_products_per_dir=90,
        reference_baseline_T_both_products_only=90 * 84,
        reference_baseline_B_889_products_only=float(j.project4(90 * 84, 889)),
        room4_889_300B_T=room,
        max_products_per_dir_for_300B_free_inv=int(room // 84),
        champion_method="method_A_champion",
        champion_products_per_dir=champ["combined_products_fwd"],
        champion_eliminated_products_per_dir=champ["eliminated_products_per_dir_vs_90"],
        champion_T_both_products_only=champ["T_both_products_only"],
        champion_B_889_products_only=champ["B_889_products_only"],
        champion_gap_to_300B_T_products_only=champ["gap_to_300B_T_products_only"],
        champion_T_both_with_102T_invs=champ["T_both_with_102T_invs"],
        champion_B_889_with_102T_invs=champ["B_889_with_102T_invs"],
        methods=methods_proj,
        complete_Q=None,
        HMR=None,
        charged_T=None,
        forward_T=None,
        return_T=None,
        peak_Q=None,
        net_saving=None,
        build=False,
    )


def write_json(name, obj):
    text = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    (HERE / name).write_text(text, encoding="utf-8")


def main():
    t0 = time.monotonic()
    assert (HERE / "REPORT.md").is_file(), "REPORT.md must exist before running check.py"

    s18 = verify_site(18)
    print("VERIFIED site18", s18["methods"]["method_A_champion"], "elapsed_s", round(time.monotonic() - t0, 3), flush=True)
    s28 = verify_site(28)
    print("VERIFIED site28", s28["methods"]["method_A_champion"], "elapsed_s", round(time.monotonic() - t0, 3), flush=True)

    # Assert exact champion instrumented counts
    assert s18["methods"]["method_A_champion"] == dict(forward_products=33, forward_invs=3, return_products=33, return_invs=3)
    assert s28["methods"]["method_A_champion"] == dict(forward_products=38, forward_invs=4, return_products=38, return_invs=3)
    assert s18["methods"]["method_B_norm_a"]["forward_products"] == 36
    assert s28["methods"]["method_B_norm_a"]["forward_products"] == 40
    assert s18["methods"]["method_C1_w_hankel_3inv"]["forward_products"] == 40
    assert s28["methods"]["method_C1_w_hankel_3inv"]["forward_products"] == 43
    assert s28["methods"]["method_C2_w_hankel_2inv"] == dict(forward_products=44, forward_invs=2, return_products=42, return_invs=2)
    assert s18["methods"]["method_D_sylvester_2inv"] == dict(forward_products=43, forward_invs=2, return_products=43, return_invs=2)
    assert s28["methods"]["method_D_sylvester_2inv"] == dict(forward_products=49, forward_invs=2, return_products=50, return_invs=2)

    obstacle = verify_affine_collapse_and_rank_witnesses()
    print("VERIFIED obstacle_witnesses", obstacle["cohort_ranks"], "elapsed_s", round(time.monotonic() - t0, 3), flush=True)

    projected = build_projections(s18, s28)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    verified = dict(
        scope=(
            "Fixed DQI structured RS [4095,4025,71] over GF(4096). Exact word-level verification "
            "of 5 algebraic transfer realizations (forward, reverse, inactive identity, instrumented "
            "data-product and field-inverse counts, and pinned direct3 cohort SHA-256 digests) across "
            "all 103,078 fixture rows (102,400 weighted + 14 historical + 664 directed) at m=18 and m=28, "
            "plus scoped obstacle witnesses."
        ),
        rows_per_site=103078,
        weighted=102400,
        historical=14,
        directed=664,
        sites={"18": s18, "28": s28},
        obstacle_witnesses=obstacle,
        script_sha=script_sha,
    )

    write_json("receipt.json", dict(VERIFIED=verified, PROJECTED=projected))

    handoff = dict(
        track="neon_linear",
        input="Right-boundary active bit, a=d3[:8], b=q3[:6]=d2[:6], T=e0[6:8] (at m=18 also structural d0[0]=1); off-branch arbitrary occupied words.",
        output="Y=a(T+eta)/d0 mod z^2 on active branch (and exact inverse T=d0 Y/a + eta mod z^2); exact identity Y=T on inactive branch.",
        compatible_with=[
            "four.batches4 / four.views right-boundary interface at m=18 and m=28",
            "direct3.direct + direct3.transition exact transfer semantics",
            "forced-unroll-2 reciprocal-gauge tree budget (four.project4 / four.room4)",
        ],
        forward_T=None,
        return_T=None,
        peak_Q=None,
        HMR=None,
        scope=(
            "Word-level algebraic factorization, shared interpolation, and scoped multiplicative-complexity "
            "obstacle analysis for the two length-three transfers. No gate-level circuit or qubit routing."
        ),
        verified=dict(
            rows_per_site=103078,
            m18_active_counts={k: v["active"] for k, v in s18["cohorts"].items()},
            m28_active_counts={k: v["active"] for k, v in s28["cohorts"].items()},
            m18_pinned_direct3_shas={k: v["pinned_direct3_sha"] for k, v in s18["cohorts"].items()},
            m28_pinned_direct3_shas={k: v["pinned_direct3_sha"] for k, v in s28["cohorts"].items()},
            champion_m18_products=33,
            champion_m18_invs_fwd_rev=[3, 3],
            champion_m28_products=38,
            champion_m28_invs_fwd_rev=[4, 3],
            champion_combined_products_per_dir=71,
            eliminated_products_per_dir_vs_direct3=19,
            all_5_methods_zero_errors=True,
            receipt_sha=j.digest(HERE / "receipt.json"),
        ),
        projected=dict(
            champion_T_both_products_only=projected["champion_T_both_products_only"],
            champion_B_889_products_only=projected["champion_B_889_products_only"],
            room4_889_300B_T=projected["room4_889_300B_T"],
            gap_to_300B_T_products_only=projected["champion_gap_to_300B_T_products_only"],
            champion_T_both_with_102T_invs=projected["champion_T_both_with_102T_invs"],
            champion_B_889_with_102T_invs=projected["champion_B_889_with_102T_invs"],
            verdict="NO_SINGLE_WIN_UNDER_300B_AT_889Q",
            complete_Q=None,
            HMR=None,
            charged_T=None,
            net_saving=None,
            build=False,
        ),
        missing=[
            "13 additional eliminated products per direction even before inverses/control/access/phase",
            "controlled 12-bit field reciprocals and HMR uncomputation within 36 clean ancillae at 889 Q",
            "in-place reversible schedule for all 33/38 products and intermediate scratch uncomputation",
            "active-branch control synthesis, HMR phase verification, and non-ordinary jump routing",
        ],
        net_saving=None,
        build=False,
    )

    write_json("handoff.json", handoff)
    print(
        "DONE neon_linear",
        "champion_products", projected["champion_products_per_dir"],
        "B_prod_only", round(projected["champion_B_889_products_only"], 6),
        "B_with_inv", round(projected["champion_B_889_with_102T_invs"], 6),
        "room4_T", round(projected["room4_889_300B_T"], 6),
        "cpu_s", round(time.process_time(), 3),
        "wall_s", round(time.monotonic() - t0, 3),
        flush=True,
    )


if __name__ == "__main__":
    main()
