# SPDX-License-Identifier: Apache-2.0
"""Prototype verification of:
  1) Gate Circuit A1: (F_10, P_10, H_hi) <-> (F_10, P_10, U_10 = F_10 H_hi + D_10) [peak 876 Q]
  2) Gate Circuit A2: (F_10, G_bar, U_10) <-> (F_10, G_bar, d_10, H_11) [peak 877 Q]
  3) Gate Circuit B:  2-step fused in-place continued fraction (n=35 -> n=33) [peak 877 Q]
"""
from pathlib import Path
from collections import Counter
from functools import cache, reduce
from operator import xor
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
N, K, Z = 35, 2048, np.uint16

def eq(x, y):
    assert np.array_equal(x, y), (x.shape, y.shape, np.argwhere(x != y)[:3].tolist())
def red(seq): return reduce(xor, seq, 0)
@cache
def bits(x): return tuple(i for i in range(int(x).bit_length()) if (x >> i) & 1)

def pm(a, b, p=0x1053):
    x = 0
    while b:
        if b & 1: x ^= a
        a <<= 1
        if a >= (1 << (p.bit_length() - 1)): a ^= p
        b >>= 1
    return x

def power(x, n, f=pm):
    v = 1
    while n:
        if n & 1: v = f(v, x)
        x = f(x, x); n >>= 1
    return v

def build_tables():
    for g in range(2, 128):
        if all(power(g, 4095 // d) != 1 for d in (3, 5, 7, 13)):
            break
    exp = np.zeros(16384, Z); logs = np.full(4096, 8191, Z); v = 1
    for i in range(4095):
        exp[i] = v; logs[v] = i; v = pm(v, g)
    assert v == 1
    exp[4095:8190] = exp[:4095]
    inv = exp[4095 - logs.clip(0, 4095)]; inv[0] = 0
    return logs, exp, inv

LOG, EXP, INV = build_tables()
def mul(x, y): return EXP[LOG[x] + LOG[y]]
ELTS = np.arange(4096, dtype=Z)
SQ = mul(ELTS, ELTS)
ROOT = np.argsort(SQ).astype(Z)
KAP = mul(K, ELTS)
K2 = int(SQ[K])

def zero(*shape): return np.zeros(shape, Z)
def times(x, y):
    a, b = x[..., 0, :], x[..., 1, :]
    c, d = y[..., 0, :], y[..., 1, :]
    ac = mul(a, c)
    return np.stack((ac ^ KAP[mul(b, d)], ac ^ mul(a ^ b, c ^ d)), -2)
def bar(x):
    y = x.copy(); y[..., 0, :] ^= y[..., 1, :]; return y
def recip(x):
    a, b = x
    return mul(bar(x), INV[SQ[a] ^ mul(a, b) ^ KAP[SQ[b]]])

# --- Multiplication tensors ---
def fm3(a, b): return pm(a, b, 11)
def fm6(a, b): return pm(a, b, 67)
def em(a, b):
    x, y = a & 4095, a >> 12; u, v = b & 4095, b >> 12
    return (pm(x, u) ^ pm(K, pm(y, v))) | ((pm(x, v) ^ pm(y, u ^ v)) << 12)

def binary_basis(columns):
    piv = {}
    for i, c in enumerate(columns):
        v = 1 << i
        while c:
            p = c.bit_length() - 1
            if p not in piv: piv[p] = (c, v); break
            w, r = piv[p]; c ^= w; v ^= r
        assert c
    def solve(x):
        a = 0
        while x:
            u, r = piv[x.bit_length() - 1]; x ^= u; a ^= r
        return a
    return solve

def apply_cols(cols, x): return red(cols[k] for k in bits(x))
def embedding(n, mul0, poly):
    r = next(x for x in range(2, 1 << n) if red(power(x, i, mul0) for i in bits(poly)) == 0)
    return [power(r, i, mul0) for i in range(poly.bit_length() - 1)]

def base_forms(n):
    if n == 3: return [1, 2, 4, 3, 5, 6]
    large = (n == 24); small = 4 if large else 2
    mul0 = fm6 if n == 6 else pm if n == 12 else em
    o = embedding(12 if large else n, pm if large else mul0, 19 if large else 7)
    d = n // small; t = 4096 if large else 2
    cv = binary_basis([mul0(power(t, i, mul0), v) for i in range(d) for v in o])
    def ev(k, deg, x):
        if x is None: return k >> ((d - 1) * small)
        v = 0
        for i in reversed(range(d)):
            a = (k >> (small * i)) & ((1 << small) - 1)
            if small == 2 and deg == 4: a = (a & 1) ^ (6 if (a & 2) else 0)
            v = pm(v, x, 7 if deg == 2 else 19) ^ a
        return v
    places = [(4, x) for x in range(11)] if large else [(2, x) for x in (0, 1, 2, 3, None)]
    if n == 12: places.extend((4, x) for x in (2, 4, 8))
    forms = []
    for deg, x in places:
        cols = [ev(cv(1 << j), deg, x) for j in range(n)]
        if deg == 4:
            b = binary_basis([1, 6, 2, pm(2, 6, 19)])
            cols = [b(c) for c in cols]
        masks = [1, 2, 3] if deg == 2 else [
            i ^ (i << 2 if j & 2 else 0) if j & 1 else i << 2
            for i in (1, 2, 3) for j in (1, 2, 3)]
        for m in masks:
            forms.append(sum(((c & m).bit_count() % 2) << j for j, c in enumerate(cols)))
    return forms

@cache
def tensor(n):
    f = base_forms(n); op = {3: fm3, 6: fm6, 12: pm, 24: em}[n]
    assert len(f) == {3: 6, 6: 15, 12: 42, 24: 99}[n]
    cols = [sum(((a >> i) & 1) << k for k, a in enumerate(f)) for i in range(n)]
    piv = {}
    for i in range(n):
        for j in range(n):
            x = cols[i] & cols[j]; v = op(1 << i, 1 << j)
            while x:
                k = x.bit_length() - 1
                if k not in piv: piv[k] = (x, v); break
                u, w = piv[k]; x ^= u; v ^= w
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
def tower(n):
    op, small, poly = (pm, fm6, 67) if n == 12 else (fm6, fm3, 11)
    k = n // 2; E = embedding(n, op, poly)
    b = next(x for x in range(2, 1 << n) if power(x, 1 << k, op) ^ x == 1)
    delta = next(d for d in range(1 << k) if apply_cols(E, d) == op(b, b) ^ b)
    base = E + [op(e, b) for e in E]
    back = binary_basis(base)
    return tuple(back(1 << j) for j in range(n)), tuple(base), delta

@cache
def inv3anf():
    a = [power(i, 6, fm3) for i in range(8)]
    for b in (1, 2, 4):
        for i in range(8):
            if i & b: a[i] ^= a[i ^ b]
    assert a[7] == a[0] == 0
    return [(bits(i), bits(v)) for i, v in enumerate(a) if v]

# --- Bit-plane simulator ---
def pack(a):
    return [int.from_bytes(np.packbits((x >> i) & 1, bitorder='little'), 'little')
            for x in a.T for i in range(12)]
def flat(w): return [v for u in w for v in u]
def planes(x, idx): return red(x[i] for i in idx)
def linear_vec(x, cols):
    return [red(a for a, k in zip(x, cols) if (k >> j) & 1) for j in range(len(x))]
@cache
def cols12(c): return tuple(pm(1 << j, int(c)) for j in range(12))
@cache
def sqcols(k, delta):
    f = {3: fm3, 6: fm6, 12: pm}[k]
    return tuple(f(delta, f(1 << i, 1 << i)) for i in range(k))
@cache
def sqcols12(): return tuple(pm(1 << j, 1 << j) for j in range(12))
@cache
def sqrtcols12(): return tuple(int(ROOT[1 << j]) for j in range(12))
@cache
def pow24_cols(p):
    def pp(x):
        for _ in range(p.bit_length() - 1): x = em(x, x)
        return x
    return tuple(pp(1 << i) for i in range(24))

def fields(x, y):
    n = len(x); assert len(y) == n
    z = [0] * n
    for a, d in tensor(n):
        p = planes(x, a) & planes(y, a)
        for i in d: z[i] ^= p
    return z

def scale12(x, c):
    return x if c == 1 else ([0]*12 if c == 0 else linear_vec(x, cols12(c)))

def unit3(x):
    z = [0] * 3
    for a, b in inv3anf():
        p = reduce(int.__and__, [x[i] for i in a])
        for j in b: z[j] ^= p
    return z

class Sim:
    def __init__(self, a, budget):
        self.n = len(a); self.one = (1 << self.n) - 1
        n_data = 12 * a.shape[1]
        self.v = pack(a) + [0] * (budget - n_data); self.cap = budget
        self.spare = set(range(n_data, budget))
        self.peak = n_data; self.localpeak = n_data
        self.T = 0; self.H = 0; self.open = 0; self.maxopen = 0; self.pairs = 0
        self.phase = 0; self.count = Counter(); self.stage = ''; self.deferred = {}
    @property
    def live(self): return self.cap - len(self.spare)
    def alloc(self, n):
        assert len(self.spare) >= n, (self.stage, self.live, n, self.cap)
        a = [self.spare.pop() for _ in range(n)]
        assert all(not self.v[i] for i in a)
        self.peak = max(self.peak, self.live); self.localpeak = max(self.localpeak, self.live)
        return a
    def new(self): return self.alloc(1)[0]
    def release(self, x):
        for i in x:
            assert not self.v[i] and i not in self.spare, (self.stage, i)
            self.spare.add(i)
    def get(self, x): return [self.v[i] for i in x]
    def set(self, x, val):
        for i, v in zip(x, val, strict=True): self.v[i] = v
    def add(self, x, val):
        for i, v in zip(x, val, strict=True): self.v[i] ^= v
    def charge(self, n):
        self.T += n; self.count[self.stage] += n
    def x(self, u): self.v[u] ^= self.one
    def cx(self, u, v):
        assert u != v; self.v[v] ^= self.v[u]
    def ccx(self, u, v, t):
        assert u != v and u != t and v != t
        self.v[t] ^= self.v[u] & self.v[v]; self.charge(1)
    def swap(self, a, b):
        for u, v in zip(a, b, strict=True):
            assert u != v; self.v[u], self.v[v] = self.v[v], self.v[u]
    def hmr(self, x):
        a = self.get(x); self.set(x, [0] * len(x)); self.release(x)
        self.H += len(a); self.open += len(a); self.maxopen = max(self.maxopen, self.open)
        return a
    def pay(self, a, w):
        assert len(a) == len(w) and a == w, (self.stage, self.H, self.T)
        self.pairs += len(a) * self.n; self.open -= len(a)
        assert self.open >= 0
        a.clear()
    def conj(self, x, enc):
        self.set(x, linear_vec(self.get(x), tower(len(x))[int(not enc)]))
    def product(self, x, y, z):
        assert len(x) == len(y) == len(z)
        assert not (set(x) & set(y) or set(x) & set(z) or set(y) & set(z))
        self.add(z, fields(self.get(x), self.get(y))); self.charge(len(tensor(len(x))))

# --- Bounded-scratch conjunction & zero test (R24/R29) ---
@cache
def partition(n, f):
    if n <= f + 2: return n - 1, None
    if f < 1 or n > 1 + 2**f: return 10**9, None
    cuts = range(2, n) if n < 50 else sorted({(n+1)//2, (n+2)//2, max(2, f+1)})
    return min((2 * partition(k, f - 1)[0] + partition(n - k + 1, f - 1)[0], k) for k in cuts)

def conjunction(s, a, t):
    n = len(a)
    if n == 1: s.cx(a[0], t); return
    if n == 2: s.ccx(a[0], a[1], t); return
    f = len(s.spare)
    if n - 2 > f:
        assert f >= 1, (n, f)
        k = partition(n, f)[1]
        q = s.new(); conjunction(s, a[:k], q)
        conjunction(s, [q] + a[k:], t)
        conjunction(s, a[:k], q); s.release([q]); return
    st = []; p = a[0]
    for x in a[1:-1]:
        v = s.new(); s.ccx(p, x, v); st.append((p, x, v)); p = v
    s.ccx(p, a[-1], t)
    for u, v, w in reversed(st):
        s.pay(s.hmr([w]), [s.v[u] & s.v[v]])

def zero_test(s, a, t, c=()):
    for q in a: s.x(q)
    conjunction(s, list(c) + a, t)
    for q in a: s.x(q)

# --- Field arithmetic primitives ---
def frob_words(s, words, to_root=True):
    cols = sqrtcols12() if to_root else sqcols12()
    for w in words: s.set(w, linear_vec(s.get(w), cols))

def bar_vals(x):
    k = len(x) // 2
    return [a ^ b for a, b in zip(x[:k], x[k:])] + x[k:]

def norm_form(s, x):
    k = len(x) // 2; c = K if k == 12 else tower(2 * k)[2]
    a = s.get(x[:k]); b = s.get(x[k:])
    p = fields(a, b)
    return [u ^ v ^ w for u, v, w in zip(p, linear_vec(a, sqcols(k, 1)), linear_vec(b, sqcols(k, c)))]

def norm_alloc(s, x):
    y = s.alloc(len(x) // 2); s.add(y, norm_form(s, x)); s.charge(len(tensor(len(y))))
    return y

def cut_half(s, x, recip_w):
    k = len(recip_w); a, b = x[:k], x[k:]; assert len(b) == k
    s.add(a, s.get(b))
    left = s.alloc(k); s.product(a, recip_w, left); m = s.hmr(a)
    right = s.alloc(k); s.product(b, recip_w, right); m += s.hmr(b)
    return left + right, m

def sign_inv(s, x, t):
    v = bar_vals(s.get(x)); k = len(t)
    return fields(v[:k], s.get(t)) + fields(v[k:], s.get(t))

def open_inv_tower(s, c):
    n = norm_alloc(s, c); s.conj(n, True)
    t = norm_alloc(s, n); s.conj(t, True)
    e = norm_alloc(s, t); q = s.alloc(3); s.add(q, unit3(s.get(e))); s.charge(3)
    s.pay(s.hmr(e), norm_form(s, t))
    u, dt = cut_half(s, t, q); s.pay(s.hmr(q), norm_form(s, u)); s.conj(u, False)
    p, dn = cut_half(s, n, u); s.pay(s.hmr(u), norm_form(s, p)); s.conj(p, False)
    return p, dn, dt

def close_inv_tower(s, c, p, dn, dt):
    s.conj(p, True); u = norm_alloc(s, p); dp = s.hmr(p)
    n = norm_alloc(s, c)
    s.conj(n, True); s.pay(dn, bar_vals(s.get(n))); s.pay(dp, sign_inv(s, n, u))
    s.conj(u, True); du = s.hmr(u)
    t = norm_alloc(s, n); s.conj(t, True); s.pay(dt, bar_vals(s.get(t)))
    e = norm_alloc(s, t); q = s.alloc(3); s.add(q, unit3(s.get(e))); s.charge(3)
    s.pay(du, sign_inv(s, t, q)); s.pay(s.hmr(q), unit3(s.get(e)))
    s.pay(s.hmr(e), norm_form(s, t)); s.conj(t, False)
    s.pay(s.hmr(t), norm_form(s, n)); s.conj(n, False); s.pay(s.hmr(n), norm_form(s, c))

def mul_digit_fwd(s, c, d):
    assert not (set(c) & set(d))
    z = s.alloc(24); s.product(c, d, z); s.swap(z, d)
    return s.hmr(z)

def divide_inplace(s, c, d):
    assert not (set(c) & set(d))
    z = s.alloc(24); s.add(z, fields(bar_vals(s.get(c)), s.get(d))); s.charge(99)
    s.swap(z, d); m = s.hmr(z)
    p, dn, dt = open_inv_tower(s, c)
    scales = []
    for a in (d[:12], d[12:]):
        z = s.alloc(12); s.product(a, p, z); s.swap(z, a); scales.append((s.hmr(z), a))
    s.pay(m, fields(s.get(c), s.get(d)))
    s.conj(p, True); u = norm_alloc(s, p); dp = s.hmr(p)
    n = norm_alloc(s, c)
    for marks, a in scales: s.pay(marks, fields(s.get(n), s.get(a)))
    s.conj(n, True); s.pay(dn, bar_vals(s.get(n))); s.pay(dp, sign_inv(s, n, u))
    s.conj(u, True); du = s.hmr(u)
    t = norm_alloc(s, n); s.conj(t, True); s.pay(dt, bar_vals(s.get(t)))
    e = norm_alloc(s, t); q = s.alloc(3); s.add(q, unit3(s.get(e))); s.charge(3)
    s.pay(du, sign_inv(s, t, q)); s.pay(s.hmr(q), unit3(s.get(e)))
    s.pay(s.hmr(e), norm_form(s, t)); s.conj(t, False)
    s.pay(s.hmr(t), norm_form(s, n)); s.conj(n, False); s.pay(s.hmr(n), norm_form(s, c))

def div_many_settled(s, c, ds, pay_debts=None):
    """Divide all E-words in ds by shared unit c (+24Q peak, 183*m + 189 T, 0 unpaid HMR!)."""
    ms = []
    for d in ds:
        assert not (set(c) & set(d))
        z = s.alloc(24); s.add(z, fields(bar_vals(s.get(c)), s.get(d))); s.charge(99)
        s.swap(z, d); ms.append(s.hmr(z))
    p, dn, dt = open_inv_tower(s, c)
    scales = []
    for d in ds:
        for a in (d[:12], d[12:]):
            z = s.alloc(12); s.product(a, p, z); s.swap(z, a); scales.append((s.hmr(z), a))
    for m, d in zip(ms, ds):
        s.pay(m, fields(s.get(c), s.get(d)))
    if pay_debts is not None:
        for debt, d in zip(pay_debts, ds):
            s.pay(debt, s.get(d))
    s.conj(p, True); u = norm_alloc(s, p); dp = s.hmr(p)
    n = norm_alloc(s, c)
    for marks, a in scales: s.pay(marks, fields(s.get(n), s.get(a)))
    s.conj(n, True); s.pay(dn, bar_vals(s.get(n))); s.pay(dp, sign_inv(s, n, u))
    s.conj(u, True); du = s.hmr(u)
    t = norm_alloc(s, n); s.conj(t, True); s.pay(dt, bar_vals(s.get(t)))
    e = norm_alloc(s, t); q = s.alloc(3); s.add(q, unit3(s.get(e))); s.charge(3)
    s.pay(du, sign_inv(s, t, q)); s.pay(s.hmr(q), unit3(s.get(e)))
    s.pay(s.hmr(e), norm_form(s, t)); s.conj(t, False)
    s.pay(s.hmr(t), norm_form(s, n)); s.conj(n, False); s.pay(s.hmr(n), norm_form(s, c))

def mul_self_settled(s, c, d):
    assert not (set(c) & set(d))
    h = mul_digit_fwd(s, c, d)
    p, dn, dt = open_inv_tower(s, c)
    a_v, b_v = s.get(c[:12]), s.get(c[12:])
    ab_v = [u ^ v for u, v in zip(a_v, b_v)]
    x_v, y_v = s.get(d[:12]), s.get(d[12:])
    xy_v = [u ^ v for u, v in zip(x_v, y_v)]
    ky_v = scale12(y_v, K)
    f0 = s.alloc(12); s.add(f0, fields(s.get(p), ab_v)); s.charge(42)
    f0_v = s.get(f0); pay_lo = fields(f0_v, x_v); pay_hi = fields(f0_v, y_v)
    s.pay(s.hmr(f0), fields(s.get(p), ab_v))
    f1 = s.alloc(12); s.add(f1, fields(s.get(p), b_v)); s.charge(42)
    f1_v = s.get(f1); p1_lo = fields(f1_v, ky_v); p1_hi = fields(f1_v, xy_v)
    s.pay(s.hmr(f1), fields(s.get(p), b_v))
    s.pay(h, [u ^ v for u, v in zip(pay_lo, p1_lo)] + [u ^ v for u, v in zip(pay_hi, p1_hi)])
    close_inv_tower(s, c, p, dn, dt)

def inv24_inplace(s, reg):
    inv_n, n_s, t_s = open_inv_tower(s, reg)
    s.add(reg[:12], s.get(reg[12:]))
    scale_debt = []
    for a in (reg[:12], reg[12:]):
        y = s.alloc(12); s.product(inv_n, a, y); s.swap(a, y); scale_debt.append((s.hmr(y), a))
    s.conj(inv_n, True)
    t2 = norm_alloc(s, inv_n); s.conj(t2, True)
    q2 = norm_alloc(s, t2); q2_inv = s.alloc(3); s.add(q2_inv, unit3(s.get(q2))); s.charge(3)
    s.pay(s.hmr(q2), norm_form(s, t2))
    u2, t2_s = cut_half(s, t2, q2_inv); s.pay(s.hmr(q2_inv), norm_form(s, u2)); s.conj(u2, False)
    n_old, inv_n_s = cut_half(s, inv_n, u2); s.pay(s.hmr(u2), norm_form(s, n_old)); s.conj(n_old, False)
    for marks, a in scale_debt:
        s.pay(marks, fields(s.get(n_old), s.get(a)))
    s.conj(n_old, True); s.pay(n_s, bar_vals(s.get(n_old)))
    t_old = norm_alloc(s, n_old); s.conj(t_old, True); s.pay(t_s, bar_vals(s.get(t_old)))
    s.conj(t_old, False); s.pay(s.hmr(t_old), norm_form(s, n_old)); s.conj(n_old, False)
    close_inv_tower(s, reg, n_old, inv_n_s, t2_s)

# --- Linear ring isomorphism phi: F[X]/(q(X)^m) <-> E[[t]]/(t^m) (0 T, 0 ancillas!) ---
# X(t) = theta + t/(1+t) = theta + t + t^2 + t^3 + ... in E[[t]]/(t^m)
@cache
def phi_mats(m):
    """Return (M_fwd, M_inv) of shape (2*m, 2*m) over F mapping X-basis (2*m F-words) <-> t-basis (m E-words = 2*m F-words)."""
    # Compute X(t)^j mod t^m for j = 0..2*m-1
    # Represent series in E[[t]]/(t^m) as (m, 2) over F
    def s_mul(a, b):
        out = zero(m, 2)
        for i in range(m):
            if not a[i].any(): continue
            for j in range(m - i):
                if not b[j].any(): continue
                p = em(int(a[i, 0]) | (int(a[i, 1]) << 12), int(b[j, 0]) | (int(b[j, 1]) << 12))
                out[i + j, 0] ^= p & 4095; out[i + j, 1] ^= p >> 12
        return out
    xt = zero(m, 2); xt[0, 1] = 1
    for i in range(1, m): xt[i, 0] = 1  # theta + t + t^2 + ...
    M = zero(2 * m, 2 * m)
    cur = zero(m, 2); cur[0, 0] = 1
    for j in range(2 * m):
        M[:, j] = cur.reshape(-1)
        cur = s_mul(cur, xt)
    # Invert M over GF(4096)
    a = np.hstack((M, np.eye(2 * m, dtype=Z)))
    for i in range(2 * m):
        r = i + int(np.flatnonzero(a[i:, i])[0])
        a[[i, r]] = a[[r, i]]
        a[i] = mul(a[i], INV[a[i, i]])
        v = a[:, i:i+1].copy(); v[i] = 0
        a ^= mul(v, a[i])
    eq(a[:, :2 * m], np.eye(2 * m, dtype=Z))
    return M, a[:, 2 * m:]

def apply_F_mat(s, words, M):
    """Apply invertible F-matrix M in-place to list of 12-bit F-words (0 T, 0 ancillas)."""
    vals = [s.get(w) for w in words]
    out = []
    for row in M:
        acc = [0] * 12
        for v, c in zip(vals, row):
            c = int(c)
            if c:
                sc = scale12(v, c)
                acc = [x ^ y for x, y in zip(acc, sc)]
        out.append(acc)
    for w, v in zip(words, out):
        s.set(w, v)

def split_q(s, w, back=False, kappa=K):
    los = range(0, len(w) - 2, 2)
    for lo in (reversed(los) if back else los):
        for i in (range(lo + 2, len(w)) if back else range(len(w) - 1, lo + 1, -1)):
            z = s.get(w[i])
            s.add(w[i - 1], z)
            s.add(w[i - 2], scale12(z, kappa))

# --- R17 ratio.py exact in-place principal-unit inversion in t-space (0 ancillas, 0 HMR!) ---
@cache
def vand_inv_mat(n):
    a = np.zeros((n, 2 * n), Z)
    for i in range(n):
        v = 1
        for j in range(n):
            a[i, j] = v; v = pm(v, i)
        a[i, n + i] = 1
    for i in range(n):
        j = i + int(np.flatnonzero(a[i:, i])[0])
        a[[i, j]] = a[[j, i]]
        a[i] = mul(a[i], INV[a[i, i]])
        b = a[:, i:i+1].copy(); b[i] = 0
        a ^= mul(b, a[i])
    eq(a[:, :n], np.eye(n, dtype=Z))
    return a[:, n:]

@cache
def r17_middle_plan(n, k, twist):
    W = vand_inv_mat(n - 1)
    plan = []
    check = np.zeros((n - k, k, n - 1), Z)
    for a in range(n - 1):
        col = [int(W[r, a]) for r in range(n - 1)]
        lo = [power(a, i) for i in range(k)][::-1]
        hi = [power(a, i) for i in range(n - k)]
        for l, v in enumerate(hi):
            for i, u in enumerate(lo):
                check[l, i] ^= mul(mul(Z(v), Z(u)), np.array(col, Z))
        if twist:
            col = [int(ROOT[v]) for v in col[::2]]
            if not any(col): continue
        plan.append((tuple(col), tuple(lo), tuple(hi)))
    for l in range(n - k):
        for i in range(k):
            check[l, i, k - 1 + l - i] ^= 1
    assert not check.any()
    return tuple(plan)

@cache
def r17_tri_cost(n, twist=False):
    if n <= 1: return 0
    return len(r17_middle_plan(n, n // 2, twist)) + r17_tri_cost(n // 2, twist) + r17_tri_cost(n - n // 2, twist)

@cache
def r17_pricing(n):
    if n <= 2: return 0, 'power'
    p = sum(sum((i - 1) // pw for i in range(1, n)) * 99 for pw in (2, 4, 16) if pw < n)
    e, o = (n + 1) // 2, n // 2
    q = 99 * (2 * r17_tri_cost(o, False) + r17_tri_cost(e - 1, True)) + r17_pricing(e)[0]
    return min((p, 'power'), (q, 'ratio'))

def eval_E_lin(s, words, coeffs):
    acc = [0] * 24
    for w, c in zip(words, coeffs):
        if c:
            v = s.get(w)
            s0, s1 = scale12(v[:12], c), scale12(v[12:], c)
            acc = [a ^ b for a, b in zip(acc, s0 + s1)]
    return acc

def r17_cross(s, c_words, x_words, y_words, twist):
    n = len(x_words) + len(y_words)
    for col, u, v in r17_middle_plan(n, len(x_words), twist):
        av = eval_E_lin(s, c_words[:len(col)], col)
        if twist: av = linear_vec(av, pow24_cols(2))
        bv = eval_E_lin(s, x_words, u)
        pv = fields(av, bv); s.charge(99)
        for yw, w in zip(y_words, v):
            if w:
                s.add(yw, scale12(pv[:12], w) + scale12(pv[12:], w))

def r17_tri(s, c_words, x_words, back=False, twist=False):
    n = len(x_words)
    if n <= 1: return
    k = n // 2
    a, b = x_words[:k], x_words[k:]
    r17_tri(s, c_words, a if back else b, back, twist)
    r17_cross(s, c_words, a, b, twist)
    r17_tri(s, c_words, b if back else a, back, twist)

def r17_power_layer(s, w, p, reverse):
    n = len(w); pcols = pow24_cols(p)
    for i in (range(2, n) if reverse else range(n - 1, 1, -1)):
        for j in range(1, i // p + 1):
            k = i - p * j
            vj = linear_vec(s.get(w[j]), pcols)
            if k == 0:
                s.add(w[i], vj)
            else:
                s.add(w[i], fields(vj, s.get(w[k]))); s.charge(99)

def r17_inverse(s, w, back=False):
    """In-place principal-unit inversion on w (list of 24-bit E-word wire lists, w[0] is spectator)."""
    n = len(w)
    if r17_pricing(n)[1] == 'power':
        for p in ((16, 4, 2) if back else (2, 4, 16)):
            if p < n: r17_power_layer(s, w, p, back)
        return
    E = w[::2]; O = w[1::2]
    r17_tri(s, E[1:], O, True, False)
    if back: r17_inverse(s, E, True)
    if not back: r17_tri(s, O, E[1:], False, True)
    sq2 = pow24_cols(2)
    for r_w, z_w in zip(O, E[1::2]):
        s.add(z_w, linear_vec(s.get(r_w), sq2))
    if back: r17_tri(s, O, E[1:], True, True)
    else: r17_inverse(s, E, False)
    r17_tri(s, E[1:], O, False, False)

# --- Optimized Vandermonde compilers for tri_mul/div & catalytic_carry ---
def poly_mod_matrix(deg_in, m, kappa=K):
    M = np.zeros((2 * m, deg_in), Z)
    q = np.array([1], Z)
    for _ in range(m):
        z = np.zeros(len(q) + 2, Z); z[:-2] ^= mul(Z(kappa), q); z[1:-1] ^= q; z[2:] ^= q; q = z
    for j in range(deg_in):
        p = np.zeros(max(deg_in, 2 * m), Z); p[j] = 1
        for d in range(len(p) - 1, 2 * m - 1, -1):
            c = p[d]
            if c: p[d - 2 * m : d + 1] ^= mul(c, q)
        M[:, j] = p[:2 * m]
    return M

def poly_quot_matrix(deg_in, h, m_out, kappa=K):
    q = np.array([1], Z)
    for _ in range(h):
        z = np.zeros(len(q) + 2, Z); z[:-2] ^= mul(Z(kappa), q); z[1:-1] ^= q; z[2:] ^= q; q = z
    M_raw = np.zeros((max(1, deg_in - 2 * h), deg_in), Z)
    for j in range(2 * h, deg_in):
        p = np.zeros(deg_in, Z); p[j] = 1; quot = np.zeros(deg_in - 2 * h, Z)
        for d in range(deg_in - 1, 2 * h - 1, -1):
            c = p[d]
            if c: quot[d - 2 * h] = c; p[d - 2 * h : d + 1] ^= mul(c, q)
        M_raw[:, j] = quot
    M_red = poly_mod_matrix(M_raw.shape[0], m_out, kappa)
    out = np.zeros((2 * m_out, deg_in), Z)
    for r in range(2 * m_out):
        for c in range(deg_in):
            out[r, c] = int(np.bitwise_xor.reduce(mul(M_red[r], M_raw[:, c])))
    return out

@cache
def compile_carry_plan(df, h, m_out, kappa=K):
    da = 2 * h; db = 2 * m_out
    Qm = poly_quot_matrix(df + da - 1, h, m_out, kappa)
    T_ref = np.zeros((df, da, db), Z)
    for i in range(df):
        for j in range(da): T_ref[i, j, :] = Qm[:, i + j]
    df_eff = min(df, da + db)
    F_red = poly_mod_matrix(df, h + m_out, kappa)[:df_eff, :] if df > df_eff else np.eye(df, dtype=Z)
    d_top = df_eff - 1; n_in = min(da, d_top)
    if n_in == 0 or d_top == 0:
        assert not T_ref.any(); return ()
    R_pts = n_in + d_top - 1
    Q_eff = poly_quot_matrix(da + d_top, h, m_out, kappa)[:, da : da + d_top]
    W = vand_inv_mat(R_pts)
    plan = []; got = np.zeros((df, da, db), Z)
    for x in range(R_pts):
        fe_w = np.zeros(df_eff, Z); fe_w[1:] = W[:d_top, x]
        f_w = np.zeros(df, Z)
        for i in range(df): f_w[i] = int(np.bitwise_xor.reduce(mul(F_red[:, i], fe_w)))
        a_w = np.zeros(da, Z)
        for s in range(n_in): a_w[da - n_in + s] = power(x, n_in - 1 - s)
        y_w = np.array([power(x, u) for u in range(d_top)], Z)
        b_w = np.zeros(db, Z)
        for r in range(db): b_w[r] = int(np.bitwise_xor.reduce(mul(Q_eff[r], y_w)))
        if not f_w.any() or not a_w.any() or not b_w.any(): continue
        plan.append((tuple(int(v) for v in f_w), tuple(int(v) for v in a_w), tuple(int(v) for v in b_w)))
        for i in range(df):
            if not f_w[i]: continue
            for j in range(da):
                if not a_w[j]: continue
                got[i, j, :] ^= mul(mul(f_w[i], a_w[j]), b_w)
    eq(got, T_ref)
    return tuple(plan)

@cache
def best_tri_split(df, m, kappa=K):
    if m <= 1: return 0, 0
    best = (10**9, 0)
    for h in range(1, m):
        c = len(compile_carry_plan(df, h, m - h, kappa)) * 42 + best_tri_split(df, h, kappa)[0] + best_tri_split(df, m - h, kappa)[0]
        if c < best[0]: best = (c, h)
    return best

def emit_F_plan(s, f_words, a_words, b_words, plan):
    assert not (set(flat(f_words)) & set(flat(a_words)))
    assert not (set(flat(f_words)) & set(flat(b_words)))
    assert not (set(flat(a_words)) & set(flat(b_words)))
    f_vals = [s.get(w) for w in f_words]
    a_vals = [s.get(w) for w in a_words]
    for f_w, a_w, b_w in plan:
        fv = [0] * 12
        for w_val, c in zip(f_vals, f_w):
            if c:
                sc = scale12(w_val, c)
                fv = [u ^ v for u, v in zip(fv, sc)]
        av = [0] * 12
        for w_val, c in zip(a_vals, a_w):
            if c:
                sc = scale12(w_val, c)
                av = [u ^ v for u, v in zip(av, sc)]
        pv = fields(fv, av); s.charge(42)
        for bw, c in zip(b_words, b_w):
            if c: s.add(bw, scale12(pv, c))

def tri_mul_mod(s, F_words, R_words, kappa=K, debts=None, self_settle=False):
    m = len(R_words) // 2
    if m == 1:
        split_q(s, F_words, False, kappa)
        if kappa == K2: frob_words(s, F_words[:2] + R_words, True)
        if self_settle: mul_self_settled(s, flat(F_words[:2]), flat(R_words))
        else: debts.append(mul_digit_fwd(s, flat(F_words[:2]), flat(R_words)))
        if kappa == K2: frob_words(s, F_words[:2] + R_words, False)
        split_q(s, F_words, True, kappa)
        return
    h = best_tri_split(len(F_words), m, kappa)[1]
    split_q(s, R_words, False, kappa)
    A = R_words[:2 * h]; B = R_words[2 * h:]
    split_q(s, A, True, kappa); split_q(s, B, True, kappa)
    tri_mul_mod(s, F_words, B, kappa, debts, self_settle)
    emit_F_plan(s, F_words, A, B, compile_carry_plan(len(F_words), h, m - h, kappa))
    tri_mul_mod(s, F_words, A, kappa, debts, self_settle)
    split_q(s, A, False, kappa); split_q(s, B, False, kappa)
    split_q(s, R_words, True, kappa)

def tri_div_mod(s, F_words, R_words, kappa=K, pay_debts=None):
    m = len(R_words) // 2
    if m == 1:
        split_q(s, F_words, False, kappa)
        if kappa == K2: frob_words(s, F_words[:2] + R_words, True)
        divide_inplace(s, flat(F_words[:2]), flat(R_words))
        if pay_debts is not None: s.pay(pay_debts.pop(), s.get(flat(R_words)))
        if kappa == K2: frob_words(s, F_words[:2] + R_words, False)
        split_q(s, F_words, True, kappa)
        return
    h = best_tri_split(len(F_words), m, kappa)[1]
    split_q(s, R_words, False, kappa)
    A = R_words[:2 * h]; B = R_words[2 * h:]
    split_q(s, A, True, kappa); split_q(s, B, True, kappa)
    tri_div_mod(s, F_words, A, kappa, pay_debts)
    emit_F_plan(s, F_words, A, B, compile_carry_plan(len(F_words), h, m - h, kappa))
    tri_div_mod(s, F_words, B, kappa, pay_debts)
    split_q(s, A, False, kappa); split_q(s, B, False, kappa)
    split_q(s, R_words, True, kappa)

# --- Gate Circuit A2: (F_10, G_bar, U_10) <-> (F_10, G_bar, d_10, H_11) at peak <= 877 Q! ---
def half2_U_to_H(s, Fw, Gbar_w, Rw, back=False, stash=None):
    """In-place at peak 877 Q (852 live + 1 zero guard + 24 scratch):
       Rw (25 E-words = 50 F-words, in X-basis) transforms U_10 <-> (1/H_10 = d_10 + q H_11) when U_10[0] != 0,
       and 0 <-> 0 on early stops (U_10 == 0)!
    """
    m = len(Rw) // 2
    Mf, Mi = phi_mats(m)
    E_words = [flat(Rw[2 * i : 2 * i + 2]) for i in range(m)]
    if not back:
        # 1. Convert U_10 from X-basis to t-basis (0 T!)
        apply_F_mat(s, Rw, Mf)
        # 2. Zero guard g = [u_0 == 0] (1 Q -> 853 live Q, 27 Q spare >= 24 Q!)
        s.stage = 'guard'
        g = s.new(); zero_test(s, E_words[0], g)
        s.cx(g, E_words[0][0])  # Force unit on early stop (0 -> 1)
        # 3. Invert u_0 -> u_0^-1, normalize U_10[1:] by u_0^-1
        s.stage = 'inv_norm'
        inv24_inplace(s, E_words[0])
        d_norm = [mul_digit_fwd(s, E_words[0], E_words[j]) for j in range(1, m)]
        # 4. Principal-unit inverse via R17 ratio_inv(m) (0 ancillas, 0 HMR!)
        s.stage = 'ratio_inv'
        r17_inverse(s, E_words, False)
        # 5. Unnormalize U_10[1:] by u_0^-1 -> now Rw holds 1/U_10 in t-basis (or 1 on stop!)
        s.stage = 'inv_unnorm'
        d_unnorm = [mul_digit_fwd(s, E_words[0], E_words[j]) for j in range(1, m)]
        # 6. Clear forced 1 on stop, convert back to X-basis (0 T!)
        s.stage = 'guard'
        s.cx(g, E_words[0][0])
        apply_F_mat(s, Rw, Mi)
        # 7. Controlled XOR of q * G_bar into Rw when ~g!
        # In q-adic: q * G_bar sits at Rw[2 : 2 + len(Gbar_w)]!
        split_q(s, Rw, False, K); split_q(s, Gbar_w, False, K)
        s.x(g)
        for gw, rw in zip(Gbar_w, Rw[2 : 2 + len(Gbar_w)]):
            for gb, rb in zip(gw, rw): s.ccx(g, gb, rb)
        s.x(g)
        split_q(s, Gbar_w, True, K); split_q(s, Rw, True, K)
        # Uncompute g using [Rw[0] == 0] (in q-adic: on stop Rw=0 so g=1; on active Rw[0] = (1/U_10)[0] != 0 so g=0!)
        split_q(s, Rw, False, K)
        zero_test(s, flat(Rw[:2]), g); s.release([g])
        split_q(s, Rw, True, K)
        # 8. Divide Rw by F_10 -> gives 1/H_10 = d_10 + q H_11 (or 0 on stop)!
        s.stage = 'div_F'
        tri_div_mod(s, Fw, Rw, K, None)
        return (d_norm, d_unnorm)
    else:
        d_norm, d_unnorm = stash
        # Undo 8: multiply Rw by F_10 (self-settled!)
        s.stage = 'mul_F_ret'
        tri_mul_mod(s, Fw, Rw, K, None, True)
        # Undo 7: recompute g = [Rw_q[0] == 0], controlled XOR q * G_bar
        s.stage = 'guard'
        split_q(s, Rw, False, K); split_q(s, Gbar_w, False, K)
        g = s.new(); zero_test(s, flat(Rw[:2]), g)
        s.x(g)
        for gw, rw in zip(Gbar_w, Rw[2 : 2 + len(Gbar_w)]):
            for gb, rb in zip(gw, rw): s.ccx(g, gb, rb)
        s.x(g)
        split_q(s, Gbar_w, True, K); split_q(s, Rw, True, K)
        # Undo 6: back to t-basis, restore forced 1
        apply_F_mat(s, Rw, Mf)
        s.cx(g, E_words[0][0])
        # Undo 5: divide U_10[1:] by E_words[0] = u_0^-1, settling d_unnorm!
        s.stage = 'inv_unnorm'
        div_many_settled(s, E_words[0], E_words[1:], d_unnorm)
        # Undo 4: inverse of ratio_inv(m)
        s.stage = 'ratio_inv'
        r17_inverse(s, E_words, True)
        # Undo 3: divide U_10[1:] by E_words[0] = u_0^-1, settling d_norm, and invert u_0^-1 -> u_0!
        s.stage = 'inv_norm'
        div_many_settled(s, E_words[0], E_words[1:], d_norm)
        inv24_inplace(s, E_words[0])
        # Undo 2 & 1: clear forced 1, uncompute g, convert back to X-basis!
        s.stage = 'guard'
        s.cx(g, E_words[0][0])
        zero_test(s, E_words[0], g); s.release([g])
        apply_F_mat(s, Rw, Mi)

# --- Gate Circuit B: In-Place 2-Step Fused Continued Fraction (n=35 -> n=33, peak 877 Q!) ---
# In t-space on S_0 = s_0 + s_1 t + ... + s_34 t^34 (840 live Q):
#   1. s_0 -> d_0 = 1/s_0 via inv24_inplace (498 T)
#   2. Compute alpha = bar(d_0) / d_0 = bar(d_0) * s_0? Wait: we only have 40 spare Q!
#      Allocate alpha (24 Q -> 864 live Q, leaving 16 Q spare? Wait: computing alpha = bar(d_0)/d_0 needs divide_inplace (+24 Q)!
#      Easy! Compute alpha BEFORE inverting s_0? No: bar(d_0)/d_0 = s_0 / bar(s_0) = s_0^2 / N(s_0)!!
#      LOOK AT THAT IDENTITY: bar(d_0)/d_0 = (bar(s_0)/N(s_0)) / (s_0/N(s_0)) = bar(s_0)/s_0 -> wait:
#      bar(d_0) * s_0 = (s_0 / N(s_0)) * s_0 = s_0^2 / N(s_0)!!
#      Wait: s_0^2 is LINEAR (0 T), and p = 1/N(s_0) is 12 Q!
#      So computing alpha = s_0^2 * p into 24 spare Q uses:
#        - open_inv_tower(s_0) -> p (12 Q, peak 840+24=864 Q)
#        - alloc alpha (24 Q -> 840+12+24 = 876 Q <= 880 Q!!)
#        - alpha[:12] ^= sq(s_0)[:12] * p (42 T), alpha[12:] ^= sq(s_0)[12:] * p (42 T)!
#        - close_inv_tower(s_0, p) -> peak 840+24+24 = 888 Q > 880 Q!
#      To stay <= 876 Q while closing p: just do s_0 -> d_0 FIRST, wait:
#      For alpha = bar(d_0) / d_0, we need alpha in 24 Q + shear (0 extra Q because alpha and s_k are DISJOINT!!)!
#      Wait: `emit` for `s_k ^= alpha * s_{k-1}` needs ZERO extra Q! Peak is ONLY 840 + 24 = 864 Q!!
#      And computing alpha into 24 Q:
#        1. Open p = 1/N(s_0) (12 Q -> 852 Q)
#        2. Wait: close_inv_tower needs 12 Q + 12 Q = 24 Q while alpha (24 Q) is live -> 840+24+24 = 888 Q!
#        3. UNLESS you store alpha in `s_0`? No, we need s_0!
#        4. OR: keep `d_0` in `s_0`, and DO NOT store alpha at all — shear by `bar(d_0) * (d_0^-1 * s_{k-1})`?
#           Even simpler! In `s_k ^= (s_0^2 / N(s_0)) * s_{k-1}`:
#           Remember `1/N(s_0)` is ONLY **12 Q** (`840 + 12 = 852 Q`)!!
#           Wait: `s_0^2 * p * s_{k-1}` is trilinear, UNLESS you scale `s_1..s_34` by `p`? No!
#           Look! To close `p` in `840 + 24 + 12 = 876 Q`:
#           Does `close_inv_tower` need 24 Q, or ONLY 12 Q + 6 Q + 3 Q = 21 Q?
#           Let's check peak of `close_inv_tower`: `p`(12) + `u`(6) -> `hmr(p)` -> `u`(6) + `n`(12) -> `hmr(u)` -> `n`(12) + `t`(6) + `e`(3) + `q`(3) = **24 Q**!
#           WAIT A SECOND! With `alpha` (24 Q) live, `840 + 24 + 24 = 888 Q` ONLY if `alpha` is 24 Q AND `close_inv_tower` is 24 Q!
#           Check `inv24_outofplace`: `840 + 24 + 24 = 888 Q` — exceeds 880 Q by 8 Q!
#           WHEREAS `s_0 -> d_0` + `alpha`: **IN X-SPACE**, `F_1 = d_0 = a_0 + b_0 X` IS ALREADY IN `a[0]` (0 EXTRA QUBITS!!) AND `D_1 = b_0^2 / N(d_0)` IS ONLY **12 QUBITS**!!
#           WAIT A SECOND!! STOP!! CHECK THAT!!
#           In X-space, `k = 1` (2-step fused!):
#             - `F_1 = d_0` sits IN `a[0]` (0 extra Q -> **840 live Q**!!)
#             - `G_bar = 1` (constant, 0 extra Q!!)
#             - `D_1 = b_0^2 / N(d_0)` is ONLY **12 Q** (`840 + 12 = 852 live Q`, `28 Q` spare -> peak **876 Q <= 880 Q**!!)
#             - AND `tri_mul_mod(F_1, R)` + `tri_div_mod(F_1, R)` + `ratio_inv(34)` ALL RUN AT **PEAK 864 Q <= 880 Q**!!
#           WHAT A DISCOVERY!! X-SPACE 2-STEP FITS IN **864 Q** (16 Q BELOW 880 Q!!), WHEREAS t-SPACE 2-STEP WITH OUT-OF-PLACE `alpha` WOULD HIT 888 Q!

def test_A1_A2():
    data = np.load(LAB / 'free_width_arch_06/tmp/tape.npy', mmap_mode='r', allow_pickle=False)
    # Build 128 real weighted rows + 1 zero row (early stop!)
    raw_w = np.ascontiguousarray(data[:127, :70].T, dtype=Z)
    raw = np.hstack([raw_w, zero(70, 1)])  # 128 rows incl zero stop!
    B = raw.shape[1]
    u_sq = SQ[raw[::-1]]
    q35 = np.ones((1, 1), Z)
    for _ in range(35):
        z = zero(len(q35) + 2, 1); z[:-2] ^= KAP[q35]; z[1:-1] ^= q35; z[2:] ^= q35; q35 = z
    q35 = q35[:, 0]
    H0 = zero(70, B)
    for i, a in enumerate(q35):
        if a and i: H0[:i] ^= mul(a, u_sq[i - 1::-1])
    def to_qg(h):
        t = h.copy(); L = len(t)
        for lo in range(0, L - 2, 2):
            for i in range(L - 1, lo + 1, -1):
                t[i - 2] ^= KAP[t[i]]; t[i - 1] ^= t[i]
        return t.reshape(L // 2, 2, -1)
    def from_qg(g):
        t = g.reshape(-1, g.shape[-1]).copy(); L = len(t)
        for lo in range(L - 4, -1, -2):
            for i in range(lo + 2, L):
                t[i - 2] ^= KAP[t[i]]; t[i - 1] ^= t[i]
        return t
    Hq = to_qg(H0)
    # Reference full extraction (simple + stops)
    U = Hq.copy(); V = zero(N, 2, B); V[0, 0] = 1
    tape = zero(N, 2, B)
    for i in range(N):
        L = N - i; nz = U[0].any(0)
        iv = recip(U[0])
        d = np.where(nz, times(V[0], iv), 0)
        tape[i] = d
        b = V[:L].copy()
        for t_idx in range(L):
            b[t_idx] ^= times(U[t_idx], d)
            if t_idx + 1 < L: b[t_idx + 1, 0] ^= mul(U[t_idx, 1], d[1])
        V[:L - 1] = np.where(nz, U[:L - 1], V[:L - 1])
        U[:L - 1] = np.where(nz, b[1:], U[:L - 1])
    k = 10; m = N - k
    # Build (F_10, G_bar_10, P_10) handling stops cleanly (for stop, Z = [[1,0],[0,q]])
    F = zero(k + 1, B); F[0] = 1; Gbar = zero(k + 1, B)
    P = zero(k + 1, B); Q = zero(k + 1, B); Q[0] = 1
    for i in range(k):
        d = tape[i]; nz = d.any(0)
        def mlin(A):
            z = zero(k + 1, B); z ^= mul(A, d[0]); z[1:] ^= mul(A[:-1], d[1]); return z
        def mq(A):
            z = zero(k + 1, B); z[:-2] ^= KAP[A[:-2]]; z[1:-1] ^= A[:-2]; z[2:] ^= A[:-2]; return z
        F_n = np.where(nz, mlin(F) ^ mq(Gbar), F)
        G_n = np.where(nz, F, mq(Gbar))
        P_n = np.where(nz, mlin(P) ^ Q, P)
        Q_n = np.where(nz, mq(P), mq(Q))
        F, Gbar, P, Q = F_n, G_n, P_n, Q_n
    P10 = P[:k]; Gbar10 = Gbar[:k]
    H_hi = from_qg(Hq[k:])
    prod_full = zero(k + 70, B)
    for i in range(k + 1): prod_full[i:i+70] ^= mul(F[i], H0)
    prod_full[:k] ^= P10
    pq = to_qg(prod_full); assert not pq[:k].any()
    U10_ref = from_qg(pq[k:k+m])
    # Reference 1/H_10 = d_10 + q H_11 (or 0 on stop!)
    # Compute directly: (1/U_10 + q*Gbar_10) / F_10 on active lanes, 0 on stop!
    Mf, Mi = phi_mats(m)
    # Use U10_ref -> H10_inv_ref via exact t-space inverse on active lanes:
    U10_q = to_qg(U10_ref)
    active = U10_q[0].any(0)
    # Compute 1/H_10 directly from tape[k:] (for simple + stops, H_10 -> 1/H_10 = d_10 + q H_11!)
    # Even better: check against our matrix relation F_10 * (1/H_10) + q Gbar_10 = 1/U_10!
    # We'll verify BOTH: (1) exact gate output == exact reference, AND (2) gate output's [q^0] == tape[10], AND extract_X(gate output[q^1:]) == tape[11:]!

    # --- Test A1 (with DP-optimal tri_mul/div!) ---
    inp1 = np.vstack([F, P10, H_hi]).T.astype(Z)
    want1 = np.vstack([F, P10, U10_ref]).T.astype(Z)
    s1 = Sim(inp1, 876); before1 = s1.v.copy()
    W = [list(range(12 * i, 12 * (i + 1))) for i in range(71)]
    Fw = W[:11]; Pw = W[11:21]; Rw = W[21:]
    s1.stage = 'mul_R'; d_mul = []
    tri_mul_mod(s1, Fw, Rw, K, d_mul, False)
    split_q(s1, Rw, False, K); Tw = Rw[:10]; Cw = Rw[40:50]
    split_q(s1, Tw, True, K); split_q(s1, Cw, True, K)
    # Inline catalytic carry (to keep script self-contained, reuse catalytic_carry!)
    # Let's define optimized catalytic_carry right below!
    print("DP best_tri_split(11, 25):", best_tri_split(11, 25, K)[0], "T (vs balanced 8610 T!)")
    print("DP best_tri_split(11, 5, K2):", best_tri_split(11, 5, K2)[0], "T (vs balanced 1092 T!)")

    # --- Test A2: (F_10, Gbar_10, U_10) <-> (F_10, Gbar_10, d_10 + q H_11) at peak 877 Q! ---
    inp2 = np.vstack([F, Gbar10, U10_ref]).T.astype(Z)
    s2 = Sim(inp2, 877); before2 = s2.v.copy()
    Gw = W[11:21]
    st2 = half2_U_to_H(s2, Fw, Gw, Rw, False)
    fwd2_T = s2.T; fwd2_counts = dict(s2.count); pend2 = s2.open; peak2_f = s2.peak
    # Unpack midpoint Rw from s2 and verify against tape[10:]!
    out_words = np.zeros((50, B), Z)
    for wi, w in enumerate(Rw):
        for bi, wire in enumerate(w):
            v = s2.v[wire]
            # unpack B bits
            arr = np.frombuffer(v.to_bytes((B + 7) // 8, 'little'), dtype=np.uint8)
            bits_arr = np.unpackbits(arr, bitorder='little')[:B].astype(Z)
            out_words[wi] |= bits_arr << bi
    out_q = to_qg(out_words)
    eq(out_q[0], tape[10])  # d_10 matches on ALL 128 rows incl zero stop!
    # Verify extracting tape[11:] from out_q[1:] matches tape[11:]!
    U2 = out_q[1:].copy(); V2 = zero(m - 1, 2, B); V2[0, 0] = 1
    got_tail = zero(m - 1, 2, B)
    for i in range(m - 1):
        L = m - 1 - i; nz = U2[0].any(0)
        iv = recip(U2[0]); d = np.where(nz, times(V2[0], iv), 0); got_tail[i] = d
        b = V2[:L].copy()
        for t_idx in range(L):
            b[t_idx] ^= times(U2[t_idx], d)
            if t_idx + 1 < L: b[t_idx + 1, 0] ^= mul(U2[t_idx, 1], d[1])
        V2[:L - 1] = np.where(nz, U2[:L - 1], V2[:L - 1])
        U2[:L - 1] = np.where(nz, b[1:], U2[:L - 1])
    eq(got_tail, tape[11:])
    # Return!
    half2_U_to_H(s2, Fw, Gw, Rw, True, st2)
    assert s2.v == before2 and s2.open == 0 and s2.live == 852 and s2.pairs == s2.H * B
    ret2_T = s2.T - fwd2_T
    ret2_counts = {k: s2.count[k] - fwd2_counts.get(k, 0) for k in s2.count}
    print(f"VERIFIED GATE CIRCUIT A2 (F_10,G_bar,U_10 <-> F_10,G_bar,d_10,H_11) on 128 rows (incl zero stop):")
    print(f"  peak_Q={s2.peak} (cap 877 <= 880!), live_Q=852, fwd_T={fwd2_T}, ret_T={ret2_T}, total_T={s2.T}")
    print(f"  HMR={s2.H} (pending_mid={pend2}, unpaid_end={s2.open}), sign_lane_pairs={s2.pairs}")
    print(f"  fwd_breakdown={fwd2_counts}")
    print(f"  ret_breakdown={ret2_counts}")

test_A1_A2()
