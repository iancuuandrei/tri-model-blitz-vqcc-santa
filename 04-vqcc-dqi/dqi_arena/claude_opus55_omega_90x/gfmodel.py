# SPDX-License-Identifier: Apache-2.0
"""Exact classical model of GF(2^b) arithmetic and polynomial helpers.

The public basis matches the official verifier: GF(2^12) with reduction
polynomial x^12 + x^6 + x^4 + x + 1 (0x1053) and primitive element 2.
Used only to design and cross-check the reversible circuits.
"""
from __future__ import annotations

import numpy as np

MODULI = {3: 0xB, 4: 0x13, 5: 0x25, 6: 0x43, 7: 0x83, 8: 0x11D, 10: 0x409, 12: 0x1053}


class GF:
    def __init__(self, deg: int, modulus: int | None = None):
        self.deg = deg
        self.q = 1 << deg
        self.order = self.q - 1
        self.modulus = MODULI[deg] if modulus is None else modulus
        exp = [0] * (2 * self.order)
        x = 1
        for i in range(self.order):
            exp[i] = x
            x <<= 1
            if x & self.q:
                x ^= self.modulus
        assert x == 1, "2 is not primitive for this modulus"
        for i in range(self.order, 2 * self.order):
            exp[i] = exp[i - self.order]
        self.exp = exp
        log = [0] * self.q
        for i in range(self.order):
            log[exp[i]] = i
        self.log = log

    def mul(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return self.exp[self.log[a] + self.log[b]]

    def inv(self, a: int) -> int:
        if a == 0:
            return 0
        return self.exp[(self.order - self.log[a]) % self.order]

    def div(self, a: int, b: int) -> int:
        assert b != 0
        if a == 0:
            return 0
        return self.exp[(self.log[a] - self.log[b]) % self.order]

    def pow(self, a: int, e: int) -> int:
        if a == 0:
            return 0 if e else 1
        return self.exp[(self.log[a] * e) % self.order]

    def alpha(self, e: int) -> int:
        return self.exp[e % self.order]

    def sqrt(self, a: int) -> int:
        return self.pow(a, self.q // 2)


def ptrim(p):
    p = list(p)
    while p and p[-1] == 0:
        p.pop()
    return p


def padd(a, b):
    n = max(len(a), len(b))
    out = [0] * n
    for i, v in enumerate(a):
        out[i] ^= v
    for i, v in enumerate(b):
        out[i] ^= v
    return out


def pmul(F: GF, a, b):
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    out[i + j] ^= F.mul(x, y)
    return out


def pscale(F: GF, c, a):
    return [F.mul(c, x) for x in a]


def peval(F: GF, p, x):
    acc = 0
    for c in reversed(p):
        acc = F.mul(acc, x) ^ c
    return acc


def pdivmod(F: GF, a, b):
    a = list(a)
    b = ptrim(b)
    db = len(b) - 1
    assert db >= 0
    ilc = F.inv(b[-1])
    if len(a) <= db:
        return [], a
    q = [0] * (len(a) - db)
    for i in range(len(a) - 1, db - 1, -1):
        if a[i]:
            c = F.mul(a[i], ilc)
            q[i - db] = c
            for j in range(db + 1):
                if b[j]:
                    a[i - db + j] ^= F.mul(c, b[j])
    return q, a[:db]


def pderiv(p):
    return [p[i] if i % 2 == 1 else 0 for i in range(1, len(p))]


def pinvmod(F: GF, a, m):
    """Inverse of a modulo m (None if not coprime)."""
    r0, r1 = ptrim(m), ptrim(a)
    t0, t1 = [], [1]
    if not r1:
        return None
    _, r1 = pdivmod(F, r1, r0)
    r1 = ptrim(r1)
    while r1:
        q, r = pdivmod(F, r0, r1)
        r0, r1 = r1, ptrim(r)
        t0, t1 = t1, ptrim(padd(t0, pmul(F, q, t1)))
    if len(r0) != 1:
        return None
    _, t0 = pdivmod(F, t0, m) if len(t0) >= len(ptrim(m)) else ([], t0)
    return ptrim(pscale(F, F.inv(r0[0]), t0))


def sample(m: int, n: int, deg: int, num: int, seed: int):
    """Draw official-distribution shots (syndromes, masks, phases, errors)."""
    from dqi.verify_submission_dqi import FieldTables, ProblemSpecDQI, optimal_dqi_weights
    import kickmix as km
    spec = ProblemSpecDQI.benchmark_instance(m=m, n=n, degree=deg, num_shots=num)
    tables = FieldTables(km.GF2Field(deg))
    probs = optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    rng = np.random.default_rng(seed)
    max_value = (1 << deg) - 1
    weights = rng.choice(len(probs), size=num, p=probs)
    out = []
    for s in range(num):
        k = int(weights[s])
        pos = rng.choice(m, size=k, replace=False).tolist()
        vals = rng.integers(1, max_value, size=k, endpoint=True).tolist()
        out.append(dict(zip(pos, vals)))
    return out


def syndromes(F: GF, err: dict, n: int):
    S = [0] * n
    for p, v in err.items():
        for i in range(n):
            S[i] ^= F.mul(v, F.alpha((i + 1) * p))
    return S
