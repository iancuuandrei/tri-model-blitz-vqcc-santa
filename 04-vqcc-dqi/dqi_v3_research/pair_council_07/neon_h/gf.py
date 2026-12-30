# SPDX-License-Identifier: Apache-2.0
"""Self-contained GF(4096) (modulus 0x1053) and polynomial reference helpers for neon_h."""
import numpy as np

MOD = 0x1053

def mul_plain(a, b):
    v = 0
    while b:
        if b & 1:
            v ^= a
        b >>= 1
        a = (a << 1) ^ (MOD if a & 2048 else 0)
    return v

EXP = [1]
for _ in range(4094):
    EXP.append(mul_plain(EXP[-1], 2))
assert len(set(EXP)) == 4095 and mul_plain(EXP[-1], 2) == 1
LOG = [0] * 4096
for _i, _u in enumerate(EXP):
    LOG[_u] = _i
EXP2 = EXP + EXP

EXP_NP = np.array(EXP2, dtype=np.uint16)
LOG_NP = np.array(LOG, dtype=np.uint16)
INV_NP = np.array([0] + [EXP[4095 - LOG[x]] if x != 1 else 1 for x in range(1, 4096)], dtype=np.uint16)
FROB_NP = [np.array([EXP[(LOG[x] * (1 << p)) % 4095] if x else 0 for x in range(4096)], dtype=np.uint16) for p in range(12)]

def mul(a, b):
    return EXP2[LOG[a] + LOG[b]] if (a and b) else 0

def inv(a):
    assert a != 0
    return 1 if a == 1 else EXP[4095 - LOG[a]]

def power(a, k):
    if a == 0:
        return 1 if k == 0 else 0
    return EXP[(LOG[a] * k) % 4095]

def vm(x, y):
    return EXP_NP[LOG_NP[x] + LOG_NP[y]] * ((x != 0) & (y != 0))

def moments_from_pairs(rows):
    x = rows[:, :35]
    t = rows[:, 35:].copy()
    s = np.empty((len(rows), 70), dtype=np.uint16)
    for i in range(70):
        s[:, i] = np.bitwise_xor.reduce(t, axis=1)
        t = vm(x, t)
    return s

def rational_from_pairs(rows):
    """Return N (deg<35, ascending 0..34) and D (monic deg 35, ascending 0..34)."""
    n = len(rows)
    d = [np.ones(n, dtype=np.uint16)]
    f = [np.zeros(n, dtype=np.uint16)]
    zero = np.zeros(n, dtype=np.uint16)
    for j in range(34, -1, -1):
        a, b = rows[:, j], rows[:, 35 + j]
        f = [vm(a, v) ^ u ^ vm(b, c) for v, u, c in zip(f, [zero] + f, d)] + [zero]
        d = [vm(a, v) ^ u for v, u in zip(d + [zero], [zero] + d)]
    assert np.all(d[-1] == 1) and not f[-1].any()
    return np.stack(f[:-1], axis=1), np.stack(d[:-1], axis=1)
