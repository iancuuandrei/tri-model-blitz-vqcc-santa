# SPDX-License-Identifier: Apache-2.0
import numpy as np
from itertools import combinations


def spec(bits=8, depth=13, clock=4, shift=-4, phase=0):
    t = np.arange(-(1 << (19 - bits)), 1 << (19 - bits), dtype=np.int64)

    def z(i):
        return (t < 0).astype(np.int64) if i == 1 else (~t >> (20 - bits - i)) & 1

    w = 2048
    for i in range(1, 21 - bits):
        for j in range(i + 1, 21 - bits):
            if i + j <= depth:
                w -= (z(i) ^ z(j)) << (13 - i - j)
    u = sum((1 - 2 * z(j)) * 2.0 ** (19 - j) for j in range(1, clock + 1))
    cub = np.rint(u**3 / 2**54).astype(np.int64)
    h = w + cub + shift
    # force parity via CNOT after addition
    h ^= (h ^ t ^ phase) & 1
    return h


def carrytest(bits, h, low=1, spec=False):
    a = 1 << bits
    p = np.arange(-262144, 262144)
    T = p * 2 >> bits
    u = p * 2 + h[T + len(h) // 2]
    ok = (u >= -(1 << 19)) & (u < 1 << 19)
    u = u[ok]
    T = T[ok]
    top = u >> bits
    c = top - T
    out = []
    for cols in range(1, 12):
        for lower in range(0, min(4, cols) + 1):
            high = cols - lower
            y = c >> low
            r = (T ^ (T >> 15)) >> (19 - bits - high)
            a1 = (((r << lower) | ((u & (a - 1)) >> (bits - lower))) << low) | (
                c & ((1 << low) - 1)
            )
            s = (top ^ (top >> 15)) >> (19 - bits - high)
            a2 = (((s << lower) | ((u & (a - 1)) >> (bits - lower))) << low) | (
                c & ((1 << low) - 1)
            )
            w = np.zeros(1 << (cols + low), int) - 99
            w[a1] = w[a2] = y
            if (w[a1] == y).all() and (w[a2] == y).all():
                if spec:
                    return high, lower, w
                out.append((high, lower, np.sum(w != -99)))
        if out:
            break
    print("carry", bits, low, h.min(), h.max(), (c.min(), c.max()), out)


if __name__ == "__main__":
    for bits in (8, 9):
        for low in (1, 2, 3):
            carrytest(bits, spec(bits), low)
    print(carrytest(8, spec(8), 1, True))
