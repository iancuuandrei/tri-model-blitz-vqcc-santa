# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
import numpy as np
from itertools import combinations


def spec(bits=8, depth=13, clock=4, shift=-4, phase=0, linear_low=False):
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
    if linear_low:
        assert (bits,depth,clock,shift,phase)==(8,13,4,-3,0)
        # Magnitude bins 000 to 111. Keep the two high bits of the
        # nearest integer cube, choosing g=A XOR B for its lowest bit.
        mag=(t^(t>>15))>>8
        g=((mag>>2)^(mag>>1))&1
        cub=((np.abs(cub)&-2)|g)*(1-2*(t<0).astype(np.int64))
    h = w + cub + shift
    # force parity via CNOT after addition
    h ^= (h ^ t ^ phase) & 1
    return h
