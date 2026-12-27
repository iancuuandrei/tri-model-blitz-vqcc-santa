# SPDX-License-Identifier: Apache-2.0
"""Verify k=9 alt_g2=d5 (y[23]) full-domain LP margin for r=0 5-CSWAP cut (-1.00 T)."""
import numpy as np
from numeric import main, reference
from folded import correction
from exception import adjust_pre_div2, offset
from router import observable
from angles import fit

base = fit()
print(f"base margin: {base['margin']}, charge: {base['charge']:.6f}")
x9 = np.arange(4, 16, dtype=np.int64)
k9, q9, p9, _, _ = adjust_pre_div2(x9)
y9, _ = main(q9, 2 * p9 + correction()[(p9 >> 7) + 2048])
t9, tol9 = reference(x9)
for name, alt_bits in [
    ("0 (base)", np.zeros_like(y9)),
    ("d5 (y[23])", (y9 >> 23) & 1),
    ("d1 (y[7])", (y9 >> 7) & 1),
    ("d0 (y[3])", (y9 >> 3) & 1),
]:
    w9 = observable(y9, k9)
    w9 = (w9 & ~(1 << 8)) | (alt_bits.astype(np.int64) << 8)
    A9 = (w9[:, None] >> np.arange(33)) & 1
    e9 = ((w9.astype(np.uint64) << 28) + (offset(x9).astype(np.uint64) << 61) - t9).view(np.int64)
    slack9 = tol9 - np.abs(e9 + A9 @ np.array(base["delta"], dtype=np.int64))
    print(f"  k=9 alt_g2={name:12s}: min slack = {int(slack9.min()):>14d} (base = {base['margin']})")
