# SPDX-License-Identifier: Apache-2.0
"""Mechanism C test: how many rotations a direct phase table of the leading term 2^k/(4d) (mod 1) would need.

A diagonal phase f(b) on n wires is realised by rotations on parities: f(b) = c_0 + sum_S c_S chi_S(b) (Walsh basis,
chi_S = XOR of the bits in S; CNOT parities are free, each nonzero c_S costs one fine rotation). We take the 7 divisor
bits v (d = 257 + 2v) and the scale k (4 bits, 0..10) and count how many Walsh terms are needed so that the truncated
table stays within a fraction of the benchmark tolerance tol = 2^-24 * 2^k / sqrt(n) >= 2^-24 * 2^k / (4d + 4).
"""
import numpy as np

def wht(a):
    a = a.astype(np.float64).copy(); h = 1
    while h < len(a):
        a = a.reshape(-1, 2 * h); x, y = a[:, :h].copy(), a[:, h:].copy()
        a[:, :h], a[:, h:] = x + y, x - y; a = a.reshape(-1); h *= 2
    return a / len(a)

v = np.arange(128); d = 257 + 2 * v
res = []
# (1) one class at a time: f_k(v) = frac(2^k / (4d)) in turns; the table is real-valued mod 1, so allow any integer
# lift: choose the lift that minimises spectral spread (here phases are < 1/2 so the identity lift is natural)
for k in range(0, 11):
    f = ((2.0 ** k) / (4.0 * d)) % 1.0
    c = wht(f)
    tol = (2.0 ** -24) * (2.0 ** k) / (4.0 * d + 4)   # per-input tolerance (turns), smallest at the top of the bin
    order = np.argsort(-np.abs(c[1:])) + 1
    # greedy: keep the largest terms until the worst-case reconstruction error is below tol/4 for every v
    H = np.array([[(-1) ** bin(i & j).count('1') for j in range(128)] for i in range(128)], dtype=np.float64)
    keep = [0]; need = None
    for nk in range(0, 128):
        if nk:
            keep.append(order[nk - 1])
        rec = H[:, keep] @ c[keep]
        err = np.abs(((rec - f + 0.5) % 1.0) - 0.5)
        if np.all(err <= tol / 4):
            need = nk; break
    res.append((k, need, float(np.max(np.abs(c[1:]))), float(tol.min())))
    print(f'k={k:2d}: rotations needed for 2^k/(4d) table within tol/4: {need}  (largest |c_S| {np.max(np.abs(c[1:])):.3e} turn, min tol {tol.min():.3e})')
# (2) joint table over (v, k) with k on 4 wires: 2^11 terms; count terms needed
vv, kk = np.meshgrid(v, np.arange(16), indexing='ij')
dd = 257 + 2 * vv
valid = kk <= 10
f = np.where(valid, ((2.0 ** np.minimum(kk, 10)) / (4.0 * dd)) % 1.0, 0.0).reshape(-1)
c = wht(f)
print('joint (v,k) table: nonzero Walsh terms above 1e-13:', int(np.sum(np.abs(c[1:]) > 1e-13)), 'of', len(c) - 1)
