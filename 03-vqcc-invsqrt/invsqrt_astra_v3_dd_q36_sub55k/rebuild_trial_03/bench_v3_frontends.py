# SPDX-License-Identifier: Apache-2.0
# Local adaptation for this 36-wire generator. See NOTICE.
#!/usr/bin/env python3
"""Adapted V3 circuit-generation utilities. See NOTICE for provenance."""
import gc
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(WORK / "v155_src/srcM"))
import imodel


MAX_X = 3133452
M64 = float(1 << 64)


def load_base():
    zc = np.load(WORK / "m6_full_cache.npz")
    tgt = zc["tgt"].astype(np.uint64)
    tol = zc["tol"].astype(np.float64)
    zcr = np.load(WORK / "m7_cr_cache.npz")
    Q = zcr["Q"].astype(np.int64)
    k = zcr["k"].astype(np.int64)
    P19_cr = zcr["P19"].astype(np.int64)
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    n = xs << (2 * k)
    d = 2 * Q + 1
    delta = n - 16 * d * d
    return xs, k, Q, d, delta, P19_cr, tgt, tol


def div1_dd_s5(Q, delta, F1=4, rows=18):
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}
    def digit(pos, j):
        i = pos - (6 - j)
        if i == 0 or i == 8: return np.ones_like(Q)
        if 1 <= i <= 7: return (Q >> (i - 1)) & 1
        return np.zeros_like(Q)
    for j in range(1, rows + 1):
        p = max(6 - j, -F1)
        hi_pos = 15 - j
        T = np.zeros_like(U)
        for pos in range(p, hi_pos):
            T += digit(pos, j) << (pos + F1)
        if 6 - j >= -F1: cin = 0
        elif 6 - j == -F1 - 1: cin = s[j]
        else: cin = np.where(s[j] == 1, digit(p - 1, j), digit(p - 2, j))
        U = imodel._wrap(U - (1 - 2 * s[j]) * (T + (cin << (p + F1))), hi_pos + F1 + 1)
        s[j + 1] = (U < 0).astype(np.int64)
    return s


def div2_19b_s8(Q, D19, F2=1, rows=18):
    V = D19.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}
    def digit(pos, j):
        i = pos - (9 - j)
        if i == 0 or i == 8: return np.ones_like(Q)
        if 1 <= i <= 7: return (Q >> (i - 1)) & 1
        return np.zeros_like(Q)
    for j in range(1, rows + 1):
        p = max(9 - j, -F2)
        hi_pos = 18 - j
        T = np.zeros_like(V)
        for pos in range(p, hi_pos):
            T += digit(pos, j) << (pos + F2)
        if 9 - j >= -F2: cin = 0
        elif 9 - j == -F2 - 1: cin = z[j]
        else: cin = np.where(z[j] == 1, digit(p - 1, j), digit(p - 2, j))
        V = imodel._wrap(V - (1 - 2 * z[j]) * (T + (cin << (p + F2))), hi_pos + F2 + 1)
        z[j + 1] = (V < 0).astype(np.int64)
    return z


def signed_z(P, hi=19):
    Pu = P & ((1 << 19) - 1)
    z = [None, ((Pu >> 18) & 1).astype(np.int64)]
    for j in range(2, hi + 1):
        z.append((1 - ((Pu >> (19 - j)) & 1)).astype(np.int64))
    return z


def eval_t12_dd(P, Sm, Sh, cb, off):
    z = signed_z(P, 12)
    N0 = (2 * P) & ((1 << 20) - 1)
    T0 = (N0 >> 8) & 1
    acc4 = np.zeros_like(P, dtype=np.int64)
    for i in range(1, 13):
        for j in range(i + 1, 13):
            pij = 1 - (z[i] ^ z[j])
            if i + j <= Sm: acc4 += pij << (15 - i - j)
            if i + j <= Sh: acc4 += pij << (14 - i - j)
    sh = 19 - cb
    Bc = ((P >> sh) << sh) + (1 << (sh - 1))
    tc = -Bc.astype(np.float64) / (1 << 25)
    c34_4 = np.floor((1 << 29) * (-0.3125 * tc**3 + (35.0 / 128.0) * tc**4) + 0.5).astype(np.int64)
    C_raw = (acc4 + c34_4 + 2) >> 2
    t = -P.astype(np.float64) / (1 << 25)
    C_id = (1 << 27) * (0.375 * t**2 - 0.3125 * t**3 + (35.0 / 128.0) * t**4)
    mb = int(round(float(np.mean(C_id - C_raw))))
    C = C_raw + mb + off
    return (C & ~1) | T0, mb


def eval_bit7_cr(P, cb=5, off=0):
    z = signed_z(P, 13)
    def p(i, j): return 1 - (z[i] ^ z[j])
    wa1 = p(4, 9) + (p(3, 9) << 1) + (p(2, 9) << 2) + (p(1, 9) << 3)
    wa2 = p(3, 10) + (p(2, 10) << 1) + (p(1, 10) << 2)
    wa3 = p(2, 11) + (p(1, 11) << 1) + p(1, 12)
    h5 = p(5, 9) + p(4, 10) + p(3, 11) + p(2, 12) + p(1, 13)
    D_za = wa1 + wa2 + wa3 + ((h5 + 1) >> 1)
    zb_pairs = np.zeros_like(P, dtype=np.int64)
    for i in range(1, 8):
        for j in range(i + 1, 9):
            if i + j <= 13:
                zb_pairs += p(i, j) << (13 - i - j)
    sh = 19 - cb
    Pc = ((P >> sh) << sh) + (1 << (sh - 1))
    cube_v = np.floor((Pc.astype(np.float64) ** 3) / (2.0 ** 51) + 0.5 * p(6, 8) + 0.5).astype(np.int64)
    tcr = -P.astype(np.float64) / (1 << 26)
    C_id = (1 << 27) * (tcr**2 - tcr**3)
    sum_w = sum(1 << (13 - i - j) for i in range(1, 14) for j in range(i + 1, 14) if i + j <= 13)
    D_zb0 = zb_pairs + cube_v + (2048 - sum_w - 3)
    mb = int(round(float(np.mean(C_id - (D_za + D_zb0)))))
    return D_za + D_zb0 + mb + off, mb


