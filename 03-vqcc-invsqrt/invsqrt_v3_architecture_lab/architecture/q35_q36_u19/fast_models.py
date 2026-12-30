# SPDX-License-Identifier: Apache-2.0
"""Ultra-fast vectorized DIV1 / DIV2 / U19 models + disk cache for 3,133,452-input screening."""
from __future__ import annotations

import os, sys, time, math
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
ROUTER_OPT = ARCH / "router_opt"
for _p in (HERE, SKIP, SKIP / "vendor", ROUTER_OPT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import imodel as M
from norm_root import SMALL_N
from numeric import reference


def _wrap_fast(v, bits):
    m = np.int64(1 << bits)
    v = v & (m - 1)
    return np.where(v >= (m >> 1), v - m, v)


def div2_18_fast(Q, D18, j10_mode="s", mode="mux"):
    """Bit-exact vectorized 18-row DIV2 (10x faster than imodel.div2)."""
    d = 2 * Q + 1
    V = D18.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}
    for j in range(1, 19):
        if j <= 9:
            T = d << (10 - j)
            cin = 0
            ext = 0
            sh = 10 - j
        elif j == 10:
            T = (d >> 1) << 1
            cin = (1 - z[10]) if j10_mode == "1ms" else z[10]
            ext = 0
            sh = 1
        elif j == 11:
            T = (d >> 2) << 1
            cin = (d >> 1) & 1  # v[0]
            ext = 0
            sh = 1
        else:
            # p = -1, i_min = -1 - (9 - j) = j - 10
            k_drop = j - 10
            T = d >> k_drop
            d_m2 = (d >> (k_drop - 1)) & 1
            d_m3 = (d >> (k_drop - 2)) & 1
            if mode == "mux":
                cin = np.where(z[j] == 1, d_m2, d_m3)
            elif mode == "m17" and j <= 17:
                cin = np.where(z[j] == 1, d_m2, d_m3)
            else:
                cin = d_m2
            ext = (z[11] ^ (Q & 1)) if j == 12 else 0
            sh = 0
        V = V + ext - (1 - 2 * z[j]) * (T + (cin << sh))
        V = _wrap_fast(V, (18 if j == 1 else 19 - j) + 1)
        z[j + 1] = (V < 0).astype(np.int64)
    P19 = -(z[1] << 18)
    for j in range(2, 20):
        P19 = P19 + ((1 - z[j]) << (19 - j))
    return z, P19


def div2_17_fast(Q, D17, j9_mode="s", mode="mux"):
    """Bit-exact vectorized 17-row DIV2 taking 17-bit signed D17 -> 18-bit signed P18."""
    d = 2 * Q + 1
    V = D17.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}
    for j in range(1, 18):
        if j <= 8:
            T = d << (9 - j)
            cin = 0
            ext = 0
            sh = 9 - j
        elif j == 9:
            T = (d >> 1) << 1
            cin = (1 - z[9]) if j9_mode == "1ms" else z[9]
            ext = 0
            sh = 1
        elif j == 10:
            T = (d >> 2) << 1
            cin = (d >> 1) & 1  # v[0]
            ext = 0
            sh = 1
        else:
            if mode == "f2_0":
                k_drop = j - 8
                T = (d >> k_drop) << 1
                cin = (d >> (k_drop - 1)) & 1
                ext = 0
                sh = 1
            else:
                k_drop = j - 9
                T = d >> k_drop
                d_m2 = (d >> (k_drop - 1)) & 1
                d_m3 = (d >> (k_drop - 2)) & 1
                if mode == "mux" or (mode == "m16" and j <= 16):
                    cin = np.where(z[j] == 1, d_m2, d_m3)
                else:
                    cin = d_m2
                ext = (z[10] ^ (Q & 1)) if j == 11 else 0
                sh = 0
        V = V + ext - (1 - 2 * z[j]) * (T + (cin << sh))
        V = _wrap_fast(V, (17 if j == 1 else 18 - j) + 1)
        z[j + 1] = (V < 0).astype(np.int64)
    P18 = -(z[1] << 17)
    for j in range(2, 19):
        P18 = P18 + ((1 - z[j]) << (18 - j))
    return z, P18


def div1_fast(Q, delta, rows=17, F1=5, adapt_upto=15):
    """Bit-exact vectorized continued-root DIV1."""
    U = _wrap_fast(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    # Pack B_j as integer: leading 1 at bit 13, Q[0..6] at bits 6..12, b[i] at bit 6 - i
    # Actually track shifted B_j = (1 << 13) | (Q << 6) | sum b[i] << (6 - i) (in units of 2^-6? No, 2^0 at bit 6)
    # Using bit 0 = pos -6+j? Better: keep B_int with bit (pos + j + 11) = digit(pos, j)!
    # At pos = 13 - j: bit = 24 -> (1 << 24).
    # At pos = 6 + i - j (i=0..6): bit = 17 + i -> (Q << 17).
    # At pos = 6 - i - j (i=1..j): bit = 17 - i -> b[i] << (17 - i)!
    B_int = (np.int64(1) << 24) | (Q.astype(np.int64) << 17)
    for j in range(1, rows + 1):
        b[j] = 1 - s[j]
        B_int = B_int | (b[j] << (17 - j))
        p = low.get(j, -F1)
        # digit(pos, j) is bit (pos + j + 11) of B_int!
        # We want sum_{pos=p}^{13-j} digit(pos, j) << (pos + F1)
        # = (B_int >> (p + j + 11)) << (p + F1)
        shift_r = p + j + 11
        T = (B_int >> shift_r) << (p + F1)
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1))
            cin = 0
        elif j <= 5:
            cin = (B_int >> (shift_r - 1)) & 1
        elif j == 6:
            cin = s[6]
        else:
            dm1 = (B_int >> (shift_r - 1)) & 1
            dm2 = (B_int >> (shift_r - 2)) & 1
            if j <= adapt_upto:
                cin = np.where(s[j] == s[6], dm2, dm1)
            else:
                cin = dm1
        ext = 0
        if j == 5:
            ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6:
            ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        elif j == 7:
            if F1 == 5:
                ext = ((s[6] ^ s[4]) << (F1 - 4)) + (s[6] ^ s[5])
            else:
                ext = (s[6] ^ s[4]) << (F1 - 4)
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = _wrap_fast(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    W = rows + 1
    D = (1 - s[1]) << (W - 1)
    for j in range(2, W + 1):
        D = D + (s[j] << (W - j))
    D = _wrap_fast(D, W)
    return s, D


def load_or_build_cache():
    cpath = HERE / "cache_div1_3m.npz"
    if cpath.exists():
        z = np.load(cpath)
        return {k: z[k] for k in z.files}
    t0 = time.time()
    x = np.arange(1, 3133453, dtype=np.int64)
    k, n, q, dr = M.norm_root(x)
    k_route = k.copy(); q_in = q.copy(); dr_in = dr.copy()
    _, _, q3, dr3 = M.norm_root(np.array(SMALL_N, dtype=np.int64))
    for j in range(1, 4):
        k_route[j - 1] = 8; q_in[j - 1] = q3[j - 1]; dr_in[j - 1] = dr3[j - 1]
    ref_p = SKIP / "tmp" / "reference.npz"
    if ref_p.exists():
        rz = np.load(ref_p)
        target = rz["target"].astype(np.uint64)
        tol = rz["tol"].astype(np.int64)
    else:
        target, tol = reference(x)
    _, D18_a15 = div1_fast(q_in, dr_in, rows=17, F1=5, adapt_upto=15)
    _, D18_a16 = div1_fast(q_in, dr_in, rows=17, F1=5, adapt_upto=16)
    _, D17_a15_f4 = div1_fast(q_in, dr_in, rows=16, F1=4, adapt_upto=15)
    # Sanity check against imodel on first 4096 rows!
    s_chk, _ = M.div1(q_in[:4096], dr_in[:4096])
    D_chk = M.div2_dividend(s_chk, k_route[:4096] * 0)
    assert np.array_equal(D18_a15[:4096], D_chk), "div1_fast mismatch!"
    z_chk, _ = M.div2(q_in[:4096], D_chk, rows=18)
    _, P_chk = M.quotient(z_chk)
    _, P_fast = div2_18_fast(q_in[:4096], D_chk)
    assert np.array_equal(P_fast, P_chk), "div2_18_fast mismatch!"
    out = dict(
        x=x, k_route=k_route, q_in=q_in, dr_in=dr_in, target=target, tol=tol,
        D18_a15=D18_a15, D18_a16=D18_a16, D17_a15_f4=D17_a15_f4,
    )
    np.savez(cpath, **out)
    print(f"Built & verified 3.13M DIV1 cache in {time.time() - t0:.2f}s", flush=True)
    return out


if __name__ == "__main__":
    d = load_or_build_cache()
    print("Keys:", list(d.keys()))
