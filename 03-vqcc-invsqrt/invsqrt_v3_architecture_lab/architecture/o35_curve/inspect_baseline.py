# SPDX-License-Identifier: Apache-2.0
"""Baseline diagnostics on council58/p0.npy and council58/base.npy (read-only).
Measures exact P distribution, ideal U - 2P, DIV1+DIV2 error, and U-ULP tolerance budget.
"""
import os, sys, json, math, time
for e in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[e] = "1"

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))

import explore_short as E
import test_centered as T
import test_breakthrough as TB
from verify_a1_pass import binom_cubic_a1_m6_7bit

N = 3133452

def main():
    t0 = time.perf_counter()
    p0 = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    base = np.load(COUNCIL / "base.npy", mmap_mode="r")
    print("p0:", p0.shape, p0.dtype)
    print("base:", base.shape, base.dtype)

    p = p0["p"].astype(np.int64)
    q = p0["q"].astype(np.int64)
    k = p0["k"].astype(np.int64)
    ref = base["ref"]
    tol = base["tol"]

    print(f"P range: [{p.min()}, {p.max()}] (20b signed: [{-(1<<19)}, {(1<<19)-1}])")
    print(f"q range: [{q.min()}, {q.max()}], k range: [{k.min()}, {k.max()}]")
    print(f"tol range: [{tol.min()}, {tol.max()}]")

    # Compute exact theoretical t and U_exact for x >= 4:
    # For x >= 4: n = x << (2*k), c = (2*q + 1) << 3, t = (c - sqrt(n)) / c
    xs = np.arange(1, N + 1, dtype=np.int64)
    mask4 = xs >= 4
    n = np.empty(N, dtype=np.int64)
    n[mask4] = xs[mask4] << (2 * k[mask4])
    # small_n from council58 SPECS[0]:
    specs = json.loads((SHORT / "a1_champions_3133452.json").read_text())
    sn0 = specs[0]["small_n"]
    for i in range(3):
        n[i] = sn0[i]

    c = (2 * q + 1) * 8.0
    t_ex = (c - np.sqrt(n.astype(np.float64))) / c
    p_ex = (1 << 26) * t_ex
    u_ex = (1 << 27) * (c / np.sqrt(n.astype(np.float64)) - 1.0)
    f_ex = u_ex - 2.0 * p_ex  # exact 2^27 * t^2 / (1 - t)
    f_needed = u_ex - 2.0 * p  # what f(P) would ideally be to zero out DIV1+DIV2 error too!
    dp_err = p - p_ex  # DIV1 + DIV2 + scale-fold error in P

    print(f"t_ex range: [{t_ex.min():.8f}, {t_ex.max():.8f}] (1/128 = {1/128:.8f})")
    print(f"f_ex range: [{f_ex.min():.3f}, {f_ex.max():.3f}]")
    print(f"2*(P - P_ex) on x>=4: min={2*dp_err[mask4].min():.3f}, max={2*dp_err[mask4].max():.3f}, "
          f"std={2*dp_err[mask4].std():.3f}, q01={np.quantile(2*dp_err[mask4], 0.001):.3f}, "
          f"q999={np.quantile(2*dp_err[mask4], 0.999):.3f}")
    # Also exclude k>=8 where scale fold xor's P[0..1]
    m_normal = mask4 & (k <= 7)
    print(f"2*(P - P_ex) on k<=7: min={2*dp_err[m_normal].min():.3f}, max={2*dp_err[m_normal].max():.3f}, "
          f"std={2*dp_err[m_normal].std():.3f}, mean={2*dp_err[m_normal].mean():.3f}")
    print(f"2*(P - P_ex) on k>=8: min={2*dp_err[~m_normal].min():.3f}, max={2*dp_err[~m_normal].max():.3f}")

    # Compare baseline council58 S(T)+min(C(T),60) vs f_ex:
    t_grid = np.arange(-8192, 8192, dtype=np.int64)
    sq = TB.ho_folded_square_precise(t_grid, 14, 15, frac_bits=1)
    c3 = binom_cubic_a1_m6_7bit(t_grid, 6)
    f_base = ((sq + np.minimum(c3, 60) + 1) & ~1) + (t_grid & 1)
    f_b_vals = f_base[(p >> 6) + 8192]
    diff_f = f_b_vals - f_ex
    diff_u = (2 * p + f_b_vals) - u_ex
    print(f"baseline f_base - f_ex: min={diff_f.min():.3f}, max={diff_f.max():.3f}, std={diff_f.std():.3f}")
    print(f"baseline U - U_ex (k<=7): min={diff_u[m_normal].min():.3f}, max={diff_u[m_normal].max():.3f}, "
          f"mean={diff_u[m_normal].mean():.3f}, std={diff_u[m_normal].std():.3f}")
    print(f"baseline U - U_ex (all):  min={diff_u.min():.3f}, max={diff_u.max():.3f}")
    # Check U range and H range:
    u_b = 2 * p + f_b_vals
    d = 2 * q + 1
    h_b = ((1 << 27) + u_b) // (d << 15)
    print(f"baseline U range: [{u_b.min()}, {u_b.max()}], H range: [{h_b.min()}, {h_b.max()}]")
    # How much headroom does H in [16, 31] have on U?
    # H = floor((2^27 + U) / (d << 15)).
    # For H >= 16: 2^27 + U >= 16 * d * 2^15 = d * 2^19. Max d is 255 -> 255*2^19 = 133,693,440 < 2^27 = 134,217,728 (diff = 524,288!)
    # Wait: let's check min(2^27 + U - 16*d*2^15) and max(32*d*2^15 - 1 - (2^27 + U))
    low_headroom = (1 << 27) + u_b - (16 * d << 15)
    high_headroom = (32 * d << 15) - 1 - ((1 << 27) + u_b)
    print(f"H>=16 headroom on U: min={low_headroom.min()} (at q={q[low_headroom.argmin()]}, P={p[low_headroom.argmin()]})")
    print(f"H<=31 headroom on U: min={high_headroom.min()} (at q={q[high_headroom.argmin()]}, P={p[high_headroom.argmin()]})")
    # Check max P and min P by q:
    print(f"Time: {time.perf_counter()-t0:.2f}s")

if __name__ == "__main__":
    main()
