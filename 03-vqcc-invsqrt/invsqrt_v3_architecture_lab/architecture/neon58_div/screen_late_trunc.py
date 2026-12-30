import sys, math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "fusion36"))
sys.path.insert(0, str(ROOT / "fusion36" / "vendor"))

import imodel
from folded import correction
from idle import adjusted
from router import observable
from exception import offset
from numeric import reference
from vendor.norm_root import SMALL_N

N_FULL = 3133452
rng = np.random.default_rng(42)
x_init = np.unique(np.r_[
    np.arange(1, 2049, dtype=np.int64),
    rng.integers(1, N_FULL + 1, 20000, dtype=np.int64),
    [4**j + d for j in range(1, 11) for d in (-2, -1, 0, 1, 2)],
])
x_init = x_init[(x_init >= 1) & (x_init <= N_FULL)]

# Precompute norm_root + reference once on x_init!
k0, _, q0, dr0 = imodel.norm_root(x_init)
q_in = q0.copy(); dr_in = dr0.copy(); k_route = k0.copy()
_, _, q3, dr3 = imodel.norm_root(np.array(SMALL_N, dtype=np.int64))
for j in range(1, 4):
    m = x_init == j
    if np.any(m):
        k_route[m] = 8; q_in[m] = q3[j - 1]; dr_in[m] = dr3[j - 1]
target_init, tol_init = reference(x_init)
off_init = offset(x_init).astype(np.uint64) << 61
h_cor = correction()
mask = 8589934562
inv = np.array([(mask >> j) & 1 for j in range(33)], dtype=np.float64)
constant = float(((1 << 33) - mask) << 28)

def run_div1_custom(q_a, dr_a, k_a, mux_stop=15, drop_rm5_at=99):
    """mux_stop: last j using mux (default 15, j=16,17 use dig(-6)).
       drop_rm5_at: first j where r[-5] is dropped (F1 switches from 5 to 4, using dig(-5) or mux(-6,-5))."""
    F1 = 5
    U = imodel._wrap(dr_a.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    def dig(pos, j):
        if pos == 13 - j: return np.ones_like(U)
        i = pos - 6 + j
        if 0 <= i <= 6: return (q_a >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j: return b[i]
        return np.zeros_like(U)
    for j in range(1, 18):
        b[j] = 1 - s[j]
        p = low.get(j, -F1)
        if j >= drop_rm5_at:
            p = -4
            # Clear bit -5 (bit 0 of U) when dropping!
            if j == drop_rm5_at:
                U = U & ~1
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (dig(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5:
            cin = dig(p - 1, j)
        elif j == 6:
            cin = s[6]
        elif j >= drop_rm5_at:
            if j <= mux_stop:
                cin = np.where(s[j] == s[6], dig(-6, j), dig(-5, j))
            else:
                cin = dig(-5, j)
        elif j <= mux_stop:
            cin = np.where(s[j] == s[6], dig(-7, j), dig(-6, j))
        else:
            cin = dig(-6, j)
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        elif j == 7:
            ext = ((s[6] ^ s[4]) << (F1 - 4)) + (0 if drop_rm5_at <= 7 else (s[6] ^ s[5]))
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = imodel._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    v = (1 - s[1]) << 17
    for j in range(2, 18): v = v + (s[j] << (18 - j))
    v = v + s[18]
    return imodel._wrap(v ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_a - 7)], 18)

def run_div2_custom(q_a, D_a, mux_stop2=18):
    """mux_stop2: last j using mux (default 18). For j > mux_stop2, use dig(p-1, j)."""
    V = D_a.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}
    def d2_digit(pos, j):
        i = pos - (9 - j)
        if i == 0 or i == 8: return np.ones_like(V)
        if 1 <= i <= 7: return (q_a >> (i - 1)) & 1
        return np.zeros_like(V)
    for j in range(1, 19):
        p = (9 - j) if j <= 9 else (0 if j <= 11 else -1)
        T = np.zeros_like(V)
        for pos in range(p, 19):
            T = T + (d2_digit(pos, j) << (pos + 1))
        if j <= 9: cin = 0
        elif j == 10: cin = z[j]
        elif j == 11: cin = d2_digit(-1, j)
        elif j <= mux_stop2: cin = np.where(z[j] == 1, d2_digit(p - 1, j), d2_digit(p - 2, j))
        else: cin = d2_digit(p - 1, j)
        ext = (z[11] ^ (q_a & 1)) if j == 12 else 0
        V = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
        V = imodel._wrap(V, (18 if j == 1 else 19 - j) + 1)
        z[j + 1] = (V < 0).astype(np.int64)
    return imodel.quotient(z)[1]

def test_cfg(mux_stop1, drop_rm5_at, mux_stop2, label):
    D = run_div1_custom(q_in, dr_in, k_route, mux_stop=mux_stop1, drop_rm5_at=drop_rm5_at)
    P = run_div2_custom(q_in, D, mux_stop2=mux_stop2)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    if u.min() < -524288 or u.max() >= 524288:
        print(f"[{label:35s}] u OUT OF RANGE")
        return
    y, _ = adjusted(q_in, u, k_route)
    w = observable(y, k_route)
    err = ((w.astype(np.uint64) << 28) + off_init - target_init).view(np.int64).astype(np.float64)
    A = ((w[:, None] >> np.arange(33)) & 1).astype(np.float64)
    S_A = A - inv; S_e = err + constant; S_tol = tol_init.astype(np.float64)
    idx = np.arange(4000)
    active_A = S_A[idx]; active_e = S_e[idx]; active_tol = S_tol[idx]
    c_obj = np.zeros(34); c_obj[-1] = -1.0
    bounds = [(-1e12, 1e12)] * 33 + [(-1e13, 1e13)]
    for _ in range(8):
        A_ub = np.vstack([np.column_stack([active_A, np.ones(len(active_A))]),
                          np.column_stack([-active_A, np.ones(len(active_A))])])
        b_ub = np.r_[active_tol - active_e, active_tol + active_e]
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        d = res.x[:33]; m_lp = res.x[-1]
        slack = S_tol - np.abs(S_e + S_A @ d)
        worst_idx = np.argsort(slack)[:300]
        min_s = float(slack[worst_idx[0]])
        if min_s >= m_lp - 1e4: break
        active_A = np.vstack([active_A, S_A[worst_idx]])
        active_e = np.r_[active_e, S_e[worst_idx]]
        active_tol = np.r_[active_tol, S_tol[worst_idx]]
    print(f"[{label:35s}] margin_22k = {min_s:14.1f}  PASS={min_s > 0}")

test_cfg(15, 99, 18, "BASE (m1=15, no drop, m2=18)")
test_cfg(14, 99, 18, "DIV1 m1=14 (drop j15 mux)")
test_cfg(13, 99, 18, "DIV1 m1=13 (drop j14,15 mux)")
test_cfg(12, 99, 18, "DIV1 m1=12 (drop j13-15 mux)")
test_cfg(15, 16, 18, "DIV1 drop r[-5] at j=16")
test_cfg(15, 15, 18, "DIV1 drop r[-5] at j=15")
test_cfg(15, 14, 18, "DIV1 drop r[-5] at j=14")
test_cfg(15, 13, 18, "DIV1 drop r[-5] at j=13")
test_cfg(15, 12, 18, "DIV1 drop r[-5] at j=12")
test_cfg(15, 99, 17, "DIV2 m2=17 (j18 no mux)")
test_cfg(15, 99, 16, "DIV2 m2=16 (j17,18 no mux)")
test_cfg(15, 99, 15, "DIV2 m2=15 (j16-18 no mux)")
test_cfg(14, 99, 17, "DIV1 m1=14 + DIV2 m2=17")
test_cfg(13, 99, 17, "DIV1 m1=13 + DIV2 m2=17")
test_cfg(14, 15, 17, "DIV1 m1=14,drop@15 + DIV2 m2=17")
test_cfg(14, 14, 17, "DIV1 m1=14,drop@14 + DIV2 m2=17")
