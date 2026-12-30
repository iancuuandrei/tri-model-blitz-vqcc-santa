import sys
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

def run_div1_nomux(q_a, dr_a, k_a, mux_stop=15, fallback="dig_-6"):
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
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (dig(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5: cin = dig(p - 1, j)
        elif j == 6: cin = s[6]
        elif j <= mux_stop:
            cin = np.where(s[j] == s[6], dig(-7, j), dig(-6, j))
        else:
            if fallback == "dig_-6": cin = dig(-6, j)
            elif fallback == "dig_-7": cin = dig(-7, j)
            elif fallback == "0": cin = 0
            elif fallback == "1": cin = 1
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        elif j == 7: ext = ((s[6] ^ s[4]) << (F1 - 4)) + (s[6] ^ s[5])
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = imodel._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    v = (1 - s[1]) << 17
    for j in range(2, 18): v = v + (s[j] << (18 - j))
    v = v + s[18]
    return imodel._wrap(v ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_a - 7)], 18)

def run_div2_nomux(q_a, D_a, mux_stop2=18):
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

def test_m1(m1, m2=18, fb="dig_-6"):
    D = run_div1_nomux(q_in, dr_in, k_route, mux_stop=m1, fallback=fb)
    P = run_div2_nomux(q_in, D, mux_stop2=m2)
    u = 2 * P + h_cor[(P >> 7) + 2048]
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
    print(f"m1={m1:2d} m2={m2:2d} fb={fb:6s} -> margin_22k = {min_s:14.1f}  PASS={min_s > 0}")

for m1 in (15, 14, 13, 12, 11, 10, 9, 8, 7, 6):
    test_m1(m1, 18, "dig_-6")
print("--- With m2=17 (DIV2 j18 no mux) ---")
for m1 in (12, 10, 8, 6):
    test_m1(m1, 17, "dig_-6")
print("--- Try fb=dig_-7 for m1=6 ---")
test_m1(6, 18, "dig_-7")
test_m1(6, 17, "dig_-7")
