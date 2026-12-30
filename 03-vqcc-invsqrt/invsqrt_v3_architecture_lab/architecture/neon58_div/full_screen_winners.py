import sys, math, time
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
from scale import cols, low_carries, projection, _fi_from_masks, PRE_FI, PRE_NINE, PRE_EIGHT, POST_Q1, POST_Q2_STUMP, _mask_eval

N_FULL = 3133452
h_cor = correction()
mask = 8589934562
inv = np.array([(mask >> j) & 1 for j in range(33)], dtype=np.float64)
constant = float(((1 << 33) - mask) << 28)

def run_div1_nomux(q_a, dr_a, k_a, mux_stop=15):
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
            cin = dig(-6, j)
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

def check_scale_255(m1, m2):
    x255 = np.arange(1, 256, dtype=np.int64)
    k0, _, q0, dr0 = imodel.norm_root(x255)
    q_in = q0.copy(); dr_in = dr0.copy(); k_route = k0.copy()
    _, _, q3, dr3 = imodel.norm_root(np.array(SMALL_N, dtype=np.int64))
    for j in range(1, 4):
        q_in[j - 1] = q3[j - 1]; dr_in[j - 1] = dr3[j - 1]; k_route[j - 1] = 8
    D_in = run_div1_nomux(q_in, dr_in, k_route, mux_stop=m1)
    P = run_div2_nomux(q_in, D_in, mux_stop2=m2)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    y, r = adjusted(q_in, u, k_route)
    v = q_in - 128
    pre = cols(D_in & ((1 << 18) - 1), 18) + cols(v, 7)
    pre += low_carries(pre)
    post = cols(y, 25) + cols(v, 3) + cols(r, 2)
    fi = _fi_from_masks(len(pre), PRE_FI)
    hi = projection(pre, fi)
    ok_fi = bool(np.array_equal(hi[:63], (k_route[:63] != 9).astype(int)))
    X_pre = np.column_stack([np.ones(255, dtype=np.int64)] + pre)
    a, b = PRE_NINE
    l, w, p, q, rr = PRE_EIGHT
    g9 = (1 - hi) & (_mask_eval(X_pre, a) & _mask_eval(X_pre, b))
    g8 = hi & (_mask_eval(X_pre, l) ^ (_mask_eval(X_pre, w) & (_mask_eval(X_pre, p) ^ (_mask_eval(X_pre, q) & _mask_eval(X_pre, rr)))))
    ok_pre = ok_fi and bool(np.array_equal(g9, (k_route == 9).astype(int))) and bool(np.array_equal(g8, (k_route == 8).astype(int)))
    q1 = _fi_from_masks(len(post), POST_Q1)
    X_post = np.column_stack([np.ones(255, dtype=np.int64)] + post)
    L0_b, w2_m, L0_m, La_m, Lb_m = POST_Q2_STUMP
    q2v = _mask_eval(X_post, L0_b) ^ (_mask_eval(X_post, w2_m) & (_mask_eval(X_post, L0_m) ^ (_mask_eval(X_post, La_m) & _mask_eval(X_post, Lb_m))))
    ok_post = bool(np.array_equal(projection(post, q1) & q2v, (k_route >= 8).astype(int)))
    # Also check how many of x=1..255 even differ in D_in or y!
    D_orig = run_div1_nomux(q_in, dr_in, k_route, mux_stop=15)
    P_orig = run_div2_nomux(q_in, D_orig, mux_stop2=18)
    print(f"scale_255 (m1={m1:2d}, m2={m2:2d}): dD_255={int(np.sum(D_in!=D_orig)):3d}, dP_255={int(np.sum(P!=P_orig)):3d}, ok_pre={ok_pre}, ok_post={ok_post}")
    return ok_pre, ok_post

print("=== 1. CHECK SCALE.PY 255-ROW COMPATIBILITY ===")
for m1, m2 in [(15, 18), (15, 17), (14, 18), (13, 18), (12, 18), (11, 18), (10, 18), (14, 17), (13, 17), (12, 17), (11, 17), (10, 17)]:
    check_scale_255(m1, m2)

print("\n=== 2. 120K SAMPLE LP SCREEN (INCLUDING ALL x<=4096 + WORST REGION) ===")
rng = np.random.default_rng(12345)
x_s = np.unique(np.r_[
    np.arange(1, 4097, dtype=np.int64),
    rng.integers(1, N_FULL + 1, 120000, dtype=np.int64),
])
k0, _, q0, dr0 = imodel.norm_root(x_s)
q_in = q0.copy(); dr_in = dr0.copy(); k_route = k0.copy()
_, _, q3, dr3 = imodel.norm_root(np.array(SMALL_N, dtype=np.int64))
for j in range(1, 4):
    m = x_s == j
    if np.any(m):
        k_route[m] = 8; q_in[m] = q3[j - 1]; dr_in[m] = dr3[j - 1]
t_s, tol_s = reference(x_s)
off_s = offset(x_s).astype(np.uint64) << 61

def solve_lp_120k(m1, m2):
    D = run_div1_nomux(q_in, dr_in, k_route, mux_stop=m1)
    P = run_div2_nomux(q_in, D, mux_stop2=m2)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    y, _ = adjusted(q_in, u, k_route)
    w = observable(y, k_route)
    err = ((w.astype(np.uint64) << 28) + off_s - t_s).view(np.int64).astype(np.float64)
    A = ((w[:, None] >> np.arange(33)) & 1).astype(np.float64)
    S_A = A - inv; S_e = err + constant; S_tol = tol_s.astype(np.float64)
    idx = np.arange(5000)
    active_A = S_A[idx]; active_e = S_e[idx]; active_tol = S_tol[idx]
    c_obj = np.zeros(34); c_obj[-1] = -1.0
    bounds = [(-1e12, 1e12)] * 33 + [(-1e13, 1e13)]
    for _ in range(10):
        A_ub = np.vstack([np.column_stack([active_A, np.ones(len(active_A))]),
                          np.column_stack([-active_A, np.ones(len(active_A))])])
        b_ub = np.r_[active_tol - active_e, active_tol + active_e]
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success: return -1e18, None
        d = res.x[:33]; m_lp = res.x[-1]
        slack = S_tol - np.abs(S_e + S_A @ d)
        worst_idx = np.argsort(slack)[:400]
        min_s = float(slack[worst_idx[0]])
        if min_s >= m_lp - 1e4: break
        active_A = np.vstack([active_A, S_A[worst_idx]])
        active_e = np.r_[active_e, S_e[worst_idx]]
        active_tol = np.r_[active_tol, S_tol[worst_idx]]
    # Check exceptions [253056, 253057, 253184, 253312]
    bad_exc = int(np.sum(np.isin(P, [253056, 253057, 253184, 253312])))
    print(f"LP_120k (m1={m1:2d}, m2={m2:2d}): margin={min_s:14.1f}, PASS={min_s>0}, bad_exc={bad_exc}")
    return min_s, d

for m1, m2 in [(15, 18), (15, 17), (14, 18), (13, 18), (12, 18), (11, 18), (10, 18), (14, 17), (13, 17), (12, 17), (11, 17)]:
    solve_lp_120k(m1, m2)
