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
from exception import offset, adjust_pre_div2
from numeric import reference
from vendor.norm_root import SMALL_N

N_FULL = 3133452

def div1_f1_4(q0, delta0, k0, cin_mode="mux_-6_-5", ext7_bit=None):
    F1 = 4
    U = imodel._wrap(delta0.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    def dig(pos, j):
        if pos == 13 - j: return np.ones_like(U)
        i = pos - 6 + j
        if 0 <= i <= 6: return (q0 >> i) & 1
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
        elif j <= 5:
            cin = dig(p - 1, j)
        elif j == 6:
            cin = s[6]
        else:
            if cin_mode == "mux_-6_-5":
                cin = np.where(s[j] == s[6], dig(-6, j), dig(-5, j))
            elif cin_mode == "mux_-6_-5_j16_17_const":
                if j <= 15:
                    cin = np.where(s[j] == s[6], dig(-6, j), dig(-5, j))
                else:
                    cin = dig(-5, j)
            elif cin_mode == "mux_-6_-5_j15_17_const":
                if j <= 14:
                    cin = np.where(s[j] == s[6], dig(-6, j), dig(-5, j))
                else:
                    cin = dig(-5, j)
            elif cin_mode == "mux_-6_-5_j14_17_const":
                if j <= 13:
                    cin = np.where(s[j] == s[6], dig(-6, j), dig(-5, j))
                else:
                    cin = dig(-5, j)
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        elif j == 7:
            ext = (s[6] ^ s[4]) << (F1 - 4)
            if ext7_bit == "s6^s5":
                # Not a shift, try adding s6^s5 into cin? No, keep ext pure 1-bit!
                pass
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = imodel._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    v = (1 - s[1]) << 17
    for j in range(2, 18): v = v + (s[j] << (18 - j))
    v = v + s[18]
    D = imodel._wrap(v ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k0 - 7)], 18)
    return D

def div2_custom(q_in, D_in, j18_mode="orig"):
    if j18_mode == "orig":
        z, _ = imodel.div2(q_in, D_in, rows=18)
        return imodel.quotient(z)[1]
    V = D_in.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}
    def d2_digit(pos, j):
        i = pos - (9 - j)
        if i == 0 or i == 8: return np.ones_like(V)
        if 1 <= i <= 7: return (q_in >> (i - 1)) & 1
        return np.zeros_like(V)
    for j in range(1, 19):
        p = (9 - j) if j <= 9 else (0 if j <= 11 else -1)
        T = np.zeros_like(V)
        for pos in range(p, 19):
            T = T + (d2_digit(pos, j) << (pos + 1))
        if j <= 9: cin = 0
        elif j == 10: cin = z[j]
        elif j == 11: cin = d2_digit(-1, j)
        elif j < 18: cin = np.where(z[j] == 1, d2_digit(p - 1, j), d2_digit(p - 2, j))
        else:
            if j18_mode == "v6": cin = d2_digit(p - 1, j)
            elif j18_mode == "v5": cin = d2_digit(p - 2, j)
        ext = (z[11] ^ (q_in & 1)) if j == 12 else 0
        V = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
        V = imodel._wrap(V, (18 if j == 1 else 19 - j) + 1)
        z[j + 1] = (V < 0).astype(np.int64)
    return imodel.quotient(z)[1]

def compute_features(x, div1_mode="orig", j18_mode="orig"):
    k, _, q, dr = imodel.norm_root(x)
    q_in = q.copy(); dr_in = dr.copy(); k_route = k.copy()
    _, _, q3, dr3 = imodel.norm_root(np.array(SMALL_N, dtype=np.int64))
    for j in range(1, 4):
        m = x == j
        if np.any(m):
            k_route[m] = 8; q_in[m] = q3[j - 1]; dr_in[m] = dr3[j - 1]
    if div1_mode == "orig":
        s, _ = imodel.div1(q_in, dr_in)
        D = imodel.div2_dividend(s, np.zeros_like(k_route))
        D_in = D ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_route - 7)]
    else:
        D_in = div1_f1_4(q_in, dr_in, k_route, cin_mode=div1_mode)
    P = div2_custom(q_in, D_in, j18_mode=j18_mode)
    h_cor = correction()
    u = 2 * P + h_cor[(P >> 7) + 2048]
    y, _ = adjusted(q_in, u, k_route)
    w = observable(y, k_route)
    target, tol = reference(x)
    err = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - target).view(np.int64)
    A = ((w[:, None] >> np.arange(33)) & 1).astype(np.float64)
    return A, err.astype(np.float64), tol.astype(np.float64)

def solve_minimax_lp(div1_mode, j18_mode, label, full_verify=False):
    # Cutting-plane minimax LP: maximize margin m s.t. |err + bias + A@d| <= tol - m
    # Variables: [d_0..d_32, bias, m] (35 vars). Minimize -m!
    # Wait: in fusion36, bias is fixed by the signed-mask offset? NO: bias can be ANY constant global phase (or wait: global phase is ignored in phase oracle?! Check angles.py!)
    # WAIT: Check if global phase bias is free! In angles.py, constant=((1<<33)-mask)<<28, so bias is fixed by mask!
    # Let's check BOTH: fixed bias (like fusion36) AND free bias (any global phase)!
    rng = np.random.default_rng(42)
    x_init = np.unique(np.r_[
        np.arange(1, 2049, dtype=np.int64),
        rng.integers(1, N_FULL + 1, 20000, dtype=np.int64),
        [4**j + d for j in range(1, 11) for d in (-2, -1, 0, 1, 2)],
    ])
    x_init = x_init[(x_init >= 1) & (x_init <= N_FULL)]
    A, e, tol = compute_features(x_init, div1_mode, j18_mode)

    # First solve with free global phase (34 vars: d_0..d_32 + bias, plus m -> 35 vars)
    # Wait: in VQCC InvSqrt, is global phase allowed? Yes, verify_submission allows global phase offset, OR fusion36 uses a fixed mask!
    # Let's solve with 33 angles + 1 free constant phase (bias) = 34 params (wait: fusion36 has 33 angles and constant bias = 0 extra gates because global phase is free in phase oracles, or via mask!)
    # Actually let's check fusion36's mask: `A = A - inverted; e = e + constant`. Notice `sum(d_j * inverted_j)` IS a free constant offset if you choose mask appropriately!
    # Wait: in fusion36, `bias` IS NOT a free variable in the LP of angles.py (`A` has 33 columns, `sol` has 34 vars: 33 `d`s + `m`, with `e` fixed!).
    # Wait: let's test BOTH `fixed_bias` (exact fusion36 mask=8589934562, 0 changes to END!) and `free_bias`!
    mask = 8589934562
    inv = np.array([(mask >> j) & 1 for j in range(33)], dtype=np.float64)
    constant = float(((1 << 33) - mask) << 28)

    for bias_mode in ("fixed_mask", "free_bias"):
        S_A = A - inv if bias_mode == "fixed_mask" else np.column_stack([A, np.ones(len(A))])
        S_e = e + constant if bias_mode == "fixed_mask" else e
        S_tol = tol
        nvar = S_A.shape[1]
        # Iterative cutting plane on active subset
        idx = np.arange(min(4000, len(S_A)))
        # Pick worst initial points too
        active_A = S_A[idx]; active_e = S_e[idx]; active_tol = S_tol[idx]
        c_obj = np.zeros(nvar + 1); c_obj[-1] = -1.0
        bounds = [(-1e12, 1e12)] * nvar + [(-1e13, 1e13)]
        for it in range(8):
            # A_ub @ x <= b_ub:
            #  S_A @ d + m <= S_tol - S_e
            # -S_A @ d + m <= S_tol + S_e
            A_ub = np.vstack([
                np.column_stack([active_A, np.ones(len(active_A))]),
                np.column_stack([-active_A, np.ones(len(active_A))]),
            ])
            b_ub = np.r_[active_tol - active_e, active_tol + active_e]
            res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
            if not res.success:
                print(f"[{label} | {bias_mode}] LP failed: {res.message}")
                break
            d = res.x[:nvar]
            m_lp = res.x[-1]
            # Check on full x_init
            slack = S_tol - np.abs(S_e + S_A @ d)
            worst_idx = np.argsort(slack)[:300]
            min_s = float(slack[worst_idx[0]])
            if min_s >= m_lp - 1e4:
                break
            active_A = np.vstack([active_A, S_A[worst_idx]])
            active_e = np.r_[active_e, S_e[worst_idx]]
            active_tol = np.r_[active_tol, S_tol[worst_idx]]
        print(f"[{label:26s} | {bias_mode:10s}] sample_22k_margin = {min_s:14.1f}  (LP={m_lp:14.1f})  PASS={min_s > 0}")
        if full_verify and min_s > 0 and bias_mode == "fixed_mask":
            # Verify on ALL 3,133,452 inputs in chunks!
            d_int = np.round(d).astype(np.int64)
            worst_m = 10**18
            worst_x = -1
            for lo in range(1, N_FULL + 1, 262144):
                xc = np.arange(lo, min(lo + 262144, N_FULL + 1), dtype=np.int64)
                Ac, ec, tolc = compute_features(xc, div1_mode, j18_mode)
                sl = tolc - np.abs((ec + constant) + (Ac - inv) @ d_int)
                mi = int(np.argmin(sl))
                if sl[mi] < worst_m:
                    worst_m = float(sl[mi]); worst_x = int(xc[mi])
            print(f"   >>> FULL 3.13M CHECK [{label}]: min_margin = {worst_m:14.1f}, worst_x = {worst_x}, PASS={worst_m > 0}")

solve_minimax_lp("orig", "orig", "BASE fusion36", full_verify=False)
solve_minimax_lp("orig", "v5", "DIV2 j18=v5", full_verify=False)
solve_minimax_lp("orig", "v6", "DIV2 j18=v6", full_verify=False)
solve_minimax_lp("mux_-6_-5", "orig", "DIV1 F1=4 (mux_-6_-5)", full_verify=False)
solve_minimax_lp("mux_-6_-5_j16_17_const", "orig", "DIV1 F1=4 (j16-17 const)", full_verify=False)
solve_minimax_lp("mux_-6_-5_j15_17_const", "orig", "DIV1 F1=4 (j15-17 const)", full_verify=False)
solve_minimax_lp("mux_-6_-5", "v5", "DIV1 F1=4 + DIV2 j18=v5", full_verify=False)
solve_minimax_lp("mux_-6_-5", "v6", "DIV1 F1=4 + DIV2 j18=v6", full_verify=False)
