import os, sys
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, "architecture/council58/skip")
sys.path.insert(0, "architecture/council58/skip/vendor")
sys.path.insert(0, "architecture/router_opt")
sys.path.insert(0, "architecture/q35_q36_u19")

import numpy as np
from numeric import main as skip_main
from router_opt import observable_lin
from fast_models import load_or_build_cache, div2_18_fast, _wrap_fast
from screen_real_frontends_3m import make_h19
from check_u19_3m_ceilings import solve_lp_3m_fast

C = load_or_build_cache()
x, k_route, q_in, dr_in, target, tol = C["x"], C["k_route"], C["q_in"], C["dr_in"], C["target"], C["tol"]
m4 = x >= 4
x4, k4, q4, dr4, t4, tol4 = x[m4], k_route[m4], q_in[m4], dr_in[m4], target[m4], tol[m4]
d4 = 2 * q4 + 1
n4 = x4 << (2 * k4)
D_true18 = (4.0 * d4 - np.sqrt(n4.astype(np.float64))) * (2**15)
U_ideal4 = (t4.astype(np.float64) / (2.0 ** (28 + k4))) * d4 / 128.0 - (1 << 27)
h6 = make_h19(6, shift=0, kind="exact", parity=False)

# 1. Inspect why D18_round_true sh=+1 c0=1 hit -3.09B!
D18_rn = np.rint(D_true18).astype(np.int64)
_, P19_r = div2_18_fast(q4, D18_rn, j10_mode="s", mode="mux")
P18_r = P19_r >> 1
U19_p1 = 2 * P18_r + h6[(P18_r >> 6) + 2048] + 1
U_bad = np.minimum(2 * U19_p1 + 1, 524286)
y_bad, _ = skip_main(q4, U_bad)
w_bad = observable_lin(y_bad, k4)
err_bad = ((w_bad.astype(np.uint64) << 28) - t4).view(np.int64)
print("y_bad min/max:", y_bad.min(), y_bad.max(), "num y>=2^26:", np.count_nonzero(y_bad >= (1 << 26)))
# Check where |err_bad| > 2*tol4!
big = np.flatnonzero(np.abs(err_bad) > 1.5 * tol4)
print(f"num |err_bad| > 1.5*tol4: {len(big)}")
for idx in big[:10]:
    print(f"  x={x4[idx]} k={k4[idx]} q={q4[idx]} U={U_bad[idx]} eU={U_bad[idx]-U_ideal4[idx]:+.2f} y={y_bad[idx]} err={err_bad[idx]:+,d} tol={tol4[idx]:,d} ratio={err_bad[idx]/tol4[idx]:+.3f}")

# 2. Check why D17_round_true sh=0 c0=0 hit -530M vs sh=-1 -77M!
D17_rn = np.rint(D_true18 / 2.0).astype(np.int64)
P18_17 = np.rint(D17_rn * 512.0 / d4).astype(np.int64)
for sh in (-1, 0):
    U19 = 2 * P18_17 + h6[(P18_17 >> 6) + 2048] + sh
    U0 = np.minimum(2 * U19, 524286)
    y0, _ = skip_main(q4, U0)
    w0 = observable_lin(y0, k4)
    e0 = ((w0.astype(np.uint64) << 28) - t4).view(np.int64)
    big0 = np.flatnonzero(np.abs(e0) > 1.3 * tol4)
    print(f"D17_rn sh={sh:+d}: num |e0|>1.3*tol={len(big0)}, max(e0/tol)={(e0/tol4).max():+.3f}, min(e0/tol)={(e0/tol4).min():+.3f}")
    if len(big0):
        idx = big0[np.argmax(np.abs(e0[big0]) / tol4[big0])]
        print(f"   worst: x={x4[idx]} k={k4[idx]} q={q4[idx]} U={U0[idx]} eU={U0[idx]-U_ideal4[idx]:+.2f} y={y0[idx]} e0={e0[idx]:+,d} tol={tol4[idx]:,d}")

# 3. Check exact DIV1(F1=6) without wrap bug (exact n - c_6^2 at j=7)!
# Wait: at j=6, c_6 = 4d - (b1*2 + b2*1 + b3/2 + b4/4 + b5/8 + b6/16)
# Exact remainder after j=6 in units of 2^-6 is (n*64 - (c_6*8)^2) ... wait c_6*16 is integer!
# So (n*256 - (c_6*16)^2) >> 2 is exact U after j=6 in units of 2^-6!
def div1_f6_exact(Q, n_arr, rows=17, F1=6, adapt_upto=17):
    # Compute exact s[1..6] via imodel-equivalent first 6 rows, then exact U_6 in units of 2^-F1!
    dr = n_arr - (8 * Q + 4) ** 2
    U = _wrap_fast(dr.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    B_int = (np.int64(1) << 24) | (Q.astype(np.int64) << 17)
    for j in range(1, 7):
        b[j] = 1 - s[j]
        B_int = B_int | (b[j] << (17 - j))
        p = low[j]
        shift_r = p + j + 11
        T = (B_int >> shift_r) << (p + F1)
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1))
            cin = 0
        elif j <= 5:
            cin = (B_int >> (shift_r - 1)) & 1
        else:
            cin = s[6]
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = _wrap_fast(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    # Exact c_6 * 16: note B_int has leading 1 at bit 24 (pos 13-j), Q at 17..23, b[1..6] at 16..11
    # Wait: c_0 = 4*(2Q+1) = 8Q + 4. Each step j adds (1 - 2*s[j]) * 2^(2 - j) = (2*b[j] - 1) * 2^(2 - j)!
    # Check: j=1: +/- 2, j=2: +/- 1, j=3: +/- 1/2, j=4: +/- 1/4, j=5: +/- 1/8, j=6: +/- 1/16.
    c6_16 = (8 * Q + 4) * 16 + sum((2 * b[j] - 1) * (1 << (6 - j)) for j in range(1, 7))
    # Exact (n - c_6^2) in units of 2^-8 is n*256 - c6_16^2!
    rem8 = n_arr * 256 - c6_16 * c6_16
    U = rem8 >> (8 - F1)  # exact truncated to 2^-F1!
    assert np.array_equal((U < 0).astype(np.int64), s[7]), "s[7] mismatch!"
    for j in range(7, rows + 1):
        b[j] = 1 - s[j]
        B_int = B_int | (b[j] << (17 - j))
        p = -F1
        shift_r = p + j + 11
        T = (B_int >> shift_r) << (p + F1)
        dm1 = (B_int >> (shift_r - 1)) & 1
        dm2 = (B_int >> (shift_r - 2)) & 1
        cin = np.where(s[j] == s[6], dm2, dm1) if j <= adapt_upto else dm1
        U = U - (1 - 2 * s[j]) * (T + cin)
        U = _wrap_fast(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    W = rows + 1
    D = (1 - s[1]) << (W - 1)
    for j in range(2, W + 1):
        D = D + (s[j] << (W - j))
    return _wrap_fast(D, W)

D18_f6 = div1_f6_exact(q4, n4, rows=17, F1=6, adapt_upto=17)
eD18_f6 = D18_f6 - D_true18
print(f"\nFIXED DIV1(F1=6, a17): eD18=[{eD18_f6.min():+.3f}, {eD18_f6.max():+.3f}] (span={eD18_f6.max()-eD18_f6.min():.3f})")
_, P19_f6 = div2_18_fast(q4, D18_f6, j10_mode="s", mode="mux")
P18_f6 = P19_f6 >> 1
P18_true4 = (1.0 - np.sqrt(n4.astype(np.float64)) / (4.0 * d4)) * (2**25)
eP = P18_f6 - P18_true4
print(f"  + D2_18(mux,s)>>1: eP18=[{eP.min():+.3f}, {eP.max():+.3f}] sp={eP.max()-eP.min():.3f} (4*sp={4*(eP.max()-eP.min()):.2f})")
for sh in (0, 1):
    for c0 in (0, 1):
        U19 = 2 * P18_f6 + h6[(P18_f6 >> 6) + 2048] + sh
        U = np.minimum(2 * U19 + c0, 524286)
        y, _ = skip_main(q4, U)
        m33, wx, _ = solve_lp_3m_fast(observable_lin(y, k4), k4, t4, tol4)
        print(f"  F1=6 D18 L6 sh={sh:+d} c0={c0}: M33={m33:+12,d} (wx={x4[wx]})")
