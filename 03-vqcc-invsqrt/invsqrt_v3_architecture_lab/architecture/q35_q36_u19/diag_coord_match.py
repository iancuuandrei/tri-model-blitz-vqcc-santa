import os, sys
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, "architecture/council58/skip")
sys.path.insert(0, "architecture/council58/skip/vendor")
sys.path.insert(0, "architecture/router_opt")
sys.path.insert(0, "architecture/q35_q36_u19")

import numpy as np
import imodel as M
from numeric import main as skip_main, reference
from folded import correction
from router_opt import observable_lin
from phase1_u19_screen import load_domain, solve_lp_3m

x, k_route, q_in, dr_in, target, tol = load_domain()
m4 = x >= 4

# Compute exact continuous U_ideal!
# target ~= (2^64 / sqrt(x)) / 2^? Wait: 2^64 / sqrt(x) = target * 2 (since isqrt(2^130/x) >> 1 = 2^64/sqrt(x))
# Actually target = round(2^64 / sqrt(x)).
# y * 2^(28 + k) = target => y_ideal = target / 2^(28 + k)
# Also BM computes y ~= (2^27 + U) * 128 / d => U_ideal = y_ideal * d / 128 - 2^27
d = 2 * q_in + 1
y_ideal = target.astype(np.float64) / (2.0 ** (28 + k_route))
U_ideal = y_ideal * d.astype(np.float64) / 128.0 - (1 << 27)

# Check U_skip vs U_ideal!
_, D18_s, _ = (None, None, None)
s, _ = M.div1(q_in, dr_in)
D18 = M.div2_dividend(s, k_route * 0)
z18, _ = M.div2(q_in, D18, rows=18)
_, P19 = M.quotient(z18)
h_skip = correction()
U_skip = 2 * P19 + h_skip[(P19 >> 7) + 2048]

# Check exact P18 = P19 >> 1, AND check what P_ideal is!
# Wait: n = x << (2*k) = 16*d^2 + dr_in. sqrt(n) = 4*d*(1 - p), so 1 - p = sqrt(n)/(4d), p = 1 - sqrt(n)/(4d)
n_val = x << (2 * k_route)
p_true = 1.0 - np.sqrt(n_val.astype(np.float64)) / (4.0 * d.astype(np.float64))
P19_true = p_true * (2**26)
P18_true = p_true * (2**25)
U_taylor = (2**27) * (p_true + p_true**2 + p_true**3)

print("On x>=4:")
print(f"  U_taylor - U_ideal : [{(U_taylor-U_ideal)[m4].min():+.3f}, {(U_taylor-U_ideal)[m4].max():+.3f}]")
print(f"  P19 - P19_true     : [{(P19-P19_true)[m4].min():+.3f}, {(P19-P19_true)[m4].max():+.3f}]")
print(f"  (P19>>1) - P18_true: [{((P19>>1)-P18_true)[m4].min():+.3f}, {((P19>>1)-P18_true)[m4].max():+.3f}]")
print(f"  U_skip - U_ideal   : [{(U_skip-U_ideal)[m4].min():+.3f}, {(U_skip-U_ideal)[m4].max():+.3f}] mean={(U_skip-U_ideal)[m4].mean():+.3f}")

# Check BM error: y - y_ideal when feeding U = round(U_ideal) into skip_main!
U_perf = np.rint(U_ideal).astype(np.int64)
y_perf, _ = skip_main(q_in, U_perf)
dy_perf = y_perf - y_ideal
print(f"  y(U_perf) - y_ideal: [{dy_perf[m4].min():+.3f}, {dy_perf[m4].max():+.3f}] mean={dy_perf[m4].mean():+.3f}")

# WAIT A SECOND! Check y(U_perf) with observable_lin AND with pure w = y << k!
w_perf_lin = observable_lin(y_perf, k_route)
w_perf_raw = y_perf << k_route
m_lin, wx_lin, _ = solve_lp_3m(w_perf_lin[m4], k_route[m4], x[m4], target[m4], tol[m4])
m_raw, wx_raw, _ = solve_lp_3m(w_perf_raw[m4], k_route[m4], x[m4], target[m4], tol[m4])
print(f"  U_perf LP: observable_lin M33 = {m_lin:+,d} (wx={wx_lin+4}) | raw y<<k M33 = {m_raw:+,d} (wx={wx_raw+4})")

# NOW CHECK U_19 = 2*P18 + round(2^26*(p^2+p^3)) with DIFFERENT roundings of U_19 and U = 2*U_19 + c0!
# Wait: what is U_skip - U_ideal mean?! Let's also test U_skip + delta_U for delta_U in [-6..+6]!
for dU in (-4, -3, -2, -1, 0, 1, 2, 3, 4):
    U_try = np.minimum(U_skip + dU, 524286)
    y_t, _ = skip_main(q_in, U_try)
    w_t = observable_lin(y_t, k_route)
    m_t, wx_t, _ = solve_lp_3m(w_t[m4], k_route[m4], x[m4], target[m4], tol[m4])
    print(f"  U_skip + {dU:+d} (clamped<=524286): M33 = {m_t:+13,d} (wx={wx_t+4})")

# ALSO check U19_B = 2*(2*P18 + H19) + c0 with shift in [-4..+4], clamped at 524286 vs NOT clamped!
P18 = P19 >> 1
t = np.arange(-2048, 2048, dtype=np.int64)
p = (t + 0.5) * (2.0 ** (6 - 25))
h19_base = np.rint((2**26) * (p * p + p * p * p)).astype(np.int64)
for sh in (-3, -2, -1, 0, 1, 2):
    for c0 in (0, 1):
        U19 = 2 * P18 + h19_base[(P18 >> 6) + 2048] + sh
        U = 2 * U19 + c0
        eU = U - U_ideal
        y_t, _ = skip_main(q_in, U)
        ovf_y = int(np.count_nonzero(y_t[m4] >= (1 << 26)))
        w_t = observable_lin(y_t, k_route)
        m_t, wx_t, _ = solve_lp_3m(w_t[m4], k_route[m4], x[m4], target[m4], tol[m4])
        print(f"  U19_B sh={sh:+d} c0={c0}: eU=[{eU[m4].min():+.2f},{eU[m4].max():+.2f}] span={eU[m4].max()-eU[m4].min():.2f} ovf_y={ovf_y} | M33={m_t:+13,d} (wx={wx_t+4})", flush=True)
