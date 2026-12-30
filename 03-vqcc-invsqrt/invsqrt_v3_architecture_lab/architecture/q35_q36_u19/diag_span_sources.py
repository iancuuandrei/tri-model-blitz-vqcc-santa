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
from phase1_u19_screen import load_domain, solve_lp_3m, div1_model, div2_17_model

x, k_route, q_in, dr_in, target, tol = load_domain()
m4 = x >= 4
d = 2 * q_in + 1
n_val = x << (2 * k_route)
y_ideal = target.astype(np.float64) / (2.0 ** (28 + k_route))
U_ideal = y_ideal * d.astype(np.float64) / 128.0 - (1 << 27)
p_true = 1.0 - np.sqrt(n_val.astype(np.float64)) / (4.0 * d.astype(np.float64))
P18_true = p_true * (2**25)
P19_true = p_true * (2**26)

# Check EXACT (no rounding) D -> P18 -> U19_B!
# 1. Exact P18 = round(P18_true) or floor(P18_true)
for nm, P18 in [
    ("round(P18_true)", np.rint(P18_true).astype(np.int64)),
    ("floor(P18_true)", np.floor(P18_true).astype(np.int64)),
]:
    t = np.arange(-2048, 2048, dtype=np.int64)
    p = (t + 0.5) * (2.0 ** (6 - 25))
    h19 = np.rint((2**26) * (p * p + p * p * p)).astype(np.int64)
    h19 ^= (h19 ^ t) & 1
    P18_4 = P18[m4]
    U19 = 2 * P18_4 + h19[(P18_4 >> 6) + 2048]
    for c0 in (0, 1):
        U = 2 * U19 + c0
        eU = U - U_ideal[m4]
        y_t, _ = skip_main(q_in[m4], U)
        ovf_y = int(np.count_nonzero(y_t >= (1 << 26)))
        if ovf_y:
            U = np.minimum(U, 524286)
            y_t, _ = skip_main(q_in[m4], U)
        w_t = observable_lin(y_t, k_route[m4])
        m33, wx, _ = solve_lp_3m(w_t, k_route[m4], x[m4], target[m4], tol[m4])
        print(f"{nm:16s} c0={c0}: eU=[{eU.min():+.2f},{eU.max():+.2f}] span={eU.max()-eU.min():.2f} ovf={ovf_y} | M33={m33:+13,d} (wx={wx+4})", flush=True)

# 2. Check why U_skip had span 15.25! Break down by DIV1 rows / adapt_upto and DIV2!
for adapt in (15, 16, 17):
    _, D18, _ = div1_model(q_in, dr_in, rows=17, F1=5, adapt_upto=adapt)
    z18, _ = M.div2(q_in, D18, rows=18)
    _, P19 = M.quotient(z18)
    eP19 = P19[m4] - P19_true[m4]
    h_skip = correction()
    U_sk = 2 * P19 + h_skip[(P19 >> 7) + 2048]
    eU = U_sk[m4] - U_ideal[m4]
    print(f"DIV1(a={adapt},F5)+D2(18): eP19=[{eP19.min():+.3f},{eP19.max():+.3f}] (span {eP19.max()-eP19.min():.3f}) | eU_skip=[{eU.min():+.2f},{eU.max():+.2f}] (span {eU.max()-eU.min():.2f})", flush=True)

# 3. Check DIV1_hyb(K=4, F5) + DIV2_17 AND DIV1 exact + DIV2_17!
# Wait: what about DIV1 with F1=6 (exact D18 = round(D_true)) + DIV2(18)?
D_exact18 = np.rint((4.0 * d - np.sqrt(n_val.astype(np.float64))) * (2**15)).astype(np.int64)
z18e, _ = M.div2(q_in, D_exact18, rows=18)
_, P19e = M.quotient(z18e)
eP19e = P19e[m4] - P19_true[m4]
print(f"D_exact18 + D2(18): eP19=[{eP19e.min():+.3f},{eP19e.max():+.3f}] (span {eP19e.max()-eP19e.min():.3f})", flush=True)

# 4. CHECK DIV1(a=15,F5) + D2_17 (mux vs dm1 vs j9=s vs j9=1ms) eP18 and eU!
_, D17_f5, _ = div1_model(q_in, dr_in, rows=16, F1=5, adapt_upto=15)
for mode in ("mux", "dm1"):
    for j9 in ("s", "1ms"):
        _, P18, _ = div2_17_model(q_in, D17_f5, mode=mode, j9_mode=j9)
        eP18 = P18[m4] - P18_true[m4]
        print(f"D17(F5,a15)+D2_17({mode:3s},{j9:3s}): eP18=[{eP18.min():+.3f},{eP18.max():+.3f}] (span {eP18.max()-eP18.min():.3f}, 4*span={4*(eP18.max()-eP18.min()):.2f})", flush=True)

# 5. CHECK DIV1_lin (q36_coarse17 / q36_lin_sub58) eP18! Wait: in DIV1_lin, P18 is linear (3/2 p^2), NOT 1/2 p^2.
# What about DIV1_hyb (from q36_hybrid_div1)? Let's check!
sys.path.insert(0, "architecture/q36_hybrid_div1")
import screen_phase1_3m as hyb
for K in (4, 5, 6):
    s_h, _, _ = hyb.div1_hyb_exact_hw(q_in, dr_in, K=K, F1=5, frac_mode="exact", cut_mode="1ms")
    D18_h = M.div2_dividend(s_h, k_route * 0)
    D_true = (4.0 * d - np.sqrt(n_val.astype(np.float64))) * (2**15)
    eD = D18_h[m4] - D_true[m4]
    z_h, _ = M.div2(q_in, D18_h, rows=18)
    _, P19_h = M.quotient(z_h)
    eP19_h = P19_h[m4] - P19_true[m4]
    print(f"DIV1_hyb(K={K},F5,1ms)+D2(18): eD=[{eD.min():+.3f},{eD.max():+.3f}] | eP19=[{eP19_h.min():+.3f},{eP19_h.max():+.3f}] (span {eP19_h.max()-eP19_h.min():.3f})", flush=True)
