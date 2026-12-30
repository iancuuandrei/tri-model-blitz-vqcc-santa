import os, sys, time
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
from router import observable as skip_obs
from idle import adjusted as skip_adjusted
from phase1_u19_screen import load_domain, solve_lp_3m, h19_table, div1_model, div2_17_model

x, k_route, q_in, dr_in, target, tol = load_domain()
m4 = x >= 4

# 1. Control check: council58/skip exact pipeline (with skip TAPS and skip_obs) -> MUST give ~38.67M!
from exception import adjust_pre_div2
ks, qs, Ps, _, _ = adjust_pre_div2(x)
h_skip = correction()
Us = 2 * Ps + h_skip[(Ps >> 7) + 2048]
ys, _ = skip_adjusted(qs, Us, ks)
ws = skip_obs(ys, ks)
m_ctl, wx_ctl, _ = solve_lp_3m(ws, ks, x, target, tol)
print(f"CONTROL skip exact (all 3.13M): M33 = {m_ctl:+,d} (wx={wx_ctl+1}) [expected +38,669,880]", flush=True)

# 2. Pure un-folded skip (NO fold, NO taps, pure observable_lin) on x >= 4:
_, D18, _ = div1_model(q_in, dr_in, rows=17, F1=5)
z18, _ = M.div2(q_in, D18, rows=18)
_, P19 = M.quotient(z18)
U_skip_nofold = 2 * P19 + h_skip[(P19 >> 7) + 2048]
y0, _ = skip_main(q_in, U_skip_nofold)
w0 = observable_lin(y0, k_route)
m_nf, wx_nf, _ = solve_lp_3m(w0[m4], k_route[m4], x[m4], target[m4], tol[m4])
print(f"skip NO-FOLD NO-TAPS (x>=4)   : M33 = {m_nf:+,d} (wx={wx_nf+4})", flush=True)

# 3. Check exact U19_B formulas!
# Wait: what is exact p in U19_B?
# Check BOTH P18 = P19 >> 1 AND P18 = round(P19/2) AND shift in [-4..+4]!
P18 = P19 >> 1
for L in (6, 7):
    W_T = 18 - L
    half = 1 << (W_T - 1)
    T = P18 >> L
    # Check both WITH parity and WITHOUT parity, and shifts!
    for par in (False, True):
        for sh in (-2, -1, 0, 1, 2, 3, 4):
            t = np.arange(-half, half, dtype=np.int64)
            p = (t + 0.5) * (2.0 ** (L - 25))
            h = np.rint((2**26) * (p * p + p * p * p)).astype(np.int64) + sh
            if par:
                h ^= (h ^ t) & 1
            U19 = 2 * P18 + h[T + half]
            for c0 in (0, 1):
                if sh not in (0, 1, 2) and c0 == 1:
                    continue
                U = 2 * U19 + c0
                y, _ = skip_main(q_in, U)
                w = observable_lin(y, k_route)
                # Fast check on 70k extremal + full 3.13M if > -200M
                m_all, wx_all, _ = solve_lp_3m(w[m4], k_route[m4], x[m4], target[m4], tol[m4])
                if m_all > -100_000_000 or sh in (0, 1, 2):
                    print(f"P19>>1 L={L} par={int(par)} sh={sh:+d} c0={c0} | U19=[{U19.min()},{U19.max()}] | M33={m_all:+13,d} (wx={wx_all+4})", flush=True)
