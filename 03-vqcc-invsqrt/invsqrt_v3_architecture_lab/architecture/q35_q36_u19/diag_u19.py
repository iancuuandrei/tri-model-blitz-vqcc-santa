import os, sys
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, "architecture/council58/skip")
sys.path.insert(0, "architecture/council58/skip/vendor")
sys.path.insert(0, "architecture/router_opt")

import numpy as np
import imodel as M
from numeric import main as skip_main, reference
from folded import correction
from router_opt import observable_lin
from scipy.optimize import linprog

x = np.arange(4, 20000, dtype=np.int64)
k, n, q, dr = M.norm_root(x)
s, _ = M.div1(q, dr)
D = M.div2_dividend(s, k * 0)
z, _ = M.div2(q, D, rows=18)
_, P19 = M.quotient(z)
h_skip = correction()
U_skip = 2 * P19 + h_skip[(P19 >> 7) + 2048]
target, tol = reference(x)

# Check EXACT continuous U_true!
# Wait: what is true U such that (2^27 + U)/(2d) * 2^7 = 2^64 / sqrt(n) * 2^(-k-28)?
d = 2 * q + 1
# In skip: U_skip = 2*P19 + h_skip
P18 = P19 >> 1
t = np.arange(-2048, 2048, dtype=np.int64)
p = (t + 0.5) * (2.0 ** (6 - 25))
h19 = np.rint((2**26) * (p * p + p * p * p)).astype(np.int64)
h19 ^= (h19 ^ t) & 1
U19 = 2 * P18 + h19[(P18 >> 6) + 2048]
U_new = 2 * U19
diff_U = U_new - U_skip
print("h_skip[0], h_skip[2048], h_skip[-1]:", h_skip[0], h_skip[2048], h_skip[-1])
print("2*h19[0], 2*h19[2048], 2*h19[-1]:", 2 * h19[0], 2 * h19[2048], 2 * h19[-1])
print("U_new - U_skip min/max/mean:", diff_U.min(), diff_U.max(), diff_U.mean())
for name, U in [("skip_no_taps", U_skip), ("U19_c0", U_new), ("U19_c1", U_new + 1), ("U19_sh2", 2 * (U19 + 2)), ("U19_sh4", 2 * (U19 + 4))]:
    y, _ = skip_main(q, U)
    w = observable_lin(y, k)
    err = ((w.astype(np.uint64) << 28) - target).view(np.int64)
    print(f"{name:14s}: err=[{err.min():+13,d}, {err.max():+13,d}] tol_min={tol.min():,d} | max(|err|-tol)={(np.abs(err)-tol).max():+13,d}")
    # Also check err_724!
    i724 = 724 - 4
    print(f"   x=724: k={k[i724]}, q={q[i724]}, P19={P19[i724]}, U_skip={U_skip[i724]}, U={U[i724]}, y={y[i724]}, err={err[i724]:+,d}, tol={tol[i724]:,d}")
