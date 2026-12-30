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
from phase1_u19_screen import load_domain, solve_lp_3m

x, k_route, q_in, dr_in, target, tol = load_domain()
m4 = x >= 4
d = 2 * q_in + 1

# Build a 70k extremal subset (like a typical fast screen: small x + random + extremes)
rng = np.random.default_rng(42)
sub70 = np.unique(np.concatenate([
    np.arange(4, 20000, dtype=np.int64),
    np.arange(3133452 - 10000, 3133453, dtype=np.int64),
    rng.integers(4, 3133453, 40000, dtype=np.int64),
])) - 1  # 0-based indices

s, _ = M.div1(q_in, dr_in)
D18 = M.div2_dividend(s, k_route * 0)
z18, _ = M.div2(q_in, D18, rows=18)
_, P19 = M.quotient(z18)
P18 = P19 >> 1
h_skip = correction()
U_skip = 2 * P19 + h_skip[(P19 >> 7) + 2048]

# Also check exact Euclidean BM: y_euc = ((1<<27) + U) * 128 // d  (no BM_TAIL approximation!)
def bm_exact(q, u):
    dd = 2 * q + 1
    v = (1 << 27) + u
    return (v << 7) // dd

def pure_cyclic(y, k):
    w = y << k
    for j in range(10):
        w |= (((y >> ((j & ~3) + ((j - k) & 3))) & 1) & (k > j)).astype(np.int64) << j
    return w

# Test combinations on sub70 first (FAST - <0.5s each!)
def test_cfg(label, U, use_euc=False, obs_kind="lin", on_full=False):
    idx = np.flatnonzero(m4) if on_full else sub70
    qq = q_in[idx]; kk = k_route[idx]; xx = x[idx]; tt = target[idx]; tl = tol[idx]
    uu = U[idx]
    yy = bm_exact(qq, uu) if use_euc else skip_main(qq, uu)[0]
    ovf = int(np.count_nonzero(yy >= (1 << 26)))
    if ovf:
        uu = np.minimum(uu, 524286)
        yy = bm_exact(qq, uu) if use_euc else skip_main(qq, uu)[0]
    if obs_kind == "lin":
        ww = observable_lin(yy, kk)
    elif obs_kind == "cyc":
        ww = pure_cyclic(yy, kk)
    else:
        ww = yy << kk
    m33, wx, _ = solve_lp_3m(ww, kk, xx, tt, tl)
    dom = "3.13M" if on_full else "70k  "
    print(f"  [{dom}] {label:44s} ovf={ovf:2d} | M33 = {m33:+13,d} (wx={int(xx[wx]) if wx>=0 else -1})", flush=True)

# 1. Compare skip_main vs bm_exact on U_skip and U19_B!
t6 = np.arange(-2048, 2048, dtype=np.int64)
p6 = (t6 + 0.5) * (2.0 ** (6 - 25))
h19_6 = np.rint((2**26) * (p6 * p6 + p6 * p6 * p6)).astype(np.int64)

# Also exact p without L=6 discretization:
p_from_P18 = P18 * (2.0 ** -25)
U19_exactH = 2 * P18 + np.rint((2**26) * (p_from_P18**2 + p_from_P18**3)).astype(np.int64)
U19_L6 = 2 * P18 + h19_6[(P18 >> 6) + 2048]
U19_half_skip = U_skip >> 1

print("=== 1. Comparing BM (skip_main vs bm_exact) and obs (lin vs cyc vs raw) on 70k ===", flush=True)
test_cfg("U_skip | skip_main | lin", U_skip, False, "lin")
test_cfg("U_skip | skip_main | cyc", U_skip, False, "cyc")
test_cfg("U_skip | bm_exact  | lin", U_skip, True,  "lin")
test_cfg("2*(U_skip>>1)+0 | skip_main | lin", 2 * U19_half_skip + 0, False, "lin")
test_cfg("2*(U_skip>>1)+1 | skip_main | lin", 2 * U19_half_skip + 1, False, "lin")
test_cfg("2*(U_skip>>1)+0 | bm_exact  | lin", 2 * U19_half_skip + 0, True,  "lin")
test_cfg("2*U19_exactH+0  | skip_main | lin", 2 * U19_exactH + 0, False, "lin")
test_cfg("2*U19_exactH+1  | skip_main | lin", 2 * U19_exactH + 1, False, "lin")
test_cfg("2*U19_exactH+2  | skip_main | lin", 2 * U19_exactH + 2, False, "lin")
test_cfg("2*U19_exactH+0  | bm_exact  | lin", 2 * U19_exactH + 0, True,  "lin")
test_cfg("2*U19_L6+0      | skip_main | lin", 2 * U19_L6 + 0, False, "lin")
test_cfg("2*U19_L6+1      | skip_main | lin", 2 * U19_L6 + 1, False, "lin")
test_cfg("2*U19_L6+0      | bm_exact  | lin", 2 * U19_L6 + 0, True,  "lin")
test_cfg("2*U19_L6+1      | bm_exact  | lin", 2 * U19_L6 + 1, True,  "lin")

# 2. WAIT A SECOND! Check DIV1_lin (q36_coarse17) AND DIV1(F1=5, adapt=17) AND U_skip WITH TAPS!
print("\n=== 2. Check U19_B with DIFFERENT BM_TAIL (mux_stop=7 vs 3) and skip_main on 70k ===", flush=True)
for ms in (3, 4, 5, 6, 7):
    idx = sub70
    for nm, U in [("U_skip", U_skip), ("2*U19_exactH+0", 2*U19_exactH), ("2*U19_exactH+1", 2*U19_exactH+1), ("2*U19_L6+1", 2*U19_L6+1)]:
        yy, _ = skip_main(q_in[idx], np.minimum(U[idx], 524286), mux_stop=ms)
        ww = observable_lin(yy, k_route[idx])
        m33, wx, _ = solve_lp_3m(ww, k_route[idx], x[idx], target[idx], tol[idx])
        print(f"  [70k] mux_stop={ms} {nm:18s}: M33 = {m33:+13,d}", flush=True)

# 3. WAIT A SECOND! Check U_19 = 2*P_18 + H_19 WITH DIV1_lin (1.5 p^2 + 1.25 p^3) OR DIV1_hyb!
print("\n=== 3. Check if U19_B had P_18 from DIV1_exact / DIV2_exact / DIV1_hyb ===", flush=True)
n_val = x << (2 * k_route)
p_true = 1.0 - np.sqrt(n_val.astype(np.float64)) / (4.0 * d.astype(np.float64))
P18_fl = np.floor(p_true * (2**25)).astype(np.int64)
P18_rn = np.rint(p_true * (2**25)).astype(np.int64)
for nm, P18x in [("P18_round_true", P18_rn), ("P18_floor_true", P18_fl)]:
    p_x = P18x * (2.0 ** -25)
    U19x = 2 * P18x + np.rint((2**26) * (p_x**2 + p_x**3)).astype(np.int64)
    test_cfg(f"{nm} exactH c0=0 | skip_main", 2 * U19x + 0, False, "lin")
    test_cfg(f"{nm} exactH c0=1 | skip_main", 2 * U19x + 1, False, "lin")
    test_cfg(f"{nm} exactH c0=0 | bm_exact",  2 * U19x + 0, True,  "lin")
    test_cfg(f"{nm} exactH c0=2 | skip_main", 2 * U19x + 2, False, "lin")
