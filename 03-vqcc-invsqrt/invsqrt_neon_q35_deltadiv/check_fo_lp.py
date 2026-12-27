import os
os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X
from lp_solver import solve_lp_w26

target, tol = get_reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x); Q, _ = ref_root(n, 7); d = 2 * Q + 1; delta = n - 16 * d * d
_, v1 = nr_div_line(delta, d, 9, [0,0,0,0,1,2,3,4], F_shift=4)
_, v2 = nr_div_line(v1, d, 10, [0,0,0,1,2,3,4,5], F_shift=0)
U = -(v2 + 1) >> 1
T11 = np.arange(1 << 11, dtype=np.int64)
S11 = sum(((T11 >> i) & 1) << (2 * i - 12) for i in range(6, 11))
S10 = np.zeros(1 << 11, dtype=np.int64); S9 = np.zeros(1 << 11, dtype=np.int64)
for j in range(11):
    tj = (T11 >> j) & 1
    for i in range(j):
        ti = (T11 >> i) & 1
        if i + j >= 11: S11 += (ti & tj) << (i + j - 11)
        elif i + j == 10: S10 += (ti & tj)
        elif i + j == 9: S9 += (ti & tj)
hq = (3 * S11 + 2 * S10 + S9 + ((T11 >> 5) & 1) + 1) >> 1
cub5 = np.array([0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,2,2,2,3,3,3,4,5,5,6,6,7,8,9,9], dtype=np.int64)
h_hw = np.stack([hq + cub5[T11 >> 6], np.maximum(hq - cub5[T11 >> 6], 0)], axis=0)
su = (U < 0).astype(np.int64); Tu = np.where(U < 0, ~U, U)
U_tot = U + h_hw[su, Tu >> 7]
for bt in (5, 4):
    Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, 7, bt=bt)
    for fo in (False, True):
        lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7, free_offset=fo)
        m_v = lp["final_margin"]; wr = lp["worst_ratio"]; wx = lp["worst_rat_x"]; cr = lp["c_rot"]; off = lp["offset_u64"]
        print(f"bt={bt} free_offset={str(fo):5s}: margin={m_v:+.3e} ({wr:.5f}x @x={wx}), C33={cr:.3f}, off={off:#x}", flush=True)
