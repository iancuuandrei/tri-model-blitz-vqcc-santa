# SPDX-License-Identifier: Apache-2.0
"""Verify the actual fitted A8/Q8 and A4/Q4 PWL+qR cubics on ALL 3,133,452 inputs!
Also check exact U[0] parity sensitivity and simple cap-60."""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "architecture" / "council58"))
sys.path.insert(0, str(ROOT / "architecture" / "council58" / "engine"))
sys.path.insert(0, str(ROOT / "architecture" / "neon58_short"))
import short_audit as SA
from round_lp import cache, batches, apply, objective, N
from short_end import inputs

t, sq, c3 = SA.formula(0)
c3c = np.minimum(c3, 60)
M_all = np.arange(128, dtype=np.int64)
H_all = M_all >> 4; R_all = M_all & 15; r_all = 2*R_all + 1
c3_mag = (32*(H_all**3) + 3*(H_all**2)*r_all + ((3*H_all*(r_all**2)+16)>>5) + 128) >> 8
qR = (R_all >= 12).astype(np.int64)

db = np.load(ROOT / "architecture" / "council58" / "p0.npy", mmap_mode="r")
ref = cache()
cfg = json.loads((ROOT / "architecture" / "council58" / "body_select0.json").read_text())
p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
pt = p >> 6; idx = pt + 8192
mag = np.where(t < 0, ~t, t); sgn = np.where(t < 0, -1, 1)
M_t = mag >> 6; H_t = M_t >> 4; R_t = M_t & 15

def full_test(name, c_mag_128, cap_mode="cap60"):
    t0 = time.perf_counter()
    c4_128 = (H_all == 7).astype(np.int64)
    c_val = sgn * c_mag_128[M_t] + c4_128[M_t]
    if cap_mode == "cap60":
        c_val = np.minimum(c_val, 60)
    elif cap_mode == "m125":
        # Exact cap-60 on c3c is ONLY M in {125, 126, 127} (H=7, R>=13) when s=0!
        # Wait: at M=125,126,127, c3_mag+1 = 61, 63, 64 -> cap to 60 subtracts (1, 3, 4)!
        # What if we just subtract 4 when (s=0, H=7, R>=13)?! (1 AND gate on H=7 & R>=13!)
        c_val = c_val - np.where((sgn == 1) & (H_t == 7) & (R_t >= 13), 4, 0)
    elif cap_mode == "r14":
        # Wait: at M=125 (c=61), does U actually overflow?! Let's check!
        # Only M=126 (c=63) and M=127 (c=64) hit U>=2^20? Let's test subtracting 4 ONLY at (s=0, H=7, R>=14 = r3&r2&r1)!
        c_val = c_val - np.where((sgn == 1) & (H_t == 7) & (R_t >= 14), 4, 0)
    H_arr = (sq + c_val + 1) >> 1
    f = 2 * H_arr + (t & 1)
    dups = SA.all_pairs(f)
    u = 2 * p + f[idx]
    umin, umax = int(u.min()), int(u.max())
    ovf = int(np.sum((u < -(1 << 20)) | (u >= (1 << 20))))
    d = 2 * q + 1
    h_main = ((1 << 27) + u) // (d << 15)
    if ovf > 0 or dups > 0 or h_main.min() < 16 or h_main.max() > 31:
        print(f"SKIP {name:30s}: dups={dups} ovf={ovf} U=[{umin},{umax}] H=[{int(h_main.min())},{int(h_main.max())}]", flush=True)
        return None
    w_all = np.empty(N, dtype=np.int64)
    err_all = np.empty(N, dtype=np.int64)
    for sl in batches():
        d_sl = db[sl]; u_sl = u[sl]
        keys, A = inputs(d_sl, u_sl & ~1)
        sel = [keys.index(tuple(bb)) for bb in cfg["cnot"]]
        act = u_sl ^ np.bitwise_xor.reduce(A[:, sel], 1)
        y_sl, _ = SA.E.main_m(d_sl["q"].astype(np.int64), act, 6)
        w_sl = SA.T.obs_standard(y_sl, d_sl["k"].astype(np.int64))
        w_all[sl] = w_sl
        err_all[sl] = ((w_sl.astype(np.uint64) << 28) - ref["ref"][sl]).view(np.int64)
    tol_all = ref["tol"]
    bits = np.arange(33, dtype=np.int64)
    S_sc = float(1 << 28)
    d_cur = np.array(cfg["phase_fit"]["delta"], dtype=np.int64)
    sl_cur = tol_all - np.abs(err_all + apply(w_all, d_cur))
    old_m = int(sl_cur.min())
    ix = np.unique(np.r_[np.arange(256), np.argpartition(sl_cur, 2000)[:2000]])
    best_m = old_m; best_d = d_cur.copy(); ub = 1e18
    for _ in range(25):
        A_m = ((w_all[ix, None] >> bits) & 1).astype(np.float64)
        a_ub = np.vstack([np.column_stack([A_m, np.ones(len(ix))]), np.column_stack([-A_m, np.ones(len(ix))])])
        b_ub = np.r_[(tol_all[ix] - err_all[ix]) / S_sc, (tol_all[ix] + err_all[ix]) / S_sc]
        lp = linprog([0]*33 + [-1], A_ub=a_ub, b_ub=b_ub, bounds=(None, None), options=dict(threads=1))
        if not lp.success: break
        ub = float(lp.x[-1] * S_sc)
        d_new = np.rint(lp.x[:-1] * S_sc).astype(np.int64)
        sl_cur = tol_all - np.abs(err_all + apply(w_all, d_new))
        m_now = int(sl_cur.min())
        if m_now > best_m: best_m = m_now; best_d = d_new.copy()
        if best_m >= ub - 100 or ub < 0: break
        ix_next = np.union1d(ix, np.argpartition(sl_cur, 1500)[:1500])
        if len(ix_next) == len(ix): break
        ix = ix_next
    dt = time.perf_counter() - t0
    ph = objective(best_m) if best_m > 0 else float("inf")
    fails = int(np.sum((tol_all - np.abs(err_all + apply(w_all, best_d))) <= 0))
    wx = int(np.argmin(tol_all - np.abs(err_all + apply(w_all, best_d)))) + 1
    diffs = int(np.sum(c_mag_128 != c3_mag))
    print(f"3.13M | {name:30s} | diffM={diffs:2d} | old={old_m:10d} | M={best_m:10d} | fails={fails:3d} | C_ph={ph:8.4f} | wx={wx} ({dt:.1f}s)", flush=True)
    return best_m

# 1. Baseline exact c3_mag with simple r14 / m125 cap vs exact cap60!
full_test("exact_c3_cap60", c3_mag, "cap60")
full_test("exact_c3_cap_r14_sub4", c3_mag, "r14")
full_test("exact_c3_cap_m125_sub4", c3_mag, "m125")

# 2. K_0112468A with exact fitted A8, Q8 (6 diffs out of 128!)
cm_6 = (np.array([0,0,11,30,64,124,216,350])[H_all] + np.array([0,1,1,2,4,6,8,10])[H_all]*R_all + np.array([0,0,2,4,0,0,0,6])[H_all]*qR) >> 3
full_test("K8_0112468A_qR_cap60", cm_6, "cap60")
full_test("K8_0112468A_qR_r14", cm_6, "r14")

# 3. K_0012468A with exact fitted A8, Q8 (6 diffs out of 128!)
cm_6b = (np.array([0,6,11,30,64,124,216,350])[H_all] + np.array([0,0,1,2,4,6,8,10])[H_all]*R_all + np.array([0,2,2,4,0,0,0,6])[H_all]*qR) >> 3
full_test("K8_0012468A_qR_cap60", cm_6b, "cap60")

# 4. K_0112458A with exact fitted A8, Q8 (4 diffs out of 128!)
cm_4 = (np.array([0,0,11,30,64,131,216,350])[H_all] + np.array([0,1,1,2,4,5,8,10])[H_all]*R_all + np.array([0,0,2,4,0,8,0,6])[H_all]*qR) >> 3
full_test("K8_0112458A_qR_cap60", cm_4, "cap60")
full_test("K8_0112458A_qR_r14", cm_4, "r14")

# 5. QUARTER-UNIT K4_00012345 (ONLY 2 ANDs for K4!!) with exact fitted A4, Q4 (11 diffs out of 128!)
cm_q4 = (np.array([0,3,11,15,32,62,108,175])[H_all] + np.array([0,0,0,1,2,3,4,5])[H_all]*R_all + np.array([0,1,1,2,0,0,0,3])[H_all]*qR) >> 2
full_test("K4_00012345_qR_cap60", cm_q4, "cap60")
full_test("K4_00012345_qR_r14", cm_q4, "r14")

# 6. EVEN SIMPLER Q4! Same bit for H in {1,2,3,7}, weight 2 at H=3,7 -> check Q4 = [0,1,1,2,0,0,0,2] and [0,2,0,2,0,0,0,2]!
cm_q4s = (np.array([0,3,11,15,32,62,108,175])[H_all] + np.array([0,0,0,1,2,3,4,5])[H_all]*R_all + np.array([0,1,1,2,0,0,0,2])[H_all]*qR) >> 2
full_test("K4_00012345_qRs_r14", cm_q4s, "r14")
