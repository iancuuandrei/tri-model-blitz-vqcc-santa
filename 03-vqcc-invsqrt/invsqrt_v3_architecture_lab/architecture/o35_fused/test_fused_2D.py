# SPDX-License-Identifier: Apache-2.0
"""Compare exact Toffoli cost of:
(A) Direct algebraic exact c3c = min(binom_cubic_a1_m6_7bit(T, 6), 60)
(B) Exact zero-multiply fusedXOR in 2*D (1 extra bit col -3!) with K8 = [0,1,1,2,4,6,8,10] + qR
Also check if (B) passes ALL 3,133,452 inputs with margin >= 25M!"""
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
Z = [None, (t < 0).astype(np.int64)] + [((~t) >> (14 - i)) & 1 for i in range(2, 15)]
D = np.zeros_like(t)
for i in range(1, 15):
    for j in range(i + 1, 15):
        if i + j <= 16:
            D += (Z[i] ^ Z[j]) << (16 - i - j)

s = Z[1]
mag = np.where(t < 0, ~t, t)
M = mag >> 6; H3 = M >> 4; R4 = M & 15
h2 = (H3 >> 2) & 1; h1 = (H3 >> 1) & 1; h0 = H3 & 1
r3 = (R4 >> 3) & 1; r2 = (R4 >> 2) & 1; r1 = (R4 >> 1) & 1; r0 = R4 & 1

# WAIT A SECOND!! Look at what happens in 2*D units (unit = 1/8 of H = 1/4 of c):
# In 2*D units:
#   -4 * c_true(H, R) = -(1-2s) * (A4[H] + 4*k3*R4 + 2*k2*R4 + 1*k1*R4 + ... )
# Check! With OUR EXACT ZERO-AND IDENTITY:
#   -(1-2s) * 2 * k * R4 = (R4 ^ k ^ s) - (R4 ^ s) + 15*s - 15*(k ^ s) !!
# LOOK AT THE WEIGHTS IN 2*D UNITS (where 8 = bit 0 of X, 4 = col -1, 2 = col -2, 1 = col -3):
#   - 4 * k3 * R4  -> shifted left by 1:  2 * ((R4 ^ k3 ^ s) - (R4 ^ s) + ...)  [4 bits at cols -2,-1,0,1!!]
#   - 2 * k2 * R4  -> unshifted:          1 * ((R4 ^ k2 ^ s) - (R4 ^ s) + ...)  [4 bits at cols -3,-2,-1,0!!]
#   - 1 * k1 * R4  -> (R4>>1) unshifted:  1 * (((R4>>1) ^ k1 ^ s) - ((R4>>1)^s)) [3 bits at cols -3,-2,-1!!]
#   - 0.5*k0 * R4  -> (R4>>2) unshifted:  1 * (((R4>>2) ^ k0 ^ s) - ((R4>>2)^s)) [2 bits at cols -3,-2!!]
# NO STAIRCASE JUMPS AT ALL ON H=4,5,6,7!! AND ZERO MULTIPLICATIONS!!
# Let's test THIS on ALL 3,133,452 inputs right now!!

db = np.load(ROOT / "architecture" / "council58" / "p0.npy", mmap_mode="r")
ref = cache()
cfg = json.loads((ROOT / "architecture" / "council58" / "body_select0.json").read_text())
p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
pt = p >> 6; idx = pt + 8192

M_all = np.arange(128, dtype=np.int64)
H_all = M_all >> 4; R_all = M_all & 15
u_all = (2*M_all + 1) / 256.0
tgt_2D = 256.0 * (u_all**3)  # exact magnitude in 2*D units (= 4 * c_mag, range 0..253!)

k3_a = ((H_all >> 2) & (H_all >> 1)) & 1
k2_a = ((H_all >> 2) & (1 - ((H_all >> 1) & 1)))
k1_a = (H_all & 1) & (((H_all >> 2) | (H_all >> 1)) & 1)
k0_a = (1 - ((H_all >> 2) & 1)) & (((H_all >> 1) ^ H_all) & 1)
qR_a = (R_all >= 12).astype(np.int64)

def full_test_2D(name, D2_cub):
    t0 = time.perf_counter()
    # H = 4095 - ((2*D + D2_cub + rnd) >> 3)
    H_arr = 4095 - ((2*D + D2_cub + 1) >> 3)
    f = 2 * H_arr + (t & 1)
    dups = SA.all_pairs(f)
    u = 2 * p + f[idx]
    umin, umax = int(u.min()), int(u.max())
    ovf = int(np.sum((u < -(1 << 20)) | (u >= (1 << 20))))
    d = 2 * q + 1
    h_main = ((1 << 27) + u) // (d << 15)
    if ovf > 0 or dups > 0 or h_main.min() < 16 or h_main.max() > 31:
        print(f"SKIP {name:34s}: dups={dups} ovf={ovf} U=[{umin},{umax}] H=[{int(h_main.min())},{int(h_main.max())}]", flush=True)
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
    print(f"3.13M | {name:34s} | U=[{umin:8d},{umax:8d}] | old={old_m:10d} | M={best_m:10d} | fails={fails:3d} | C_ph={ph:8.4f} | wx={wx} ({dt:.1f}s)", flush=True)
    return dict(name=name, margin=best_m, old_margin=old_m, fails=fails, phase=ph, worst_x=wx, u_range=[umin, umax])

# Test 2*D zero-multiply fused XOR cubic!
for nm, use_k0, use_qR, use_q4, cap_s in [
    ("fused2D_3k_noqR_q4_r14s16", False, False, True,  16),
    ("fused2D_4k_noqR_q4_r14s16", True,  False, True,  16),
    ("fused2D_4k_qR_q4_r14s16",   True,  True,  True,  16),
    ("fused2D_3k_qR_q4_r14s16",   False, True,  True,  16),
    ("fused2D_4k_qR_noq4_r14s16", True,  True,  False, 16),
]:
    slope_a = 4*k3_a*R_all + 2*k2_a*R_all + 2*k1_a*(R_all>>1) + (2*k0_a*(R_all>>2) if use_k0 else 0)
    A2 = []; Q2 = []
    for h in range(8):
        sl = slice(16*h, 16*h+16)
        best = (1e9, 0, 0)
        for qw in ((0, 2, 4) if use_qR else (0,)):
            for a in range(0, 200):
                pr = a + slope_a[sl] + qw * qR_a[sl]
                err = float(np.max(np.abs(pr - tgt_2D[sl])))
                if err < best[0]: best = (err, a, qw)
        A2.append(best[1]); Q2.append(best[2])
    A2[0] = 0
    k3_t = h2 & h1; k2_t = h2 & (1 - h1)
    k1_t = h0 & (h2 | h1); k0_t = (1 - h2) & (h1 ^ h0)
    qR_t = r3 & r2
    mag_2D = np.array(A2)[H3] + 4*k3_t*R4 + 2*k2_t*R4 + 2*k1_t*(R4>>1) + (2*k0_t*(R4>>2) if use_k0 else 0) + np.array(Q2)[H3]*qR_t
    c4_2D = 4 * (h2 & h1 & h0) if use_q4 else 0
    D2_cub = -(1 - 2*s) * mag_2D - c4_2D + cap_s * ((1 - s) & h2 & h1 & h0 & r3 & r2 & r1)
    print(f"  [{nm}] A2={A2} Q2={Q2}", flush=True)
    full_test_2D(nm, D2_cub)
