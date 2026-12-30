# SPDX-License-Identifier: Apache-2.0
"""Test ultra-cheap algebraic piecewise-linear-in-R cubic (H=3b, R=4b) on ALL 3,133,452 inputs!
Uses ONLY 3-bit H = (h2, h1, h0) (<= 4 ANDs total!) and exact XOR-identity for k*R (0 ANDs!)."""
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
H_base = (sq + c3c + 1) >> 1
mag = np.where(t < 0, ~t, t)
sgn = np.where(t < 0, -1, 1)
M = mag >> 6          # 7 bits: 0..127
H3 = M >> 4           # 3 bits: 0..7
R4 = M & 15           # 4 bits: 0..15

# First check exact error of PWL cubics vs c3c AND exact_c = sgn*64*u^3 + 0.5*u^4!
u_real = (2*mag + 1) / float(1<<14)
exact_c = sgn * 64.0 * (u_real**3) + 0.5 * (u_real**4)

# For each H in 0..7, find best (A[H], K[H]) where c_mag(H, R) = A[H] + ((K[H] * R + rnd) >> 2)
# (in units of 1/4 per R, so 3-bit K in 0..7) AND also test K in units of 1/8 (4-bit K) or 1/2 (2-bit K)!
def best_pwl(K_list, shift=2, rnd=2, include_c4=True, cap60=True):
    K_arr = np.array(K_list, dtype=np.int64)
    # Optimize integer intercept A[h] for each h=0..7 to minimize max |c_pwl - exact_c| on |T|<=8128!
    A_list = []
    for h in range(8):
        # For M in [16*h .. 16*h + 15], compare A + ((K[h]*R + rnd)>>shift) against true 64*u^3
        ms = np.arange(16*h, 16*h + 16)
        us = (2*ms + 1) / 256.0
        target = 64.0 * (us**3)
        rs = ms & 15
        slope_part = (K_list[h] * rs + rnd) >> shift
        # Minimax integer A:
        diff = target - slope_part
        A_opt = int(round(0.5 * (diff.min() + diff.max())))
        if h == 0: A_opt = 0
        A_list.append(A_opt)
    A_arr = np.array(A_list, dtype=np.int64)
    c_mag = A_arr[H3] + ((K_arr[H3] * R4 + rnd) >> shift)
    c4 = (H3 == 7).astype(np.int64) if include_c4 else 0
    c_val = sgn * c_mag + c4
    if cap60:
        c_val = np.minimum(c_val, 60)
    err = np.max(np.abs(c_val[64:-64] - exact_c[64:-64]))
    err_c3c = np.max(np.abs(c_val[64:-64] - c3c[64:-64]))
    return A_list, c_val, float(err), float(err_c3c)

db = np.load(ROOT / "architecture" / "council58" / "p0.npy", mmap_mode="r")
ref = cache()
cfg = json.loads((ROOT / "architecture" / "council58" / "body_select0.json").read_text())
p = db["p"].astype(np.int64)
q = db["q"].astype(np.int64)
k = db["k"].astype(np.int64)
pt = p >> 6
idx = pt + 8192

def full_test(name, c_val):
    t0 = time.perf_counter()
    H_arr = (sq + c_val + 1) >> 1
    f = 2 * H_arr + (t & 1)
    dups = SA.all_pairs(f)
    u = 2 * p + f[idx]
    umin, umax = int(u.min()), int(u.max())
    ovf = int(np.sum((u < -(1 << 20)) | (u >= (1 << 20))))
    d = 2 * q + 1
    h_main = ((1 << 27) + u) // (d << 15)
    hmin, hmax = int(h_main.min()), int(h_main.max())
    if ovf > 0 or dups > 0 or hmin < 16 or hmax > 31:
        print(f"SKIP {name:34s}: dups={dups} ovf={ovf} U=[{umin},{umax}] H=[{hmin},{hmax}]", flush=True)
        return None
    w_all = np.empty(N, dtype=np.int64)
    err_all = np.empty(N, dtype=np.int64)
    for sl in batches():
        d_sl = db[sl]
        u_sl = u[sl]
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
    for it in range(25):
        A_m = ((w_all[ix, None] >> bits) & 1).astype(np.float64)
        a_ub = np.vstack([np.column_stack([A_m, np.ones(len(ix))]), np.column_stack([-A_m, np.ones(len(ix))])])
        b_ub = np.r_[(tol_all[ix] - err_all[ix]) / S_sc, (tol_all[ix] + err_all[ix]) / S_sc]
        lp = linprog([0]*33 + [-1], A_ub=a_ub, b_ub=b_ub, bounds=(None, None), options=dict(threads=1))
        if not lp.success:
            break
        ub = float(lp.x[-1] * S_sc)
        d_new = np.rint(lp.x[:-1] * S_sc).astype(np.int64)
        sl_cur = tol_all - np.abs(err_all + apply(w_all, d_new))
        m_now = int(sl_cur.min())
        if m_now > best_m:
            best_m = m_now; best_d = d_new.copy()
        if best_m >= ub - 100 or ub < 0:
            break
        ix_next = np.union1d(ix, np.argpartition(sl_cur, 1500)[:1500])
        if len(ix_next) == len(ix):
            break
        ix = ix_next
    dt = time.perf_counter() - t0
    ph = objective(best_m) if best_m > 0 else float("inf")
    fails = int(np.sum((tol_all - np.abs(err_all + apply(w_all, best_d))) <= 0))
    wx = int(np.argmin(tol_all - np.abs(err_all + apply(w_all, best_d)))) + 1
    print(f"3.13M | {name:32s} | U=[{umin:8d},{umax:8d}] | old={old_m:10d} | M={best_m:10d} | fails={fails:4d} | C_ph={ph:8.4f} | wx={wx} ({dt:.1f}s)", flush=True)
    return dict(name=name, margin=best_m, old_margin=old_m, ub=ub, fails=fails, phase=ph, worst_x=wx, u_range=[umin, umax])

# Test ultra-clean PWL candidates (NO cap60 needed if max <= 60!!):
pwl_specs = [
    # (name, K_list, shift, rnd, include_c4, cap60, A_override)
    ("pwl2b_K00001122_nocap",   [0,0,0,0,1,1,2,2], 1, 1, False, False, [0,0,1,4,8,17,28,45]),
    ("pwl2b_K00011222_nocap",   [0,0,0,1,1,2,2,2], 1, 0, False, False, [0,0,1,3,9,16,28,45]),
    ("pwl3b_K00012344_nocap",   [0,0,0,1,2,3,4,4], 2, 2, False, False, [0,0,1,3,8,16,27,45]),
    ("pwl3b_K00012344_q4_nocap",[0,0,0,1,2,3,4,4], 2, 2, True,  False, [0,0,1,3,8,16,27,44]),
    ("pwl3b_K00112344_nocap",   [0,0,1,1,2,3,4,4], 2, 2, False, False, [0,0,0,3,8,16,27,45]),
    ("pwl3b_K00112344_q4_nocap",[0,0,1,1,2,3,4,4], 2, 2, True,  False, [0,0,0,3,8,16,27,44]),
    ("pwl3b_K00012345_q4_nocap",[0,0,0,1,2,3,4,5], 2, 2, True,  False, [0,0,1,3,8,16,27,41]),
    ("pwl3b_K00122345_q4_nocap",[0,0,1,2,2,3,4,5], 2, 2, True,  False, [0,0,0,2,8,16,27,41]),
    ("pwl3b_K00012345_nocap",   [0,0,0,1,2,3,4,5], 2, 2, False, False, [0,0,1,3,8,16,27,42]),
    ("pwl3b_K00012345_auto",    [0,0,0,1,2,3,4,5], 2, 2, True,  True,  None),
    ("pwl3b_K00012345_q0_cap",  [0,0,0,1,2,3,4,5], 2, 2, False, True,  None),
    # EVEN SIMPLER! 2-BIT SLOPE IN D-UNITS (shift=1 -> K/2 per R, ONLY 2 SLOPE BITS k1, k0!!):
    # Wait: K in {0,1,2,3} with shift=1 means slopes {0, 0.5, 1.0, 1.5} per R!
    # Check H=0..7 true slopes: [0, 0.05, 0.19, 0.42, 0.75, 1.17, 1.69, 2.30] / 2?!
    # NO!! True d(64*u^3)/dM = 192 * (M/128)^2 / 128 = 1.5 * (M/128)^2 !!
    # At H=0..7, M/128 = (2H+1)/16:
    #   H=0: 0.006, H=1: 0.053, H=2: 0.146, H=3: 0.287, H=4: 0.475, H=5: 0.709, H=6: 0.990, H=7: 1.318 !!
    # OMG!! MAX SLOPE IS ONLY 1.318 per R!!
    # So K in {0, 1, 2, 3} with shift=2 (slopes 0, 0.25, 0.5, 0.75) vs {0, 1, 2, 3, 4, 5} with shift=2 (0..1.25)!
    # WAIT: What if ONLY 2 SLOPE BITS with weights (1/4, 1) -> slopes {0, 0.25, 1.0, 1.25} or (1/2, 1) -> {0, 0.5, 1.0, 1.5}?!
    ("pwl_2bit_0_05_10_125",    [0,0,0,1,2,3,4,5], 2, 1, True,  False, [0,0,1,3,8,16,27,41]),
]

for nm, Kl, sh, rd, iq4, c60, A_ov in pwl_specs:
    A_auto, c_v, err_ex, err_b = best_pwl(Kl, sh, rd, iq4, c60)
    if A_ov is not None:
        A_arr = np.array(A_ov, dtype=np.int64)
        K_arr = np.array(Kl, dtype=np.int64)
        c_mag = A_arr[H3] + ((K_arr[H3] * R4 + rd) >> sh)
        c4 = (H3 == 7).astype(np.int64) if iq4 else 0
        c_v = sgn * c_mag + c4
        if c60: c_v = np.minimum(c_v, 60)
        err_ex = float(np.max(np.abs(c_v[64:-64] - exact_c[64:-64])))
        err_b = float(np.max(np.abs(c_v[64:-64] - c3c[64:-64])))
        A_use = A_ov
    else:
        A_use = A_auto
    print(f"  {nm:28s}: K={Kl} A={A_use} c_range=[{c_v.min()},{c_v.max()}] max_err_ex={err_ex:.2f} max_diff_c3c={err_b:.0f}", flush=True)
    full_test(nm, c_v)
