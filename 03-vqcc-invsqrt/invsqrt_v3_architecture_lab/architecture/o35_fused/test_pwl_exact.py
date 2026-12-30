# SPDX-License-Identifier: Apache-2.0
"""Check exact piecewise-linear-in-R cubic (K in {0,1,2,3,4,5} / 4) with proper intercepts A[H]
and check exact c3c bit-level decomposition."""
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
mag = np.where(t < 0, ~t, t)
sgn = np.where(t < 0, -1, 1)
M = mag >> 6
H3 = M >> 4
R4 = M & 15

db = np.load(ROOT / "architecture" / "council58" / "p0.npy", mmap_mode="r")
ref = cache()
cfg = json.loads((ROOT / "architecture" / "council58" / "body_select0.json").read_text())
p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
pt = p >> 6; idx = pt + 8192

# Check x=2166, 2693:
for xi in (2166, 2693):
    pp = p[xi-1]; tt = pp >> 6; mm = (tt if tt >= 0 else ~tt) >> 6
    print(f"x={xi}: q={q[xi-1]} k={k[xi-1]} T={tt} M={mm} H={mm>>4} R={mm&15} c3c={c3c[tt+8192]}")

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
    for it in range(25):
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
    diff_cnt = int(np.sum(c_val != c3c)) // 64
    max_d = int(np.max(np.abs(c_val - c3c)))
    print(f"3.13M | {name:30s} | diffM={diff_cnt:3d} maxd={max_d} | old={old_m:10d} | M={best_m:10d} | fails={fails:4d} | C_ph={ph:8.4f} | wx={wx} ({dt:.1f}s)", flush=True)
    return dict(name=name, margin=best_m, old_margin=old_m, fails=fails, phase=ph, worst_x=wx, delta=best_d.tolist())

# Notice! Look at (A4[H] + K[H]*R) >> 2  (where A4[H] is in quarter-units!!)!
# Because A4[H] is STILL just a function of 3-bit H (4 ANDs total!), giving EACH H its own exact rounding offset!
# Let's check exact optimal quarter-unit A4[H] for K = [0, 0, 0, 1, 2, 3, 4, 5] and [0, 0, 1, 1, 2, 3, 4, 5] and [0, 0, 0, 1, 2, 3, 4, 4]!
for nm, K_l, q4, cap60 in [
    ("qPWL_00012345_q1_cap",   [0,0,0,1,2,3,4,5], True,  True),
    ("qPWL_00012345_q0_cap",   [0,0,0,1,2,3,4,5], False, True),
    ("qPWL_00012345_q1_nocap", [0,0,0,1,2,3,4,5], True,  False),
    ("qPWL_00112345_q1_cap",   [0,0,1,1,2,3,4,5], True,  True),
    ("qPWL_00012344_q1_nocap", [0,0,0,1,2,3,4,4], True,  False),
    ("qPWL_00012344_q0_nocap", [0,0,0,1,2,3,4,4], False, False),
    ("qPWL_00112344_q1_nocap", [0,0,1,1,2,3,4,4], True,  False),
]:
    A4 = []
    for h in range(8):
        ms = np.arange(16*h, 16*h + 16)
        us = (2*ms + 1) / 256.0
        target = 64.0 * (us**3)
        rs = ms & 15
        # Try all A4_h in [0..200] to minimize max |((A4_h + K*R)>>2) - target| (with cap if nocap at h=7)
        best_a = 0; best_e = 1e9
        for a4 in range(0, 200):
            pred = (a4 + K_l[h]*rs) >> 2
            if not cap60 and h == 7 and (pred.max() + (1 if q4 else 0)) > 60:
                continue
            e = float(np.max(np.abs(pred - target)))
            if e < best_e: best_e = e; best_a = a4
        if h == 0: best_a = 0
        A4.append(best_a)
    A4_arr = np.array(A4, dtype=np.int64)
    K_arr = np.array(K_l, dtype=np.int64)
    c_mag = (A4_arr[H3] + K_arr[H3]*R4) >> 2
    c4 = (H3 == 7).astype(np.int64) if q4 else 0
    c_v = sgn * c_mag + c4
    if cap60: c_v = np.minimum(c_v, 60)
    print(f"  {nm}: A4={A4} max_c={c_v.max()} min_c={c_v.min()}", flush=True)
    full_test(nm, c_v)

# ALSO TEST: 8th-unit PWL (A8[H] + K8[H]*R) >> 3 with K8 = [0, 1, 1, 2, 4, 6, 8, 10] (ONLY 3 bits of K8: K8 = 2*K4 except H=1,2!)?
# Even cleaner: check K8 = [0, 0, 1, 2, 4, 6, 8, 10] (Wait: 0,0,1,2,4,6,8,10 -> K8 has bits: b3=[0,0,0,0,0,0,1,1], b2=[0,0,0,0,1,1,0,0], b1=[0,0,0,1,0,1,0,1], b0=[0,0,1,0,0,0,0,0]!)
for nm, K8_l, q4, cap60 in [
    ("ePWL_0012468A_q1_cap",   [0,0,1,2,4,6,8,10], True,  True),
    ("ePWL_0012468A_q1_nocap", [0,0,1,2,4,6,8,10], True,  False),
    ("ePWL_00124688_q1_nocap", [0,0,1,2,4,6,8,8],  True,  False),
    ("ePWL_0013468A_q1_cap",   [0,0,1,3,4,6,8,10], True,  True),
]:
    A8 = []
    for h in range(8):
        ms = np.arange(16*h, 16*h + 16)
        us = (2*ms + 1) / 256.0
        target = 64.0 * (us**3)
        rs = ms & 15
        best_a = 0; best_e = 1e9
        for a8 in range(0, 400):
            pred = (a8 + K8_l[h]*rs) >> 3
            if not cap60 and h == 7 and (pred.max() + (1 if q4 else 0)) > 60:
                continue
            e = float(np.max(np.abs(pred - target)))
            if e < best_e: best_e = e; best_a = a8
        if h == 0: best_a = 0
        A8.append(best_a)
    A8_arr = np.array(A8, dtype=np.int64)
    K8_arr = np.array(K8_l, dtype=np.int64)
    c_mag = (A8_arr[H3] + K8_arr[H3]*R4) >> 3
    c4 = (H3 == 7).astype(np.int64) if q4 else 0
    c_v = sgn * c_mag + c4
    if cap60: c_v = np.minimum(c_v, 60)
    print(f"  {nm}: A8={A8} max_c={c_v.max()} min_c={c_v.min()}", flush=True)
    full_test(nm, c_v)
