# SPDX-License-Identifier: Apache-2.0
"""Test exact-centered PWL cubics (matching c3_mag at H=0..7) on ALL 3,133,452 inputs!
ZERO changes to back_without_t.kmx CNOTs!"""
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

# Extract exact c3_mag[0..127]
M_all = np.arange(128)
H_all = M_all >> 4; R_all = M_all & 15; r_all = 2*R_all + 1
c3_mag_ex = (32*(H_all**3) + 3*(H_all**2)*r_all + ((3*H_all*(r_all**2)+16)>>5) + 128) >> 8

# Find exact A4[h] and A8[h] minimizing sum((pred - c3_mag_ex)^2) (with max diff <= 1) for each h!
def fit_A(K_l, sh):
    A_l = []
    for h in range(8):
        rs = np.arange(16)
        tgt = c3_mag_ex[16*h : 16*h + 16]
        best = (1e9, 1e9, 0)
        for a in range(0, 60 << sh):
            pr = (a + K_l[h]*rs) >> sh
            diff = np.abs(pr - tgt)
            key = (int(diff.max()), int(np.sum(diff)), a)
            if key < best:
                best = key
        A_l.append(best[2])
    return A_l

db = np.load(ROOT / "architecture" / "council58" / "p0.npy", mmap_mode="r")
ref = cache()
cfg = json.loads((ROOT / "architecture" / "council58" / "body_select0.json").read_text())
p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
pt = p >> 6; idx = pt + 8192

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
        print(f"SKIP {name:30s}: dups={dups} ovf={ovf} U=[{umin},{umax}] H=[{hmin},{hmax}]", flush=True)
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
    print(f"3.13M | {name:28s} | diffM={diff_cnt:3d} maxd={max_d} | old={old_m:10d} | M={best_m:10d} (UB={ub:10.0f}) | fails={fails:4d} | C_ph={ph:8.4f} | wx={wx} ({dt:.1f}s)", flush=True)
    return dict(name=name, margin=best_m, old_margin=old_m, fails=fails, phase=ph, worst_x=wx, delta=best_d.tolist())

specs = [
    ("qPWL_00012345_fit_q1_cap",  [0,0,0,1,2,3,4,5], 2, True,  True),
    ("qPWL_00112345_fit_q1_cap",  [0,0,1,1,2,3,4,5], 2, True,  True),
    ("qPWL_00112345_fit_q0_cap",  [0,0,1,1,2,3,4,5], 2, False, True),
    ("qPWL_00012345_fit_q0_cap",  [0,0,0,1,2,3,4,5], 2, False, True),
    ("ePWL_0012468A_fit_q1_cap",  [0,0,1,2,4,6,8,10], 3, True, True),
    ("ePWL_0112468A_fit_q1_cap",  [0,1,1,2,4,6,8,10], 3, True, True),
    ("ePWL_0113468A_fit_q1_cap",  [0,1,1,3,4,6,8,10], 3, True, True),
    ("ePWL_0013468B_fit_q1_cap",  [0,0,1,3,4,6,8,11], 3, True, True),
    ("ePWL_0113468B_fit_q1_cap",  [0,1,1,3,4,6,8,11], 3, True, True),
    # ALSO TEST: EXACT qPWL with NO CAP60 needed if H=7 is 45 + R (max = 60!!):
    ("qPWL_00112344_fit_q0_nocap",[0,0,1,1,2,3,4,4], 2, False, False),
    ("ePWL_01134688_fit_q0_nocap",[0,1,1,3,4,6,8,8], 3, False, False),
]

for nm, Kl, sh, q4, cap60 in specs:
    Al = fit_A(Kl, sh)
    if not cap60:
        # ensure max at h=7 <= 60 (minus q4)
        while ((Al[7] + Kl[7]*15) >> sh) + (1 if q4 else 0) > 60:
            Al[7] -= 1
    c_mag = (np.array(Al)[H3] + np.array(Kl)[H3]*R4) >> sh
    c4 = (H3 == 7).astype(np.int64) if q4 else 0
    c_v = sgn * c_mag + c4
    if cap60: c_v = np.minimum(c_v, 60)
    print(f"  {nm:28s}: A={Al} max_diff_c3_mag={int(np.max(np.abs(((np.array(Al)[H_all]+np.array(Kl)[H_all]*R_all)>>sh)-c3_mag_ex)))}", flush=True)
    full_test(nm, c_v)
