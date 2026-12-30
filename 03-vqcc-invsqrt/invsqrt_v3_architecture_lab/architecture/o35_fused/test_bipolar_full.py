# SPDX-License-Identifier: Apache-2.0
"""Test balanced pure-XOR bipolar cubics (ZERO ANDs in cubic!) on FULL 3,133,452 domain."""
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
Z = [None, (t < 0).astype(np.int64)] + [((~t) >> (14 - i)) & 1 for i in range(2, 15)]
D = np.zeros_like(t)
for i in range(1, 15):
    for j in range(i + 1, 15):
        if i + j <= 16:
            D += (Z[i] ^ Z[j]) << (16 - i - j)

db = np.load(ROOT / "architecture" / "council58" / "p0.npy", mmap_mode="r")
ref = cache()
cfg = json.loads((ROOT / "architecture" / "council58" / "body_select0.json").read_text())
p = db["p"].astype(np.int64)
q = db["q"].astype(np.int64)
k = db["k"].astype(np.int64)
pt = p >> 6
idx = pt + 8192

def make_Dc(lin_w, tri_w, cap_and=False):
    Dc = np.zeros_like(t)
    wsum = 0
    for j, wt in lin_w.items():
        Dc += wt * Z[j]; wsum += wt
    for i in range(1, 15):
        for j in range(i+1, 15):
            for kk in range(j+1, 15):
                wt = tri_w.get(i+j+kk, 0)
                if wt:
                    Dc += wt * (Z[i] ^ Z[j] ^ Z[kk]); wsum += wt
    if cap_and:
        # 1-gate positive cap: when Z1=Z2=Z3=Z4=Z5=0 (|T|>=15/16, positive), add +4 to Dc (sub 2 from c)
        # Or simpler: when Z1=Z2=Z3=0 (pos, top 3 bits 0 -> T>=6144), add +2!
        # Wait: even simpler, check ~Z1 & ~Z2 & ~Z3 & ~Z4:
        hi = ((1 - Z[1]) & (1 - Z[2]) & (1 - Z[3]) & (1 - Z[4]))
        Dc += 4 * hi
    return Dc, wsum

def eval_full_313M(name, H_arr):
    t0 = time.perf_counter()
    f = 2 * H_arr + (t & 1)
    dups = SA.all_pairs(f)
    u = 2 * p + f[idx]
    umin, umax = int(u.min()), int(u.max())
    ovf = int(np.sum((u < -(1 << 20)) | (u >= (1 << 20))))
    d = 2 * q + 1
    h_main = ((1 << 27) + u) // (d << 15)
    hmin, hmax = int(h_main.min()), int(h_main.max())
    if ovf > 0 or dups > 0 or hmin < 16 or hmax > 31:
        print(f"SKIP {name}: dups={dups} ovf={ovf} U=[{umin},{umax}] H=[{hmin},{hmax}]", flush=True)
        return None
    # Compute ALL 3,133,452 observables w and errors err with exact cfg['cnot']!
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
    # Run exact cutting-plane LP on ALL 3,133,452 inputs (mask=0, bias=0, 33 angles)!
    bits = np.arange(33, dtype=np.int64)
    S_sc = float(1 << 28)
    d_cur = np.array(cfg["phase_fit"]["delta"], dtype=np.int64)
    sl_cur = tol_all - np.abs(err_all + apply(w_all, d_cur))
    ix = np.unique(np.r_[np.arange(256), np.argpartition(sl_cur, 2000)[:2000]])
    best_m = int(sl_cur.min()); best_d = d_cur.copy(); ub = 1e18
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
        worst_new = np.argpartition(sl_cur, 1500)[:1500]
        ix_next = np.union1d(ix, worst_new)
        if len(ix_next) == len(ix):
            break
        ix = ix_next
    dt = time.perf_counter() - t0
    ph = objective(best_m) if best_m > 0 else float("inf")
    wx = int(np.argmin(tol_all - np.abs(err_all + apply(w_all, best_d)))) + 1
    fails = int(np.sum((tol_all - np.abs(err_all + apply(w_all, best_d))) <= 0))
    print(f"FULL 3.13M | {name:34s} | U=[{umin:8d},{umax:8d}] | M={best_m:11d} (UB={ub:11.0f}) | fails={fails:6d} | C_ph={ph:8.4f} | wx={wx} ({dt:.1f}s)", flush=True)
    return dict(name=name, margin=best_m, ub=ub, fails=fails, phase=ph, worst_x=wx, u_range=[umin, umax], delta=best_d.tolist())

# 1. Exact K9 (ZERO ANDs in cubic! Only 7 triple-XOR terms + 8 linear terms!)
Dc9, w9 = make_Dc({1:64,2:56,3:31,4:16,5:8,6:4,7:2,8:1}, {6:24,7:12,8:6,9:3})
eval_full_313M("K9_exact_w240_off118", 4095 - ((D + Dc9 - 118) >> 2))
eval_full_313M("K9_exact_w240_off119", 4095 - ((D + Dc9 - 119) >> 2))

# 2. Even cleaner K9: Z3 weight 32 instead of 31 (ALL power-of-2 linear except Z2=56=64-8!)
Dc9c, w9c = make_Dc({1:64,2:56,3:32,4:16,5:8,6:4,7:2,8:1}, {6:24,7:12,8:6,9:3})
eval_full_313M("K9_clean32_w241_off118", 4095 - ((D + Dc9c - 118) >> 2))
eval_full_313M("K9_clean32_w241_off119", 4095 - ((D + Dc9c - 119) >> 2))

# 3. Balanced K10 (scale Z1=62, Z2=54, Z3=30? Wait: check Dc(T=0) vs Dc(T=-1) first!)
for nm, lw, tw, cap in [
    ("K10_bal_A", {1:62,2:56,3:32,4:16,5:8,6:4,7:2,8:1}, {6:24,7:12,8:6,9:3,10:1}, False),
    ("K10_bal_B", {1:64,2:56,3:31,4:16,5:8,6:4,7:2,8:1}, {6:24,7:12,8:6,9:3,10:1}, False),
    ("K10_bal_C", {1:60,2:56,3:32,4:16,5:8,6:4,7:2,8:1}, {6:24,7:12,8:6,9:3,10:2}, False),
    ("K10_cap4",  {1:64,2:56,3:31,4:16,5:8,6:4,7:2,8:1}, {6:24,7:12,8:6,9:3,10:2}, True),
    ("K11_cap4",  {1:64,2:56,3:31,4:16,5:8,6:4,7:2,8:1}, {6:24,7:12,8:6,9:3,10:2,11:1}, True),
]:
    Dc, ws = make_Dc(lw, tw, cap_and=cap)
    c_zero = int(Dc[8192]); c_m1 = int(Dc[8191])
    off_mid = (c_zero + c_m1) // 2
    print(f"  [{nm}] wsum={ws} Dc(0)={c_zero} Dc(-1)={c_m1} -> trying off={off_mid-1},{off_mid}", flush=True)
    for off in (off_mid - 1, off_mid):
        eval_full_313M(f"{nm}_off{off}", 4095 - ((D + Dc - off) >> 2))
