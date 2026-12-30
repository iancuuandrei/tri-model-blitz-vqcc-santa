# SPDX-License-Identifier: Apache-2.0
"""Step 1: Analyze exact c3c (binomial cubic capped 60) and ultra-cheap algebraic cubics!
Find exact minimal AND/XOR algebraic decompositions AND validate phase across all 3,133,452 inputs."""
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

# 1. Inspect EXACT algebraic structure of c3c(s, M) for M in 0..127 (H in 0..7, R in 0..15):
M_all = np.arange(128, dtype=np.int64)
H_all = M_all >> 4
R_all = M_all & 15
r_all = 2 * R_all + 1
c3_num = 32 * (H_all**3) + 3 * (H_all**2) * r_all + ((3 * H_all * (r_all**2) + 16) >> 5)
c3_mag = (c3_num + 128) >> 8
c4_mag = (H_all == 7).astype(np.int64)
c_pos = np.minimum(c3_mag + c4_mag, 60)
c_neg = -c3_mag + c4_mag

# WAIT A SECOND! Look at c3_mag vs PWL + tiny residual!
# Earlier we saw K8 = [0, 1, 1, 2, 4, 6, 8, 10], A8 = [0, 0, 11, 30, 64, 124, 216, 350]
# ALREADY PASSED 3.13M with M = +5.06M and differed from c3_mag on ONLY 22 out of 128 values!
# Let's print the EXACT residual res[M] = c3_mag[M] - ((A8[H] + K8[H]*R) >> 3) for ALL 128 values of M!
K8 = np.array([0, 1, 1, 2, 4, 6, 8, 10])
A8 = np.array([0, 0, 11, 30, 64, 124, 216, 350])
pred = (A8[H_all] + K8[H_all] * R_all) >> 3
res = c3_mag - pred
print("=== Exact residual c3_mag - ePWL(0,1,1,2,4,6,8,10) by H ===")
for h in range(8):
    sl = slice(16*h, 16*h+16)
    print(f"  H={h}: c3={c3_mag[sl].tolist()}")
    print(f"       pr={pred[sl].tolist()}")
    print(f"       df={res[sl].tolist()}")

# WAIT A SECOND!! Look at H=3,5,7: why did ePWL_0112468A differ by 1 at R=12..15?
# Because the true cubic is CONVEX in R (it has +3*H*R^2 / 1024, which is ONLY 0 at R=0..7 and +1..2 at R=12..15)!
# Look at R^2 / 128: it's literally (r3 & r2) (which is 1 iff R >= 12)!!
# WAIT A SECOND!! CHECK WHAT HAPPENS IF WE ADD JUST ONE BIT `qR = r3 & r2` (1 AND GATE!!)
# OR TWO BITS `(r3 & r2)` AND `(r3 & ~r2 & r1)`!!
qR = ((R_all >> 3) & (R_all >> 2)) & 1    # 1 iff R >= 12 (1 AND gate!)
qR8 = (R_all >> 3) & 1                    # 1 iff R >= 8 (0 AND gates!)
# Check for EACH H what (A8[H] + K8[H]*R + Q8[H]*(r3 & r2)) >> 3 gives!
print("\n=== Adding just ONE quadratic term qR = (r3 & r2) (1 AND gate!) ===")
for K_name, K8_try in [
    ("K_0112468A", [0, 1, 1, 2, 4, 6, 8, 10]),
    ("K_0012468A", [0, 0, 1, 2, 4, 6, 8, 10]),
    ("K_0112458A", [0, 1, 1, 2, 4, 5, 8, 10]),
    ("K_01124689", [0, 1, 1, 2, 4, 6, 8, 9]),
    ("K_0002468A", [0, 0, 0, 2, 4, 6, 8, 10]),
    ("K_0012458A", [0, 0, 1, 2, 4, 5, 8, 10]),
]:
    tot_diff = 0
    A_best = []; Q_best = []
    for h in range(8):
        rs = np.arange(16)
        qr = ((rs >= 12)).astype(np.int64)
        tgt = c3_mag[16*h:16*h+16]
        best = (1e9, 1e9, 0, 0)
        for q_w in (0, 2, 4, 6, 8):
            for a in range(0, 60*8):
                pr = (a + K8_try[h]*rs + q_w*qr) >> 3
                d = np.abs(pr - tgt)
                key = (int(d.max()), int(d.sum()), q_w, a)
                if key < best:
                    best = key
        tot_diff += best[1]
        A_best.append(best[3]); Q_best.append(best[2])
    print(f"  {K_name}: total_M_diffs={tot_diff:2d}, A8={A_best}, Q8={Q_best}")

# ALSO CHECK: What if we work directly in QUARTER-units (shift=2, ONLY 3-bit K4 = [0,0,0,1,2,3,4,5] -> ONLY 2 ANDs for K4!!)
# PLUS 1 single quadratic bit qR = r3 & r2 (weight Q4[H] in {0, 1, 2})?!
print("\n=== QUARTER-UNIT (shift=2, 3-bit K4!) + qR = (r3 & r2) ===")
for K_name, K4_try in [
    ("K4_00012345", [0, 0, 0, 1, 2, 3, 4, 5]),
    ("K4_00112345", [0, 0, 1, 1, 2, 3, 4, 5]),
    ("K4_00012344", [0, 0, 0, 1, 2, 3, 4, 4]),
    ("K4_00112344", [0, 0, 1, 1, 2, 3, 4, 4]),
]:
    tot_diff = 0; A_b = []; Q_b = []; max_d = 0
    for h in range(8):
        rs = np.arange(16)
        qr = (rs >= 12).astype(np.int64)
        tgt = c3_mag[16*h:16*h+16]
        best = (1e9, 1e9, 0, 0)
        for q_w in (0, 1, 2, 3, 4):
            for a in range(0, 60*4):
                pr = (a + K4_try[h]*rs + q_w*qr) >> 2
                d = np.abs(pr - tgt)
                key = (int(d.max()), int(d.sum()), q_w, a)
                if key < best: best = key
        max_d = max(max_d, best[0]); tot_diff += best[1]
        A_b.append(best[3]); Q_b.append(best[2])
    print(f"  {K_name}: maxd={max_d} total_M_diffs={tot_diff:2d}, A4={A_b}, Q4={Q_b}")

# TEST THE BEST ONES ON FULL 3,133,452 DOMAIN RIGHT NOW!
db = np.load(ROOT / "architecture" / "council58" / "p0.npy", mmap_mode="r")
ref = cache()
cfg = json.loads((ROOT / "architecture" / "council58" / "body_select0.json").read_text())
p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
pt = p >> 6; idx = pt + 8192
mag = np.where(t < 0, ~t, t); sgn = np.where(t < 0, -1, 1)
M_t = mag >> 6; H_t = M_t >> 4; R_t = M_t & 15; qR_t = (R_t >= 12).astype(np.int64)

def full_test(name, c_mag_128, include_q4=True, cap_mode="cap60"):
    t0 = time.perf_counter()
    c4_128 = (H_all == 7).astype(np.int64) if include_q4 else np.zeros(128, dtype=np.int64)
    cm = c_mag_128[M_t]
    c4v = c4_128[M_t]
    c_val = sgn * cm + c4v
    if cap_mode == "cap60":
        c_val = np.minimum(c_val, 60)
    elif cap_mode == "simple_cap":
        # Ultra-simple 1-AND cap: when s=0, H=7, R>=12 (i.e. ~s & h2 & h1 & h0 & qR!), subtract 4 (or clamp)!
        # Wait: when H=7, R=12..15, c_pos = [60, 61, 63, 64] -> subtract 4 gives [56, 57, 59, 60] (or subtract 3 when R>=13!)
        # Wait: check exact R>=13: (r3 & r2 & (r1 | r0)):
        c_val = c_val - np.where((sgn == 1) & (H_t == 7) & (R_t >= 13), 4, 0)
    elif cap_mode == "none":
        pass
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
        return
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

# Evaluate the best +qR candidates!
# 1. K8 = [0,1,1,2,4,6,8,10] + qR = (r3 & r2)
K8_a = np.array([0,1,1,2,4,6,8,10]); A8_a = np.array([0,0,11,29,64,123,216,348]); Q8_a = np.array([0,2,0,4,0,4,0,8])
cm1 = (A8_a[H_all] + K8_a[H_all]*R_all + Q8_a[H_all]*qR) >> 3
full_test("ePWL_0112468A_qR_cap60", cm1, True, "cap60")
full_test("ePWL_0112468A_qR_simpcap", cm1, True, "simple_cap")

# 2. Even simpler Q8: SAME weight for ALL H>=3 (or H odd!) -> Q8 = 4 * h0 * (h2 | h1) = 4 * K8_bit1 !!
# WAIT A SECOND!! K8_bit1 IS ALREADY 1 ON H in {3, 5, 7}!!
# SO Q8 = [0, 0, 0, 4, 0, 4, 0, 4] IS LITERALLY 4 * K8_bit1 * qR (ONE SINGLE AND GATE: K8_bit1 & qR)!!
Q8_b = np.array([0,0,0,4,0,4,0,4])
cm2 = (A8_a[H_all] + K8_a[H_all]*R_all + Q8_b[H_all]*qR) >> 3
full_test("ePWL_0112468A_1qR_cap60", cm2, True, "cap60")
full_test("ePWL_0112468A_1qR_simpcap", cm2, True, "simple_cap")

# 3. Quarter-unit K4 = [0,0,1,1,2,3,4,5] + 2 * K4_bit0 * qR (or 1*qR)!
K4_a = np.array([0,0,1,1,2,3,4,5]); A4_a = np.array([0,0,2,14,32,61,108,173]); Q4_a = np.array([0,2,0,2,0,2,0,4])
cm3 = (A4_a[H_all] + K4_a[H_all]*R_all + Q4_a[H_all]*qR) >> 2
full_test("qPWL_00112345_qR_cap60", cm3, True, "cap60")
full_test("qPWL_00112345_qR_simpcap", cm3, True, "simple_cap")

# 4. Ultra-clean quarter-unit: K4 = [0,0,0,1,2,3,4,5] + qR (only 2 ANDs for K4!!)
K4_b = np.array([0,0,0,1,2,3,4,5]); A4_b = np.array([0,0,6,14,32,61,108,173]); Q4_b = np.array([0,2,2,2,0,2,0,4])
cm4 = (A4_b[H_all] + K4_b[H_all]*R_all + Q4_b[H_all]*qR) >> 2
full_test("qPWL_00012345_qR_cap60", cm4, True, "cap60")
full_test("qPWL_00012345_qR_simpcap", cm4, True, "simple_cap")
