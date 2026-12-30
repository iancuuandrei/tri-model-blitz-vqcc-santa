# SPDX-License-Identifier: Apache-2.0
"""Sweep pure-XOR bipolar cubic + folded square (zero ANDs in cubic!) and check full 3.13M LP."""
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

# First check why off=120 failed at x=5:
# At x=5: q=71, d=143, U_base = 2*(-50846) + 2*39 + (-795 & 1) = -101613
# Check main_m at x=5 for U_base + delta:
for delta_u in (-4, -2, 0, 2, 4):
    u5 = np.array([2*p[4] + 2*H_base[pt[4]+8192] + (pt[4]&1) + delta_u], dtype=np.int64)
    y5, _ = SA.E.main_m(np.array([q[4]], dtype=np.int64), u5, 6)
    w5 = SA.T.obs_standard(y5, np.array([k[4]], dtype=np.int64))
    err5 = int(((w5.astype(np.uint64) << 28) - ref["ref"][4:5]).view(np.int64)[0])
    print(f"x=5 delta_u={delta_u:+d}: y={y5[0]} w={w5[0]} err={err5} tol={ref['tol'][4]} slack={ref['tol'][4]-abs(err5)}")

# AHA! Look at x=5! When H_cand(T=-795) is off by +1 (delta_u = +2), let's see what happens!

probe = np.r_[np.arange(0, 1024), np.arange(1024, N, 45)]
d_p = db[probe]
q_p = d_p["q"].astype(np.int64)
k_p = d_p["k"].astype(np.int64)
ref_p = ref["ref"][probe]
tol_p = ref["tol"][probe]

def eval_probe(name, H_arr):
    f = 2 * H_arr + (t & 1)
    dups = SA.all_pairs(f)
    u = 2 * p + f[idx]
    umin, umax = int(u.min()), int(u.max())
    ovf = int(np.sum((u < -(1 << 20)) | (u >= (1 << 20))))
    if ovf > 0 or dups > 0:
        return None
    d = 2 * q + 1
    h_main = ((1 << 27) + u) // (d << 15)
    if h_main.min() < 16 or h_main.max() > 31:
        return None
    u_p = u[probe]
    keys, A = inputs(d_p, u_p & ~1)
    sel = [keys.index(tuple(bb)) for bb in cfg["cnot"]]
    act_p = u_p ^ np.bitwise_xor.reduce(A[:, sel], 1)
    y_p, _ = SA.E.main_m(q_p, act_p, 6)
    w_p = SA.T.obs_standard(y_p, k_p)
    err_p = ((w_p.astype(np.uint64) << 28) - ref_p).view(np.int64)
    sl_old = tol_p - np.abs(err_p + apply(w_p, cfg["phase_fit"]["delta"]))
    bits = np.arange(33, dtype=np.int64)
    S_sc = float(1 << 28)
    sl_cur = sl_old.copy()
    ix = np.argpartition(sl_cur, 700)[:700]
    m_lp = -1e18
    for _ in range(15):
        A_m = ((w_p[ix, None] >> bits) & 1).astype(np.float64)
        a_ub = np.vstack([np.column_stack([A_m, np.ones(len(ix))]), np.column_stack([-A_m, np.ones(len(ix))])])
        b_ub = np.r_[(tol_p[ix] - err_p[ix]) / S_sc, (tol_p[ix] + err_p[ix]) / S_sc]
        lp = linprog([0]*33 + [-1], A_ub=a_ub, b_ub=b_ub, bounds=(None, None), options=dict(threads=1))
        if not lp.success:
            break
        d_new = np.rint(lp.x[:-1] * S_sc).astype(np.int64)
        sl_cur = tol_p - np.abs(err_p + apply(w_p, d_new))
        m_lp = int(sl_cur.min())
        if m_lp >= lp.x[-1] * S_sc - 100:
            break
        ix = np.union1d(ix, np.argpartition(sl_cur, 700)[:700])
    print(f"{name:40s} | U=[{umin:8d},{umax:8d}] | old={int(sl_old.min()):11d} | LP={int(m_lp):11d}", flush=True)
    return m_lp

# Notice why K10/K11 overflowed by +2 at T=+8128:
# At T=+8128, Z[1]=0, Z[2..7]=0, Z[8]=1, Z[9..14]=1!
# Wait: Z[1]=0, Z[2..7]=0 means D_sq at T=+8128 is small, and Dc at T=+8128 is tiny!
# For K11, wsum = 253, off = 126 -> max c ~ +63, which exceeds 60!
# What if we scale the bipolar cubic by (60/64) = 15/16, OR simply reduce the top weights slightly so max c <= 60?!
# Wait: look at 60/64 * exact weights:
#   4*L1 = 64 -> 60 (or 58, 60, 62)
#   4*L2 = 56 -> 52 (or 54, 56)
#   4*L3 = 31 -> 29 (or 30, 31, 32)
#   4*L4 = 16 -> 15 (or 16)
#   4*L5 = 8  -> 8
#   4*L6 = 4  -> 4
#   4*L7 = 2  -> 2
#   4*L8 = 1  -> 1
#   triples: s3=6: 24 -> 22 or 24; s3=7: 12 -> 12; s3=8: 6 -> 6; s3=9: 3 -> 3; s3=10: 1 or 2; s3=11: 0 or 1.
# Even better: check PURE POWER-OF-2 weights (1 bit per term, super cheap to fuse into D!!)!

def make_Dc(lin_w, tri_w):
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
    return Dc, wsum

cands = [
    ("K9_exact_w240",   {1:64,2:56,3:31,4:16,5:8,6:4,7:2,8:1}, {6:24,7:12,8:6,9:3}),
    ("K9_pow2_60",      {1:60,2:56,3:32,4:16,5:8,6:4,7:2,8:1}, {6:24,7:12,8:6,9:3}),
    ("K9_trim_56",      {1:56,2:56,3:32,4:16,5:8,6:4,7:2,8:1}, {6:24,7:12,8:6,9:3}),
    ("K10_w1_trim60",   {1:60,2:56,3:31,4:16,5:8,6:4,7:2,8:1}, {6:24,7:12,8:6,9:3,10:1}),
    ("K10_w2_trim58",   {1:58,2:54,3:31,4:16,5:8,6:4,7:2,8:1}, {6:24,7:12,8:6,9:3,10:2}),
    ("K10_w2_trim56",   {1:56,2:56,3:32,4:16,5:8,6:4,7:2,8:1}, {6:24,7:12,8:6,9:3,10:2}),
    ("K10_w1_pow2",     {1:60,2:56,3:32,4:16,5:8,6:4,7:2,8:1}, {6:24,7:12,8:6,9:3,10:1}),
    ("K10_w2_t20",      {1:60,2:56,3:32,4:16,5:8,6:4,7:2,8:1}, {6:20,7:12,8:6,9:3,10:2}),
    ("K10_w2_l62_52",   {1:62,2:52,3:30,4:16,5:8,6:4,7:2,8:1}, {6:24,7:12,8:6,9:3,10:2}),
    ("K10_w1_l62_54",   {1:62,2:54,3:31,4:16,5:8,6:4,7:2,8:1}, {6:24,7:12,8:6,9:3,10:1}),
    ("K11_w1_trim56",   {1:56,2:52,3:30,4:16,5:8,6:4,7:2,8:1}, {6:24,7:12,8:6,9:3,10:2,11:1}),
    ("K11_w1_l60_52",   {1:60,2:52,3:30,4:16,5:8,6:4,7:2,8:1}, {6:22,7:12,8:6,9:3,10:2,11:1}),
    ("K10_ultra_clean", {1:64,2:48,3:32,4:16,5:8,6:4,7:2,8:1}, {6:24,7:12,8:6,9:3,10:2}),
    ("K10_ultra_pow2",  {1:64,2:48,3:32,4:16,5:8,6:4,7:2,8:1}, {6:24,7:12,8:4,9:2,10:2}),
    ("K10_3x_pure",     {1:64,2:48,3:32,4:16,5:8,6:4,7:2,8:1}, {6:24,7:12,8:6,9:3,10:1}),
    # Check: what if 56 = 64 - 8, i.e., 64*(Z1+Z2) - 8*Z2 = 64*Z1 + 64*Z2 + 8*~Z2 - 8!
    # Wait: what if we keep exact 64, 56, 32, 16, 8, 4, 2, 1, AND 24, 12, 6, 3, 2, 1, and ONLY cap or shift off?
    # Wait: what is max U when off = 120 for K10? At T=+8128, Dc(8128) = ? Let's check!
]

for nm, lw, tw in cands:
    Dc, wsum = make_Dc(lw, tw)
    # Test all integer offsets in [wsum//2 - 3, wsum//2 + 3] that have ovf == 0!
    best_m = -1e18; best_off = None
    for off in range(wsum // 2 - 4, wsum // 2 + 4):
        H_c = 4095 - ((D + Dc - off) >> 2)
        m = eval_probe(f"{nm}_off{off}", H_c)
        if m is not None and m > best_m:
            best_m = m; best_off = off
