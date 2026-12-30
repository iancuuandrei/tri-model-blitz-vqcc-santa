import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys, json, time, math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

t0 = time.time()
HERE = Path(__file__).resolve().parent
F36 = HERE / "fusion36_copy"
ROOT = HERE.parent.parent
sys.path.insert(0, str(F36))
sys.path.insert(0, str(F36 / "vendor"))
sys.path.insert(0, str(ROOT / "architecture" / "next"))
sys.path.insert(0, str(ROOT / "architecture" / "new_linear"))

import core, oracle, angles, idle, numeric, folded, router, exception
import rounding as next_rnd

def section(title):
    print(f"\n{'='*76}\n[{time.time()-t0:5.1f}s] {title}\n{'='*76}", flush=True)

N = 3133452
rng = np.random.default_rng(77)

# ============================================================================
# 1. DEBUG & RUN EXACT LP FOR FAMILY-C ALGEBRAIC FOLDED (3/2 P^2 + 5/4 P^3)!
# ============================================================================
section("1. EXACT LP & FULL-DOMAIN CHECK: FAMILY-C ALGEBRAIC FOLDED LINEAR CORRECTION")
xs_s = np.unique(np.concatenate([
    np.arange(1, 4096, dtype=np.int64),
    np.array(angles.WITNESS, dtype=np.int64),
    rng.integers(4096, N + 1, 40000, dtype=np.int64),
]))
k_l, n_l, q_l, d_l, g_l = next_rnd.inputx(xs_s)
P_l = next_rnd.second(~next_rnd.tapered(g_l, d_l, 5, 12, 5)[0], d_l)
P_code = P_l ^ np.maximum(0, k_l - 7)
ta_l, to_l = next_rnd.reference(xs_s)
off_l = exception.offset(xs_s).astype(np.uint64) << 61

# Check why previous fit_lp failed! Print actual dtype & values of bits_33 and raw_err!
u_id = next_rnd.ideal(P_code + 0.5)
y_id, _ = next_rnd.main(q_l, u_id)
w_id = next_rnd.observable(y_id, k_l)
raw_id = ((w_id.astype(np.uint64) << 28) + off_l - ta_l).view(np.int64)
print(f"Debug: raw_id range=[{raw_id.min()}, {raw_id.max()}], to_l range=[{to_l.min()}, {to_l.max()}]")
print(f"  w_id dtype={w_id.dtype}, bits_33 check: np.arange(33).dtype={np.arange(33).dtype}")
# AHA!! On Windows NumPy, np.arange(33) might be int64 or int32, and w_id >> 32 with int32 shifts WRAPS MOD 32!!
# Always use np.arange(33, dtype=np.int64)!!

def fit_lp_safe(w_l, raw_err, to_l):
    S = 1e9
    sh = np.arange(33, dtype=np.int64)
    w64 = w_l.astype(np.int64)
    bits_33 = ((w64[:, None] >> sh[None, :]) & 1).astype(np.int64)
    bits_f = bits_33.astype(np.float64)
    idx_act = np.unique(np.concatenate([np.arange(32), np.argsort(to_l - np.abs(raw_err))[:600], np.arange(0, len(w_l), 70)]))
    sl_all = None; bias_s = 0; delt_s = np.zeros(33, dtype=np.int64)
    for it in range(12):
        n_a = len(idx_act)
        B_a = bits_f[idx_act]
        r_a = raw_err[idx_act].astype(np.float64) / S
        t_a = to_l[idx_act].astype(np.float64) / S
        A_ub = np.vstack([
            np.hstack([np.ones((n_a, 1)),  np.ones((n_a, 1)),  B_a]),
            np.hstack([np.ones((n_a, 1)), -np.ones((n_a, 1)), -B_a]),
        ])
        b_ub = np.concatenate([t_a - r_a, t_a + r_a])
        c_obj = np.zeros(35); c_obj[0] = -1.0
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * 35, method="highs")
        if not res.success:
            return -1, len(w_l), 999.0, 0, 0, np.zeros(33, dtype=np.int64)
        sol = res.x * S
        bias_s = int(round(sol[1]))
        delt_s = np.rint(sol[2:]).astype(np.int64)
        err_all = raw_err + bias_s + (bits_33 @ delt_s)
        sl_all = to_l - np.abs(err_all)
        worst = np.argsort(sl_all)[:300]
        new_idx = np.unique(np.concatenate([idx_act, worst]))
        if len(new_idx) == len(idx_act) or sl_all.min() >= sol[0] - 5000:
            break
        idx_act = new_idx
    m = int(sl_all.min())
    nf = int(np.sum(sl_all <= 0))
    ch = (33.0 / 4.0) * (0.56 * math.log2((2**64) * 33.0 / (math.pi * m)) + 5.3) + 0.25 if m > 0 else 999.0
    return m, nf, ch, int(xs_s[np.argmin(sl_all)]), bias_s, delt_s

t_arr = np.arange(-2048, 2048, dtype=np.int64)
def z_fn(i):
    return (t_arr < 0).astype(np.int64) if i == 1 else (~t_arr >> (12 - i)) & 1

def make_w(depth, top_shift, trunc=None):
    tr = depth if trunc is None else trunc
    w = np.full(4096, 1 << top_shift, dtype=np.int64)
    for i in range(1, 13):
        for j in range(i + 1, 13):
            if i + j <= tr:
                w -= (z_fn(i) ^ z_fn(j)) << (depth - i - j)
    return w

w13 = make_w(13, 11)
w12 = make_w(12, 10)
w12_t11 = make_w(12, 10, trunc=11)
w12_t10 = make_w(12, 10, trunc=10)
w12_t9  = make_w(12, 10, trunc=9)
w13_t12 = make_w(13, 11, trunc=12)

u4 = sum((1 - 2 * z_fn(j)) * 2.0 ** (18 - j) for j in range(1, 5))
cub4 = np.rint(1.25 * (u4 ** 3) / float(1 << 50)).astype(np.int64)
mag3 = (t_arr ^ (t_arr >> 15)) >> 8
c3_exact = np.array([int(round(1.25 * ((2*m + 1)**3) / 256.0)) for m in range(8)], dtype=np.int64)
cub3_signed = c3_exact[mag3] * (1 - 2 * (t_arr < 0).astype(np.int64))
# Also test ultra-cheap 3-bit mag cubic with 2-AND form! E.g. [0,0,1,2,4,6,11,16] -> bits:
# b0: [0,0,1,0,0,0,1,0] (or linear_low A^B!), b1: [0,0,0,1,0,1,1,0], b2: [0,0,0,0,1,1,0,0], b3: [0,0,0,0,0,0,1,0], b4: [0,0,0,0,0,0,0,1]

cands = [
    ("Ideal cubic (reference)", None),
    ("w13 + w12 + cub4 - 5", w13 + w12 + cub4 - 5),
    ("w13 + w12 + cub3_8bin - 5", w13 + w12 + cub3_signed - 5),
    ("w13 + w12_t11 + cub4 - 8", w13 + w12_t11 + cub4 - 8),
    ("w13 + w12_t11 + cub3_8bin - 8", w13 + w12_t11 + cub3_signed - 8),
    ("w13 + w12_t10 + cub3_8bin - 13", w13 + w12_t10 + cub3_signed - 13),
    ("w13 + w12_t9  + cub3_8bin - 19", w13 + w12_t9  + cub3_signed - 19),
    ("w13_t12 + w12_t11 + cub3 - 13", w13_t12 + w12_t11 + cub3_signed - 13),
]
passed = []
for name, h_base in cands:
    if h_base is None:
        u_l = u_id
    else:
        h_p = h_base.copy()
        h_p ^= (h_p ^ t_arr) & 1
        u_l = 2 * P_code + h_p[(P_code >> 7) + 2048]
    out_r = int(np.sum((u_l < -(1 << 19)) | (u_l >= (1 << 19))))
    y_l, _ = next_rnd.main(q_l, u_l)
    w_l = next_rnd.observable(y_l, k_l)
    raw_err = ((w_l.astype(np.uint64) << 28) + off_l - ta_l).view(np.int64)
    m, nf, ch, wx, b_s, d_s = fit_lp_safe(w_l, raw_err, to_l)
    print(f"  {name:34s}: out={out_r:2d} | margin={m:11d} | phase={ch:7.3f} | fails={nf:3d} | worst_x={wx}")
    if h_base is not None and nf == 0 and out_r == 0:
        passed.append((name, ch, m, h_p, b_s, d_s))

# Full-domain 3,133,452 check on the CHEAPEST passing algebraic model(s)!
sh64 = np.arange(33, dtype=np.int64)
for name, ch, m_s, h_p, b_s, d_s in passed:
    # Check lift range & injectivity on all 524,288 P
    P_all = np.arange(-262144, 262144, dtype=np.int64)
    U_all = 2 * P_all + h_p[(P_all >> 7) + 2048]
    uniq = len(np.unique(U_all))
    T_o = (P_all >> 7) & 4095
    T_n = (U_all >> 8) & 4095
    lift = (T_n - T_o) & 4095
    lift = np.where(lift >= 2048, lift - 4096, lift)
    # Full 3.13M check!
    min_sl = 10**18; nf_f = 0; out_f = 0; wx_f = 0
    for s in range(1, N + 1, 262144):
        xs_b = np.arange(s, min(s + 262144, N + 1), dtype=np.int64)
        kb, nb, qb, db, gb = next_rnd.inputx(xs_b)
        Pb = next_rnd.second(~next_rnd.tapered(gb, db, 5, 12, 5)[0], db)
        Pc = Pb ^ np.maximum(0, kb - 7)
        ub = 2 * Pc + h_p[(Pc >> 7) + 2048]
        out_f += int(np.sum((ub < -(1 << 19)) | (ub >= (1 << 19))))
        yb, _ = next_rnd.main(qb, ub)
        wb = next_rnd.observable(yb, kb).astype(np.int64)
        tab, tob = next_rnd.reference(xs_b)
        offb = exception.offset(xs_b).astype(np.uint64) << 61
        eb = ((wb.astype(np.uint64) << 28) + offb - tab).view(np.int64) + b_s + (((wb[:, None] >> sh64[None, :]) & 1) @ d_s)
        slb = tob - np.abs(eb)
        nf_f += int(np.sum(slb <= 0))
        if int(slb.min()) < min_sl:
            min_sl = int(slb.min()); wx_f = int(xs_b[np.argmin(slb)])
    ch_f = (33.0 / 4.0) * (0.56 * math.log2((2**64) * 33.0 / (math.pi * min_sl)) + 5.3) + 0.25 if min_sl > 0 else 999.0
    print(f"  FULL 3.13M [{name}]: uniq={uniq}/524288, lift=[{lift.min()},{lift.max()}], out={out_f}, fails={nf_f}, margin={min_sl}, phase={ch_f:.4f}, worst_x={wx_f}")

# ============================================================================
# 2. GATE-EFFICIENT 8-SEGMENT 2-TERM-SLOPE Q_0(v) (ZERO MULTIPLIER!)
# ============================================================================
section("2. 8-SEGMENT 2-TERM-SLOPE Q_0(v) (SLOPES IN {7,6,5,4,3,2}/8, NO MULTIPLIER!)")
vs = np.arange(128, dtype=np.int64)
ds = 257 + 2 * vs
Q12_lo = np.zeros(128, dtype=np.int64)
Q12_hi = np.zeros(128, dtype=np.int64)
for v in range(128):
    d = int(ds[v])
    um = -520161 if v == 0 else -524288
    ux = 524286 if v == 0 else 524287
    lo_b = max(-4096 * d, -(1 << 21))
    hi_b = min(4096 * d, 1 << 21)
    opts = [Q for Q in range(64, 128)
            if (1 << 27) + um - Q * 4096 * d >= lo_b
            and (1 << 27) + ux - Q * 4096 * d < hi_b]
    Q12_lo[v], Q12_hi[v] = min(opts), max(opts)

# Check 8 segments with sh=3, slopes in {1,2,3,4,5,6,7,8}!
# Note: in sh=3, EVERY slope sl in {2,3,4,5,6,7} is at most 2 signed power-of-2 terms:
#   7 = 8 - 1, 6 = 4 + 2, 5 = 4 + 1, 4 = 4, 3 = 2 + 1, 2 = 2!
# Even better: check if EVERY slope is just 2 positive terms or 1 term (sh=3 or sh=4)!
for sh in (3, 4):
    sols = []
    ok = True
    for seg in range(8):
        v0 = seg * 16
        found = None
        # Prefer low-cost slopes (1-bit, then 2-bit / signed-2-bit)
        cands_sl = [2, 4, 8, 3, 5, 6, 7] if sh == 3 else [4, 8, 16, 6, 10, 12, 14, 15, 5, 7, 9, 11, 13]
        for sl in cands_sl:
            amin = max((int(Q12_lo[v0 + vl]) << sh) + sl * vl for vl in range(16))
            amax = min(((int(Q12_hi[v0 + vl]) + 1) << sh) - 1 + sl * vl for vl in range(16))
            if amin <= amax:
                found = (sl, amin, amax)
                break
        if not found: ok = False
        sols.append(found)
    print(f"8-segment Q_0(v) at sh={sh}: feasible={ok}")
    if ok:
        for seg, (sl, amin, amax) in enumerate(sols):
            print(f"  seg {seg}: sl={sl:2d}/{1<<sh}, A in [{amin:4d}, {amax:4d}]")

print(f"\nDone in {time.time()-t0:.1f}s")
