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
# 1. EXACT LINEAR DIV1+DIV2 + FAMILY-C ALGEBRAIC FOLDED (3/2 P^2 + 5/4 P^3)!
# ============================================================================
section("1. LINEAR DIV1+DIV2 + ALGEBRAIC FOLDED (3/2 P^2 + 5/4 P^3) — FIXED q_l!")
xs_s = np.unique(np.concatenate([
    np.arange(1, 4096, dtype=np.int64),
    np.array(angles.WITNESS, dtype=np.int64),
    rng.integers(4096, N + 1, 40000, dtype=np.int64),
]))
k_l, n_l, q_l, d_l, g_l = next_rnd.inputx(xs_s)
P_l = next_rnd.second(~next_rnd.tapered(g_l, d_l, 5, 12, 5)[0], d_l)
P_code = P_l ^ np.maximum(0, k_l - 7)
ta_l, to_l = numeric.reference(xs_s)
off_l = exception.offset(xs_s).astype(np.uint64) << 61

def cyclic_obs(y, k):
    w = y << k
    for j in range(10):
        w |= (((y >> ((j & ~3) + ((j - k) & 3))) & 1) & (k > j)).astype(np.int64) << j
    for r in (0, 1):
        p = (k + 3 - r) >> 2
        for g in (1, 2):
            j = 4 * g + r
            alt = (y >> ((r - k) & 3)) & 1
            w = np.where(p == 3, (w & ~(1 << j)) | (alt << j), w)
    return w

t_arr = np.arange(-2048, 2048, dtype=np.int64)
def z_fn(i):
    return (t_arr < 0).astype(np.int64) if i == 1 else (~t_arr >> (12 - i)) & 1

def make_w(depth, shift_top):
    w = np.full(4096, 1 << shift_top, dtype=np.int64)
    for i in range(1, 13):
        for j in range(i + 1, 13):
            if i + j <= depth:
                w -= (z_fn(i) ^ z_fn(j)) << (depth - i - j)
    return w

w13 = make_w(13, 11)  # 4 rows (i=1..4) -> P^2 / 2^25
w12 = make_w(12, 10)  # 4 rows (i=1..4, widths 6,5,4,2!) -> 0.5 * P^2 / 2^25
w11 = make_w(11, 10) << 0
# Wait: w12 has depth 12 so term (i,j) gets << (12 - i - j). If we truncate at i+j <= 11:
w12_trunc11 = np.full(4096, 1024, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 11:
            w12_trunc11 -= (z_fn(i) ^ z_fn(j)) << (12 - i - j)
# Even smaller: truncate w12 at i+j <= 10 (ONLY 3 rows i=1,2,3 of widths 5,3,1 -> 9 bits total!!):
w12_trunc10 = np.full(4096, 1024, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 10:
            w12_trunc10 -= (z_fn(i) ^ z_fn(j)) << (12 - i - j)

# Cubic approximations:
u4 = sum((1 - 2 * z_fn(j)) * 2.0 ** (18 - j) for j in range(1, 5))
cub4 = np.rint(1.25 * (u4 ** 3) / float(1 << 50)).astype(np.int64)
u3 = sum((1 - 2 * z_fn(j)) * 2.0 ** (18 - j) for j in range(1, 4))
cub3 = np.rint(1.25 * (u3 ** 3) / float(1 << 50)).astype(np.int64)
# Even better: 4-bit folded cubic with linear low bit (like f36!):
# Let mag4 = 4-bit magnitude of t (top 4 folded bits -> 16 bins), or 3-bit mag (8 bins)!
mag3 = (t_arr ^ (t_arr >> 15)) >> 8  # 0..7
# Exact rounded 1.25 * u3^3 / 2^50 on 8 bins of mag3:
cub3_vals = [0, 0, 1, 2, 4, 7, 11, 16]  # check actual values of 1.25*((2m+1)/16)^3 * 16 = 1.25*(2m+1)^3 / 256!
c3_exact = np.array([int(round(1.25 * ((2*m + 1)**3) / 256.0)) for m in range(8)], dtype=np.int64)
print("Exact 3-bit-mag cubic bins (m=0..7):", c3_exact.tolist())
cub3_signed = c3_exact[mag3] * (1 - 2 * (t_arr < 0).astype(np.int64))

def fit_lp(w_l, raw_err, to_l):
    S = 1e9
    bits_33 = ((w_l[:, None] >> np.arange(33)) & 1).astype(np.float64)
    idx_act = np.unique(np.concatenate([np.arange(16), np.argsort(to_l - np.abs(raw_err))[:600], np.arange(0, len(w_l), 70)]))
    sl_all = None
    for it in range(10):
        n_a = len(idx_act)
        B_a = bits_33[idx_act]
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
            return -1, len(w_l), 999.0, 0, None, None
        sol = res.x * S
        bias_s = int(round(sol[1]))
        delt_s = np.rint(sol[2:]).astype(np.int64)
        err_all = raw_err + bias_s + ((w_l[:, None] >> np.arange(33)) & 1) @ delt_s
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

u_id_all = np.rint(2.0 * P_code + 1.5 * (P_code.astype(np.float64)**2) / float(1<<25) + 1.25 * (P_code.astype(np.float64)**3) / float(1<<50)).astype(np.int64)

cands = [
    ("Ideal cubic (reference)", None),
    ("w13 + w12 + cub4 - 6", w13 + w12 + cub4 - 6),
    ("w13 + w12 + cub3_8bin - 6", w13 + w12 + cub3_signed - 6),
    ("w13 + w12_t11 + cub3_8bin - 5", w13 + w12_trunc11 + cub3_signed - 5),
    ("w13 + w12_t10 + cub3_8bin - 3", w13 + w12_trunc10 + cub3_signed - 3),
    ("w13 + w12_t10 + cub4 - 3", w13 + w12_trunc10 + cub4 - 3),
]

best_alg = None
for name, h_base in cands:
    if h_base is None:
        u_l = u_id_all
    else:
        h_p = h_base.copy()
        h_p ^= (h_p ^ t_arr) & 1
        u_l = 2 * P_code + h_p[(P_code >> 7) + 2048]
    out_r = int(np.sum((u_l < -(1 << 19)) | (u_l >= (1 << 19))))
    y_l, _ = numeric.main(q_l, u_l)
    w_l = cyclic_obs(y_l, k_l)
    raw_err = ((w_l.astype(np.uint64) << 28) + off_l - ta_l).view(np.int64)
    m, nf, ch, wx, b_s, d_s = fit_lp(w_l, raw_err, to_l)
    print(f"  {name:32s}: out={out_r:2d} | margin={m:11d} | phase={ch:7.3f} | fails={nf:3d} | worst_x={wx}")
    if h_base is not None and nf == 0 and (best_alg is None or ch < best_alg[1]):
        best_alg = (name, ch, h_p, b_s, d_s)

# IF ANY ALGEBRAIC CANDIDATE PASSED 44k SAMPLES WITH 0 FAILS, CHECK ALL 3,133,452 INPUTS!!
if best_alg is not None:
    nm, ch, h_p, b_s, d_s = best_alg
    section(f"2. FULL-DOMAIN (3,133,452) CHECK OF BEST ALGEBRAIC LINEAR MODEL: {nm}")
    min_sl_full = 10**18
    fails_full = 0
    out_full = 0
    worst_x_full = 0
    for s in range(1, N + 1, 262144):
        xs_b = np.arange(s, min(s + 262144, N + 1), dtype=np.int64)
        kb, nb, qb, db, gb = next_rnd.inputx(xs_b)
        Pb = next_rnd.second(~next_rnd.tapered(gb, db, 5, 12, 5)[0], db)
        Pc = Pb ^ np.maximum(0, kb - 7)
        ub = 2 * Pc + h_p[(Pc >> 7) + 2048]
        out_full += int(np.sum((ub < -(1 << 19)) | (ub >= (1 << 19))))
        yb, _ = numeric.main(qb, ub)
        wb = cyclic_obs(yb, kb)
        tab, tob = numeric.reference(xs_b)
        offb = exception.offset(xs_b).astype(np.uint64) << 61
        eb = ((wb.astype(np.uint64) << 28) + offb - tab).view(np.int64) + b_s + ((wb[:, None] >> np.arange(33)) & 1) @ d_s
        slb = tob - np.abs(eb)
        fails_full += int(np.sum(slb <= 0))
        if int(slb.min()) < min_sl_full:
            min_sl_full = int(slb.min())
            worst_x_full = int(xs_b[np.argmin(slb)])
    ch_full = (33.0 / 4.0) * (0.56 * math.log2((2**64) * 33.0 / (math.pi * min_sl_full)) + 5.3) + 0.25 if min_sl_full > 0 else 999.0
    print(f"  ALL 3,133,452 INPUTS: out_of_20b={out_full}, fails={fails_full}, min_slack={min_sl_full}, phase={ch_full:.4f}, worst_x={worst_x_full}")

print(f"\nDone in {time.time()-t0:.1f}s")
