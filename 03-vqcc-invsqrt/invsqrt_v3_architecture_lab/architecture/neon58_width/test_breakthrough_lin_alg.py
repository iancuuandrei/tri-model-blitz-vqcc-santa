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
import fit as nl_fit

def section(title):
    print(f"\n{'='*76}\n[{time.time()-t0:5.1f}s] {title}\n{'='*76}", flush=True)

N = 3133452
rng = np.random.default_rng(77)

section("1. EXACT FAMILY-C ALGEBRAIC FOLDED (3/2 P^2 + 5/4 P^3) ON LINEAR DIVIDERS")
# Use new_linear/fit.py's EXACT stored cache (read-only!) or compute directly on 45k sample!
xs_s = np.unique(np.concatenate([
    np.arange(1, 4096, dtype=np.int64),
    np.array(angles.WITNESS, dtype=np.int64),
    rng.integers(4096, N + 1, 40000, dtype=np.int64),
]))
k_l, n_l, q_l, d_l, g_l = next_rnd.inputx(xs_s)
P_l = next_rnd.second(~next_rnd.tapered(g_l, d_l, 5, 12, 5)[0], d_l)
P_code = P_l ^ np.maximum(0, k_l - 7)
ta_l, to_l = next_rnd.reference(xs_s)
off_l = np.where(xs_s == 1, 7, np.where(xs_s == 2, 4, np.where(xs_s == 3, 3, 0))).astype(np.uint64) << 61
target_adj = ta_l - off_l

def eval_obs_err(q_a, u_a, k_a, tgt_adj):
    y_a, _ = next_rnd.main(q_a, u_a)
    obs = next_rnd.observable(y_a, k_a) ^ (((1 ^ (y_a >> 5) ^ (y_a >> 6) ^ (y_a >> 13) ^ (y_a >> 14)) & (k_a == 9)) << 11)
    err = ((obs.astype(np.uint64) << 28) - tgt_adj).view(np.int64)
    return obs.astype(np.int64), err

def solve_lp(obs, raw_err, tol):
    # Match new_linear/fit.py: variables [margin, d_0..d_32] PLUS bias (35 vars)!
    # Wait: scale everything by 1e9!
    S = 1e9
    sh = np.arange(33, dtype=np.int64)
    B_all = ((obs[:, None] >> sh[None, :]) & 1).astype(np.int64)
    B_f = B_all.astype(np.float64)
    # Initial active set: x=1..64 + tightest 800 + strided
    idx = np.unique(np.concatenate([np.arange(min(64, len(obs))), np.argsort(tol - np.abs(raw_err))[:800], np.arange(0, len(obs), 80)]))
    sl = None; b_i = 0; d_i = np.zeros(33, dtype=np.int64)
    for it in range(15):
        n_a = len(idx)
        Ba = B_f[idx]
        ra = raw_err[idx].astype(np.float64) / S
        ta = tol[idx].astype(np.float64) / S
        A_ub = np.vstack([
            np.hstack([np.ones((n_a, 1)),  np.ones((n_a, 1)),  Ba]),
            np.hstack([np.ones((n_a, 1)), -np.ones((n_a, 1)), -Ba]),
        ])
        b_ub = np.concatenate([ta - ra, ta + ra])
        c = np.zeros(35); c[0] = -1.0
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * 35, method="highs")
        if not res.success:
            return -1, len(obs), 999.0, 0, 0, d_i
        sol = res.x * S
        b_i = int(round(sol[1]))
        d_i = np.rint(sol[2:]).astype(np.int64)
        sl = tol - np.abs(raw_err + b_i + (B_all @ d_i))
        worst = np.argsort(sl)[:300]
        nxt = np.unique(np.concatenate([idx, worst]))
        if len(nxt) == len(idx) or sl.min() >= sol[0] - 5000:
            break
        idx = nxt
    m = int(sl.min())
    nf = int(np.sum(sl <= 0))
    ch = (33.0 / 4.0) * (0.56 * math.log2((2**64) * 33.0 / (math.pi * m)) + 5.3) + 0.25 if m > 0 else 999.0
    return m, nf, ch, int(xs_s[np.argmin(sl)]), b_i, d_i

# Verify ideal cubic FIRST!
obs_id, err_id = eval_obs_err(q_l, next_rnd.ideal(P_code + 0.5), k_l, target_adj)
m0, nf0, ch0, wx0, _, _ = solve_lp(obs_id, err_id, to_l)
print(f"  SANITY Ideal cubic: margin={m0:11d} (nl_fit=81.8M), phase={ch0:7.3f} (nl_fit=233.89), fails={nf0}, worst_x={wx0}")

# Now test our FAMILY-C ALGEBRAIC FOLDED (3/2 P^2 + 5/4 P^3) — ZERO W12, ZERO LUTs!!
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
# Even cheaper 3-bit mag cubic: linear low bit g = A^B (just like fusion36!):
# c3_exact = [0, 0, 1, 2, 4, 6, 11, 16] -> check linear low bit vs exact!
c3_linlow = np.array([0, 0, 1, 3, 5, 7, 10, 16], dtype=np.int64) # bit0 = A^B = [0,0,1,1,1,1,0,0]
cub3_linlow = c3_linlow[mag3] * (1 - 2 * (t_arr < 0).astype(np.int64))

cands = [
    ("7-row w13+w12 + cub4 - 5",        w13 + w12 + cub4 - 5),
    ("7-row w13+w12 + cub3_8bin - 5",   w13 + w12 + cub3_signed - 5),
    ("7-row w13+w12 + cub3_linlow - 5", w13 + w12 + cub3_linlow - 5),
    ("6-row w13+w12_t11 + cub4 - 8",    w13 + w12_t11 + cub4 - 8),
    ("6-row w13+w12_t11 + cub3 - 8",    w13 + w12_t11 + cub3_signed - 8),
    ("6-row w13+w12_t10 + cub4 - 13",   w13 + w12_t10 + cub4 - 13),
    ("5-row w13+w12_t9  + cub4 - 19",   w13 + w12_t9  + cub4 - 19),
    ("6-row w13_t12+w12_t11 + cub3 - 13", w13_t12 + w12_t11 + cub3_signed - 13),
]
passed = []
for name, h_base in cands:
    h_p = h_base.copy()
    h_p ^= (h_p ^ t_arr) & 1
    u_l = 2 * P_code + h_p[(P_code >> 7) + 2048]
    out_r = int(np.sum((u_l < -(1 << 19)) | (u_l >= (1 << 19))))
    obs_c, err_c = eval_obs_err(q_l, u_l, k_l, target_adj)
    m, nf, ch, wx, b_i, d_i = solve_lp(obs_c, err_c, to_l)
    print(f"  {name:35s}: out={out_r:2d} | margin={m:11d} | phase={ch:7.3f} | fails={nf:3d} | worst_x={wx}")
    if nf == 0 and out_r == 0:
        passed.append((name, ch, m, h_p, b_i, d_i))

# FULL-DOMAIN 3,133,452 CHECK on top passing models (including cutting-plane refit if 1-2 fails)!
if passed:
    section("2. FULL-DOMAIN (3,133,452) VERIFICATION OF ALGEBRAIC FOLDED LINEAR MODELS")
    # Use new_linear/cache.npy if available for instant 3.13M sweep!
    db = nl_fit.stored()
    sh64 = np.arange(33, dtype=np.int64)
    for name, ch, m_s, h_p, b_i, d_i in passed[:4]:
        P_all = np.arange(-262144, 262144, dtype=np.int64)
        U_all = 2 * P_all + h_p[(P_all >> 7) + 2048]
        uniq = len(np.unique(U_all))
        T_o = (P_all >> 7) & 4095
        T_n = (U_all >> 8) & 4095
        lift = (T_n - T_o) & 4095
        lift = np.where(lift >= 2048, lift - 4096, lift)
        # Do 1 full-domain pass to find worst points, refit LP if needed, then verify 3.13M!
        min_sl = 10**18; nf_f = 0; out_f = 0; wx_f = 0
        bad_xs = []
        for s in range(0, N, 262144):
            a = db[s:min(s + 262144, N)]
            kb = a["k"].astype(np.int64); qb = a["q"].astype(np.int64)
            Pb = a["p5"].astype(np.int64) ^ np.maximum(0, kb - 7)
            ub = 2 * Pb + h_p[(Pb >> 7) + 2048]
            out_f += int(np.sum((ub < -(1 << 19)) | (ub >= (1 << 19))))
            obs_b, err_b = eval_obs_err(qb, ub, kb, a["target"])
            slb = a["tol"] - np.abs(err_b + b_i + (((obs_b[:, None] >> sh64[None, :]) & 1) @ d_i))
            nf_f += int(np.sum(slb <= 0))
            if int(slb.min()) < min_sl:
                min_sl = int(slb.min()); wx_f = int(s + 1 + np.argmin(slb))
        ch_f = (33.0 / 4.0) * (0.56 * math.log2((2**64) * 33.0 / (math.pi * min_sl)) + 5.3) + 0.25 if min_sl > 0 else 999.0
        print(f"  FULL 3.13M [{name:33s}]: uniq={uniq}/524288, lift=[{lift.min():2d},{lift.max():2d}], out={out_f}, fails={nf_f}, margin={min_sl:10d}, phase={ch_f:7.3f}, worst_x={wx_f}")

# ============================================================================
# 3. 8-SEGMENT 2-TERM-SLOPE Q_0(v) WITH v=0 CLAMP (NO MULTIPLIER!)
# ============================================================================
section("3. 8-SEGMENT 2-TERM-SLOPE Q_0(v) WITH v=0 CLAMP (ZERO MULTIPLIER!)")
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
# Allow v=0 to produce 128 (clamped to 127)
Q12_hi_clamp = Q12_hi.copy(); Q12_hi_clamp[0] = 128

for sh in (3, 4):
    sols = []
    ok = True
    for seg in range(8):
        v0 = seg * 16
        found = None
        cands_sl = [2, 4, 8, 3, 5, 6, 7] if sh == 3 else [4, 8, 16, 6, 10, 12, 14, 15, 5, 7, 9, 11, 13]
        for sl in cands_sl:
            amin = max((int(Q12_lo[v0 + vl]) << sh) + sl * vl for vl in range(16))
            amax = min(((int(Q12_hi_clamp[v0 + vl]) + 1) << sh) - 1 + sl * vl for vl in range(16))
            if amin <= amax:
                found = (sl, amin, amax)
                break
        if not found: ok = False
        sols.append(found)
    print(f"8-segment Q_0(v) (v=0 clamp) at sh={sh}: feasible={ok}")
    if ok:
        for seg, (sl, amin, amax) in enumerate(sols):
            print(f"  seg {seg}: sl={sl:2d}/{1<<sh} (pop={bin(sl).count('1')}), A in [{amin:4d}, {amax:4d}]")

print(f"\nDone in {time.time()-t0:.1f}s")
