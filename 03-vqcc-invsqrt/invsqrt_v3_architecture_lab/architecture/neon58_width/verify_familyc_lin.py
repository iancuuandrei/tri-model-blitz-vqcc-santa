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
t_arr = np.arange(-2048, 2048, dtype=np.int64)
def z_fn(i):
    return (t_arr < 0).astype(np.int64) if i == 1 else (~t_arr >> (12 - i)) & 1

# Exact folded quadratic sum at full 12-bit precision (with half-unit weight 14 included):
# Identity: for u = sum_{i=1}^{12} (1 - 2 z_i) * 2^{18-i} (= P_mid = 128*t + 64 - 1/2?):
#   u^2 / 2^25 = 2048 - sum_{1<=i<j<=12} (z_i ^ z_j) * 2^{13 - i - j} + const
# Notice:
#   w_full = 4096 - sum_{1<=i<j<=12, i+j<=14} (z_i ^ z_j) << (14 - i - j)   [units of 0.5!]
#   Then 1.5 * u^2 / 2^25 = (3 * w_full) >> 2  =  (w_full >> 1) + (w_full >> 2)!!
w_halfunit = np.full(4096, 4096, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 14:
            w_halfunit -= (z_fn(i) ^ z_fn(j)) << (14 - i - j)

# Check EXACT match against 1.5 * (P_mid+0.5)^2 / 2^25!
P_mid = t_arr * 128 + 64
ideal_h = next_rnd.ideal(P_mid + 0.5) - 2 * P_mid
# Exact 4-bit folded cubic (16 bins of signed t >> 8, or 8 bins of mag3):
# Wait: u_exact = P_mid + 0.5; check 4-bit mag (mag4 = (t ^ (t>>15)) >> 7 in 0..15) AND 3-bit mag (0..7)!
mag4 = (t_arr ^ (t_arr >> 15)) >> 7  # 0..15
c4_vals = np.array([int(round(1.25 * ((2*m + 1)**3) / 2048.0)) for m in range(16)], dtype=np.int64)
cub4_16 = c4_vals[mag4] * (1 - 2 * (t_arr < 0).astype(np.int64))
mag3 = (t_arr ^ (t_arr >> 15)) >> 8  # 0..7
c3_vals = np.array([int(round(1.25 * ((2*m + 1)**3) / 256.0)) for m in range(8)], dtype=np.int64)
cub3_8 = c3_vals[mag3] * (1 - 2 * (t_arr < 0).astype(np.int64))

# Exact sum in integer arithmetic:
#   3 * w_halfunit / 4  = (w_halfunit + (w_halfunit >> 1)) >> 1 ? No: 3*w_halfunit >> 2!
# Wait: in binary rows (NO multiply by 3!):
#   w_row_a = 2048 - sum_{i+j<=14} (z_i^z_j) * 2^{13-i-j}   (has 0.5 weight at i+j=14 -> 6 bits!)
#   w_row_b = 1024 - sum_{i+j<=13} (z_i^z_j) * 2^{12-i-j}   (has 0.5 weight at i+j=13 -> 6 bits!)
# Notice (w_halfunit >> 1) + (w_halfunit >> 2) differs from (3*w_halfunit) >> 2 by at most 1!
# Even better: compute exact sum of 2*w_a + w_b at half-unit scale, then >> 1!
w14_u2 = np.full(4096, 4096, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 14:
            w14_u2 -= (z_fn(i) ^ z_fn(j)) << (14 - i - j)
w13_u2 = np.full(4096, 2048, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 13:
            w13_u2 -= (z_fn(i) ^ z_fn(j)) << (13 - i - j)
# Compare against ideal_h!
for lbl, h_cand in [
    ("3*w14>>2 + cub4_16", ((3 * w14_u2 + 2) >> 2) + cub4_16),
    ("(w14_u2 + w13_u2 + 1)>>1 + cub4_16", ((w14_u2 + w13_u2 + 1) >> 1) + cub4_16),
    ("(w14_u2 + w13_u2 + 1)>>1 + cub3_8",  ((w14_u2 + w13_u2 + 1) >> 1) + cub3_8),
]:
    d = h_cand - ideal_h
    print(f"  {lbl:38s}: diff range=[{d.min():+3d}, {d.max():+3d}], max|diff-round(mean)|={np.max(np.abs(d - round(float(np.mean(d))))):.1f}")

# Check LP + FULL-DOMAIN 3,133,452 inputs on these exact Family-C algebraic folded linear corrections!
section("1. LP & FULL-DOMAIN 3,133,452 VERIFICATION OF ALGEBRAIC FOLDED LINEAR MODELS")
db = nl_fit.stored()
rng = np.random.default_rng(77)
idx_s = np.unique(np.concatenate([
    np.arange(0, 4096, dtype=np.int64),
    np.array(angles.WITNESS, dtype=np.int64) - 1,
    rng.integers(4096, N, 40000, dtype=np.int64),
]))
a_s = db[idx_s]
k_s = a_s["k"].astype(np.int64); q_s = a_s["q"].astype(np.int64)
P_s = a_s["p5"].astype(np.int64) ^ np.maximum(0, k_s - 7)
tgt_s = a_s["target"]; tol_s = a_s["tol"]

def eval_obs_err(q_a, u_a, k_a, tgt_adj):
    y_a, _ = next_rnd.main(q_a, u_a)
    obs = next_rnd.observable(y_a, k_a) ^ (((1 ^ (y_a >> 5) ^ (y_a >> 6) ^ (y_a >> 13) ^ (y_a >> 14)) & (k_a == 9)) << 11)
    err = ((obs.astype(np.uint64) << 28) - tgt_adj).view(np.int64)
    return obs.astype(np.int64), err

def solve_lp_full(h_p, label):
    sh = np.arange(33, dtype=np.int64)
    S = 1e9
    # Check injectivity & lift on all 524,288 P
    P_all = np.arange(-262144, 262144, dtype=np.int64)
    U_all = 2 * P_all + h_p[(P_all >> 7) + 2048]
    uniq = len(np.unique(U_all))
    T_o = (P_all >> 7) & 4095; T_n = (U_all >> 8) & 4095
    lift = (T_n - T_o) & 4095; lift = np.where(lift >= 2048, lift - 4096, lift)

    # First solve LP on 44k sample
    u_s = 2 * P_s + h_p[(P_s >> 7) + 2048]
    obs_s, err_s = eval_obs_err(q_s, u_s, k_s, tgt_s)
    B_s = ((obs_s[:, None] >> sh[None, :]) & 1).astype(np.int64)
    idx = np.unique(np.concatenate([np.arange(64), np.argsort(tol_s - np.abs(err_s))[:800], np.arange(0, len(obs_s), 80)]))
    b_i = 0; d_i = np.zeros(33, dtype=np.int64)
    for it in range(12):
        Ba = B_s[idx].astype(np.float64); ra = err_s[idx].astype(np.float64) / S; ta = tol_s[idx].astype(np.float64) / S
        n_a = len(idx)
        A_ub = np.vstack([np.hstack([np.ones((n_a,1)), np.ones((n_a,1)), Ba]), np.hstack([np.ones((n_a,1)), -np.ones((n_a,1)), -Ba])])
        b_ub = np.concatenate([ta - ra, ta + ra])
        c = np.zeros(35); c[0] = -1.0
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(None,None)]*35, method="highs")
        if not res.success: return None
        sol = res.x * S
        b_i = int(round(sol[1])); d_i = np.rint(sol[2:]).astype(np.int64)
        sl = tol_s - np.abs(err_s + b_i + (B_s @ d_i))
        nxt = np.unique(np.concatenate([idx, np.argsort(sl)[:300]]))
        if len(nxt) == len(idx) or sl.min() >= sol[0] - 5000: break
        idx = nxt
    m_s = int(sl.min())
    print(f"  [{label:36s}] sample margin={m_s:11d}, uniq={uniq}/524288, lift=[{lift.min():2d},{lift.max():2d}]", flush=True)
    if m_s <= 0:
        return dict(label=label, passed=False, sample_margin=m_s, uniq=uniq, lift=[int(lift.min()), int(lift.max())])

    # Full-domain cutting-plane verification (up to 3 full passes!)
    # Keep active set of worst global rows!
    act_B = B_s[idx]; act_r = err_s[idx]; act_t = tol_s[idx]
    for outer in range(3):
        min_sl = 10**18; nf = 0; out_f = 0; wx = 0
        add_B = []; add_r = []; add_t = []
        for s in range(0, N, 262144):
            ab = db[s:min(s + 262144, N)]
            kb = ab["k"].astype(np.int64); qb = ab["q"].astype(np.int64)
            Pb = ab["p5"].astype(np.int64) ^ np.maximum(0, kb - 7)
            ub = 2 * Pb + h_p[(Pb >> 7) + 2048]
            out_f += int(np.sum((ub < -(1 << 19)) | (ub >= (1 << 19))))
            ob, eb = eval_obs_err(qb, ub, kb, ab["target"])
            Bb = ((ob[:, None] >> sh[None, :]) & 1).astype(np.int64)
            slb = ab["tol"] - np.abs(eb + b_i + (Bb @ d_i))
            nf += int(np.sum(slb <= 0))
            if int(slb.min()) < min_sl:
                min_sl = int(slb.min()); wx = int(s + 1 + np.argmin(slb))
            # Collect tightest 40 per batch
            ti = np.argsort(slb)[:40]
            add_B.append(Bb[ti]); add_r.append(eb[ti]); add_t.append(ab["tol"][ti])
        ch = (33.0 / 4.0) * (0.56 * math.log2((2**64) * 33.0 / (math.pi * min_sl)) + 5.3) + 0.25 if min_sl > 0 else 999.0
        print(f"    full pass {outer}: out={out_f}, fails={nf}, margin={min_sl:11d}, phase={ch:7.4f}, worst_x={wx}", flush=True)
        if nf == 0 and outer >= 1:
            return dict(label=label, passed=True, full_margin=min_sl, phase=ch, worst_x=wx, out=out_f, uniq=uniq, lift=[int(lift.min()), int(lift.max())])
        # Refit LP with worst global points added!
        act_B = np.vstack([act_B] + add_B)
        act_r = np.concatenate([act_r] + add_r)
        act_t = np.concatenate([act_t] + add_t)
        n_a = len(act_r)
        Ba = act_B.astype(np.float64); ra = act_r.astype(np.float64) / S; ta = act_t.astype(np.float64) / S
        A_ub = np.vstack([np.hstack([np.ones((n_a,1)), np.ones((n_a,1)), Ba]), np.hstack([np.ones((n_a,1)), -np.ones((n_a,1)), -Ba])])
        b_ub = np.concatenate([ta - ra, ta + ra])
        c = np.zeros(35); c[0] = -1.0
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(None,None)]*35, method="highs")
        if not res.success: break
        sol = res.x * S
        b_i = int(round(sol[1])); d_i = np.rint(sol[2:]).astype(np.int64)
        if nf == 0 and abs(sol[0] - min_sl) < 10000:
            return dict(label=label, passed=True, full_margin=min_sl, phase=ch, worst_x=wx, out=out_f, uniq=uniq, lift=[int(lift.min()), int(lift.max())])
    return dict(label=label, passed=(nf == 0 and out_f == 0), full_margin=min_sl, phase=ch, worst_x=wx, out=out_f, uniq=uniq, lift=[int(lift.min()), int(lift.max())])

res_list = []
for lbl, h_raw in [
    ("3*w14>>2 + cub4_16 - 2",              ((3 * w14_u2 + 2) >> 2) + cub4_16 - 2),
    ("(w14_u2+w13_u2+1)>>1 + cub4_16 - 1",  ((w14_u2 + w13_u2 + 1) >> 1) + cub4_16 - 1),
    ("(w14_u2+w13_u2+1)>>1 + cub3_8 - 1",   ((w14_u2 + w13_u2 + 1) >> 1) + cub3_8 - 1),
]:
    hp = h_raw.copy()
    hp ^= (hp ^ t_arr) & 1
    r = solve_lp_full(hp, lbl)
    res_list.append(r)

(HERE / "alg_lin_verified.json").write_text(json.dumps(res_list, indent=2) + "\n")
print(f"\nDone in {time.time()-t0:.1f}s")
