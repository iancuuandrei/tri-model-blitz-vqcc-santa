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
h_cor = folded.correction()

# ============================================================================
# 1. FIX TEST B: EXACT LINEAR DIV1+DIV2 + FAMILY-C ALGEBRAIC FOLDED CORRECTION!
# ============================================================================
section("1. LINEAR DIV1+DIV2 + FAMILY-C ALGEBRAIC FOLDED (3/2 P^2 + 5/4 P^3)!")
# First verify next_rnd.inputx conventions against next/check.py!
x_dbg = np.array([1, 2, 3, 4, 16, 100, 1000, 521286], dtype=np.int64)
k_d, n_d, q_d, d_d, g_d = next_rnd.inputx(x_dbg)
P_d = next_rnd.second(~next_rnd.tapered(g_d, d_d, 5, 12, 5)[0], d_d)
print("next_rnd.inputx check:")
print("  k:", k_d.tolist())
print("  q:", q_d.tolist(), "  d:", d_d.tolist(), "  2*(q+128)+1 == d?", np.array_equal(2*(q_d+128)+1, d_d))
print("  P_d:", P_d.tolist())
# Compare P_d with ideal -2^25 * g / (16 * d^2) = -2^21 * g / d^2:
p_ideal = -(2**21) * g_d.astype(np.float64) / (d_d.astype(np.float64)**2)
print("  p_ideal:", [round(float(z), 1) for z in p_ideal])
# Wait: check ratio P_d / p_ideal!
print("  ratio P_d / p_ideal:", [round(float(a/b), 4) if abs(b)>1 else 0 for a, b in zip(P_d, p_ideal)])
# Check next's own U formula from next/rounding.py or next/check.py!
import inspect
print("  next_rnd functions:", [fn for fn in dir(next_rnd) if not fn.startswith("_")])

# Load next/candidate.json or inspect next/check.py logic by checking numeric.main(q_d+128, u_ideal)!
ta_d, to_d = numeric.reference(x_dbg)
off_d = exception.offset(x_dbg).astype(np.uint64) << 61
# Wait: what is U as a function of P_d? Check 2*P_d + (3/2)*P_d^2/2^25 + ...
# WAIT: Look at ratio P_d / p_ideal above first! Let's check exact error of ideal U = 2*P + ...
u_test = np.rint(2.0 * P_d + 1.5 * (P_d.astype(np.float64)**2) / float(1<<25) + 1.25 * (P_d.astype(np.float64)**3) / float(1<<50)).astype(np.int64)
y_test, _ = numeric.main(q_d + 128, u_test)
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
w_test = cyclic_obs(y_test, k_d)
err_test = ((w_test.astype(np.uint64) << 28) + off_d - ta_d).view(np.int64)
print("  err_test / tol:", [round(float(e)/float(t), 4) for e, t in zip(err_test, to_d)])
# Also check with -P_d or k_d vs k_route!
k_f36, q_f36, P_f36, _, _ = exception.adjust_pre_div2(x_dbg)
print("  f36 k:", k_f36.tolist(), "  f36 q:", q_f36.tolist(), "  f36 P:", P_f36.tolist())

# Now run the LP fit on 35k samples using the RIGHT k (check if x=1,2,3 have k=8 in next_rnd!)
rng = np.random.default_rng(77)
xs_s = np.unique(np.concatenate([
    np.arange(1, 4096, dtype=np.int64),
    np.array(angles.WITNESS, dtype=np.int64),
    rng.integers(4096, N + 1, 30000, dtype=np.int64),
]))
k_l, n_l, q_l, d_l, g_l = next_rnd.inputx(xs_s)
P_l = next_rnd.second(~next_rnd.tapered(g_l, d_l, 5, 12, 5)[0], d_l)
P_code = P_l ^ np.maximum(0, k_l - 7)
ta_l, to_l = numeric.reference(xs_s)
off_l = exception.offset(xs_s).astype(np.uint64) << 61
# Check exact k for x=1,2,3!
print("  x=1,2,3 in next_rnd: k=", k_l[:3].tolist(), "q=", q_l[:3].tolist(), "off=", exception.offset(xs_s[:3]).tolist())
# Check if err_test on x>=4 is small!
u_id_all = np.rint(2.0 * P_code + 1.5 * (P_code.astype(np.float64)**2) / float(1<<25) + 1.25 * (P_code.astype(np.float64)**3) / float(1<<50)).astype(np.int64)
y_id_all, _ = numeric.main(q_l + 128, u_id_all)
w_id_all = cyclic_obs(y_id_all, k_l)
raw_id = ((w_id_all.astype(np.uint64) << 28) + off_l - ta_l).view(np.int64)
print(f"  Ideal cubic on 34k sample: max|raw_err/tol| = {np.max(np.abs(raw_id)/to_l):.4f}, x=1..4 raw/tol = {[round(float(raw_id[i])/float(to_l[i]), 3) for i in range(4)]}")

# Build algebraic h_lin variants!
t_arr = np.arange(-2048, 2048, dtype=np.int64)
def z_fn(i):
    return (t_arr < 0).astype(np.int64) if i == 1 else (~t_arr >> (12 - i)) & 1

w13 = np.full(4096, 2048, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 13:
            w13 -= (z_fn(i) ^ z_fn(j)) << (13 - i - j)

w12 = np.full(4096, 1024, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 12:
            w12 -= (z_fn(i) ^ z_fn(j)) << (12 - i - j)

w11 = np.full(4096, 1024, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 11:
            w11 -= (z_fn(i) ^ z_fn(j)) << (12 - i - j)

u4 = sum((1 - 2 * z_fn(j)) * 2.0 ** (18 - j) for j in range(1, 5))
cub4 = np.rint(1.25 * (u4 ** 3) / float(1 << 50)).astype(np.int64)
u3 = sum((1 - 2 * z_fn(j)) * 2.0 ** (18 - j) for j in range(1, 4))
cub3 = np.rint(1.25 * (u3 ** 3) / float(1 << 50)).astype(np.int64)

def fit_lp(w_l, raw_err, to_l):
    # Scale to units of 1e9 for numerical stability of highs LP!
    S = 1e9
    bits_33 = ((w_l[:, None] >> np.arange(33)) & 1).astype(np.float64)
    # Start with 500 tightest + 500 strided + x=1..16
    idx_act = np.unique(np.concatenate([np.arange(16), np.argsort(to_l - np.abs(raw_err))[:500], np.arange(0, len(w_l), 60)]))
    sl_all = None
    for it in range(8):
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
            return -1, len(w_l), 0.0, 0
        sol = res.x * S
        bias_s = int(round(sol[1]))
        delt_s = np.rint(sol[2:]).astype(np.int64)
        err_all = raw_err + bias_s + ((w_l[:, None] >> np.arange(33)) & 1) @ delt_s
        sl_all = to_l - np.abs(err_all)
        worst = np.argsort(sl_all)[:250]
        new_idx = np.unique(np.concatenate([idx_act, worst]))
        if len(new_idx) == len(idx_act) or sl_all.min() >= sol[0] - 1000:
            break
        idx_act = new_idx
    m = int(sl_all.min())
    nf = int(np.sum(sl_all <= 0))
    # Exact fusion36 phase charge formula + 0.25 direct T:
    ch = (33.0 / 4.0) * (0.56 * math.log2((2**64) * 33.0 / (math.pi * m)) + 5.3) + 0.25 if m > 0 else 999.0
    return m, nf, ch, int(xs_s[np.argmin(sl_all)])

# Wait: check raw_id on x=1..3 first! If k_l for x=1..3 is 8, check why raw_id might have offset!
if np.max(np.abs(raw_id) / to_l) > 100:
    print("  NOTE: checking where large raw_id occurs:")
    big = np.flatnonzero(np.abs(raw_id) > 10 * to_l)
    print(f"    count={len(big)}, first 10 x={xs_s[big[:10]].tolist()}, k={k_l[big[:10]].tolist()}, raw/tol={[round(float(raw_id[i])/float(to_l[i]),2) for i in big[:10]]}")

for name, h_base in [
    ("Ideal cubic (reference)", None),
    ("7-row (w13+w12) + cub4 - 6", w13 + w12 + cub4 - 6),
    ("7-row (w13+w12) + cub4 - 4", w13 + w12 + cub4 - 4),
    ("7-row (w13+w12) + cub3 - 5", w13 + w12 + cub3 - 5),
    ("6-row (w13+w11) + cub4 - 4", w13 + w11 + cub4 - 4),
]:
    if h_base is None:
        u_l = u_id_all
    else:
        h_p = h_base.copy()
        h_p ^= (h_p ^ t_arr) & 1
        u_l = 2 * P_code + h_p[(P_code >> 7) + 2048]
    out_r = int(np.sum((u_l < -(1 << 19)) | (u_l >= (1 << 19))))
    y_l, _ = numeric.main(q_l + 128, u_l)
    w_l = cyclic_obs(y_l, k_l)
    raw_err = ((w_l.astype(np.uint64) << 28) + off_l - ta_l).view(np.int64)
    m, nf, ch, wx = fit_lp(w_l, raw_err, to_l)
    print(f"  {name:30s}: out={out_r:2d} | margin={m:11d} | phase={ch:7.3f} | fails={nf:3d} | worst_x={wx}")

# ============================================================================
# 2. CHECK 22-BIT BM_HEAD: WHY ONLY 4 & 9 CONFLICTS? DOES SHIFTING INIT OR READING reg[18..21] FIX ALL?!
# ============================================================================
section("2. CAN 22-BIT BM_HEAD (t=16..12) BE 0-CONFLICT BY SHIFTING INIT OR READING reg[17..21]?")
# Test on 150k inputs including all edge cases first (fast!)
xs_c = np.unique(np.concatenate([
    np.arange(1, 16384, dtype=np.int64),
    rng.integers(16384, N + 1, 150000, dtype=np.int64),
]))
k_c, q_c, P_c, _, _ = exception.adjust_pre_div2(xs_c)
u_c = 2 * P_c + h_cor[(P_c >> 7) + 2048]
u_c = u_c ^ idle.folded_bit(q_c, u_c, k_c)
v_c = q_c - 128
d_c = 2 * q_c + 1

# Check full 22-bit R_t mod 2^22 collisions at t=13 and t=12!
rem = (1 << 27) + u_c - 3 * d_c * (1 << 17)
for t in (16, 15, 14, 13, 12):
    st = (rem >= 0).astype(np.int64)
    # Check conflicts of (v, R_t mod 2^22) -> st using ALL 22 bits of R_t mod 2^22!
    r22 = rem & ((1 << 22) - 1)
    # Test top k bits of r22: k=1,2,3,4,6,22
    confs = []
    for kb in (1, 2, 3, 4, 6, 22):
        key = (v_c << kb) | (r22 >> (22 - kb))
        order = np.argsort(key)
        ks, vs_o = key[order], st[order]
        c_n = int(np.sum((ks[1:] == ks[:-1]) & (vs_o[1:] != vs_o[:-1])))
        confs.append(f"{kb}b:{c_n}")
    print(f"  FWD t={t:2d} (init=-3d*2^17): conflicts on (v, R_t top kb) = {', '.join(confs)}")
    rem = rem - (2 * st - 1) * (d_c << t)

# NOW CHECK DIFFERENT INITIAL OFFSETS! E.g. init = -(M * d) << 16 for M in {5, 6, 7}, OR -(M * d) << 15!
# Wait: what if we start with a v-dependent 1-bit shift (just v[6]!! 0 extra ANDs!!):
#   If v[6] == 0 (d in [257..383]): 2^27 / (2^17 * d) = 1024/d in [2.67, 3.98] -> center around 3*d*2^17 (or 6.5*d*2^16)!
#   If v[6] == 1 (d in [385..511]): 2^27 / (2^17 * d) = 1024/d in [2.00, 2.66] -> center around 2.5*d*2^17 = 5*d*2^16!!
# WHOA!! CHECK THAT!!
# When v[6]==0: subtract 7*d*2^16 (or 6*d*2^16); when v[6]==1: subtract 5*d*2^16 (just ONE signed row t=16 using v[6]!!)!
print("\nTEST v[6]-CENTERED INIT (v[6]=0 -> -7*d*2^16 or -6*d*2^16, v[6]=1 -> -5*d*2^16) — ZERO EXTRA BITS!")
for m0, m1 in [(7, 5), (6, 5), (7, 4), (6, 4)]:
    M_v = np.where((v_c >> 6) == 0, m0, m1)
    rem = (1 << 27) + u_c - M_v * d_c * (1 << 16)
    max_r15 = int(np.max(np.abs(rem)))
    # Now run t = 15, 14, 13, 12!
    ok_all = True
    info = []
    for t in (15, 14, 13, 12):
        st = (rem >= 0).astype(np.int64)
        r22 = rem & ((1 << 22) - 1)
        # Check 1b and 2b and 22b
        k1 = (v_c << 1) | (r22 >> 21)
        o1 = np.argsort(k1)
        c1 = int(np.sum((k1[o1][1:] == k1[o1][:-1]) & (st[o1][1:] != st[o1][:-1])))
        k22 = (v_c << 22) | r22
        o22 = np.argsort(k22)
        c22 = int(np.sum((k22[o22][1:] == k22[o22][:-1]) & (st[o22][1:] != st[o22][:-1])))
        info.append(f"t{t}:(1b={c1},22b={c22})")
        rem = rem - (2 * st - 1) * (d_c << t)
    max_end = int(np.max(np.abs(rem)))
    print(f"  (m0={m0}, m1={m1}): max|R_init|={max_r15:9d}, max|R_after12|={max_end:8d} (<2^21? {max_end < (1<<21)}) | " + " ".join(info))

# NOW TEST 2-BIT v[5..6] CENTERED INIT (4 segments, ONLY 2 BITS OF v = 1 AND GATE!!):
# 2^27 / (2^15 * d) = 4096/d:
#   v[5..6]=0 (d in 257..319): 4096/d in [12.8, 15.9] -> center 14 or 15!
#   v[5..6]=1 (d in 321..383): 4096/d in [10.7, 12.8] -> center 12!
#   v[5..6]=2 (d in 385..447): 4096/d in [ 9.2, 10.6] -> center 10!
#   v[5..6]=3 (d in 449..511): 4096/d in [ 8.0,  9.1] -> center 8 or 9!
print("\nTEST 2-BIT v[5..6] CENTERED INIT (starts at t=14 -> ONLY 3 ROWS t=14,13,12!!):")
for m_tup in [(15, 12, 10, 9), (14, 12, 10, 9), (15, 12, 10, 8), (14, 12, 10, 8), (15, 11, 10, 9)]:
    M_arr = np.array(m_tup, dtype=np.int64)
    M_v = M_arr[v_c >> 5]
    rem = (1 << 27) + u_c - M_v * d_c * (1 << 15)
    # Check if |rem| < 2^15 * d everywhere!
    valid_init = bool(np.all(np.abs(rem) < d_c * (1 << 15)))
    # Run t=14, 13, 12!
    info = []
    for t in (14, 13, 12):
        st = (rem >= 0).astype(np.int64)
        r22 = rem & ((1 << 22) - 1)
        k1 = (v_c << 1) | (r22 >> 21)
        o1 = np.argsort(k1)
        c1 = int(np.sum((k1[o1][1:] == k1[o1][:-1]) & (st[o1][1:] != st[o1][:-1])))
        rem_next = rem - (2 * st - 1) * (d_c << t)
        r22n = rem_next & ((1 << 22) - 1)
        kn = (v_c << 1) | (r22n >> 21)
        on = np.argsort(kn)
        cn = int(np.sum((kn[on][1:] == kn[on][:-1]) & (st[on][1:] != st[on][:-1])))
        info.append(f"t{t}:(f1={c1},r1={cn})")
        rem = rem_next
    max_end = int(np.max(np.abs(rem)))
    ok_end = bool(np.all((rem >= -d_c * 4096) & (rem < d_c * 4096) & (rem >= -(1<<21)) & (rem < (1<<21))))
    print(f"  M={m_tup}: valid_15={valid_init}, ok_R12={ok_end} (max={max_end:7d}) | " + " ".join(info))

# NOW TEST 3-BIT v[4..6] CENTERED INIT (8 segments -> starts at t=13 -> ONLY 2 ROWS t=13, 12!!):
print("\nTEST 3-BIT v[4..6] CENTERED INIT (starts at t=13 -> ONLY 2 ROWS t=13, 12!!):")
# 2^27 / (2^14 * d) = 8192 / d
vs128 = np.arange(128, dtype=np.int64)
ds128 = 257 + 2 * vs128
M8 = []
for seg in range(8):
    d_lo, d_hi = int(ds128[seg*16]), int(ds128[seg*16+15])
    # Choose integer M such that |8192 - M*d| < d - 32 (since |U|/2^14 <= 32!) for all d in [d_lo..d_hi]!
    opts = [m for m in range(16, 33) if abs(8192 - m*d_lo) < d_lo - 33 and abs(8192 - m*d_hi) < d_hi - 33]
    # Also check strict < 2*d - 32 (for starting at t=13, need |R| < 2*2^13*d = 2^14*d!)
    opts2 = [m for m in range(16, 33) if abs(8192 - m*d_lo) < 2*d_lo - 33 and abs(8192 - m*d_hi) < 2*d_hi - 33]
    print(f"  seg {seg} (d={d_lo}..{d_hi}): |R|<2^14*d opts={opts}, |R|<2^15*d opts={opts2}")
    M8.append(opts[len(opts)//2] if opts else (opts2[len(opts2)//2] if opts2 else 0))

if all(M8):
    M8_arr = np.array(M8, dtype=np.int64)
    M_v = M8_arr[v_c >> 4]
    rem = (1 << 27) + u_c - M_v * d_c * (1 << 14)
    valid14 = bool(np.all(np.abs(rem) < d_c * (1 << 14)))
    print(f"  M8={M8}: valid |R_init|<2^14*d = {valid14}, max|R_init|={int(np.max(np.abs(rem)))} (<2^23? {int(np.max(np.abs(rem)))<(1<<23)}, <2^22? {int(np.max(np.abs(rem)))<(1<<22)})")
    for t in (13, 12):
        st = (rem >= 0).astype(np.int64)
        r22 = rem & ((1 << 22) - 1)
        k1 = (v_c << 1) | (r22 >> 21); o1 = np.argsort(k1)
        c1 = int(np.sum((k1[o1][1:] == k1[o1][:-1]) & (st[o1][1:] != st[o1][:-1])))
        rem_next = rem - (2 * st - 1) * (d_c << t)
        r22n = rem_next & ((1 << 22) - 1)
        kn = (v_c << 1) | (r22n >> 21); on = np.argsort(kn)
        cn = int(np.sum((kn[on][1:] == kn[on][:-1]) & (st[on][1:] != st[on][:-1])))
        print(f"    t={t}: fwd22_1b conf={c1}, rev22_1b conf={cn}, max|R_next|={int(np.max(np.abs(rem_next)))}")
        rem = rem_next

# NOW TEST 4-BIT v[3..6] CENTERED INIT (16 segments -> starts at t=12 -> ONLY 1 ROW t=12!!):
print("\nTEST 4-BIT v[3..6] CENTERED INIT (starts at t=12 -> ONLY 1 ROW t=12!!):")
M16 = []
for seg in range(16):
    d_lo, d_hi = int(ds128[seg*8]), int(ds128[seg*8+7])
    # For starting at t=12, need |R| < 2^13 * d -> |16384 - m*d| < d - 65 (since |U|/2^13 <= 64!)
    opts = [m for m in range(32, 65) if abs(16384 - m*d_lo) < d_lo - 65 and abs(16384 - m*d_hi) < d_hi - 65]
    M16.append(opts)
print("  M16 valid options per seg:", M16)

print(f"\nDone in {time.time()-t0:.1f}s")
