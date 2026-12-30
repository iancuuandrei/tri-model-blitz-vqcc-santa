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
section("1. LINEAR DIV1+DIV2 + ALGEBRAIC FOLDED (3/2 P^2 + 5/4 P^3) USING next_rnd.observable!")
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

# Check ideal first using next_rnd.ideal(P_code + 0.5) and next_rnd.observable!
u_id = next_rnd.ideal(P_code + 0.5)
y_id, _ = next_rnd.main(q_l, u_id)
w_id = next_rnd.observable(y_id, k_l)
raw_id = ((w_id.astype(np.uint64) << 28) + off_l - ta_l).view(np.int64)
print(f"Ideal next_rnd check: max|raw_err/tol| = {np.max(np.abs(raw_id)/to_l):.4f}, raw fails={int(np.sum(np.abs(raw_id)>=to_l))}")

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
w13_t12 = make_w(13, 11, trunc=12)

u4 = sum((1 - 2 * z_fn(j)) * 2.0 ** (18 - j) for j in range(1, 5))
cub4 = np.rint(1.25 * (u4 ** 3) / float(1 << 50)).astype(np.int64)
mag3 = (t_arr ^ (t_arr >> 15)) >> 8
c3_exact = np.array([int(round(1.25 * ((2*m + 1)**3) / 256.0)) for m in range(8)], dtype=np.int64)
cub3_signed = c3_exact[mag3] * (1 - 2 * (t_arr < 0).astype(np.int64))

# Check ideal_h(t) = next_rnd.ideal((t*128 + 64) + 0.5) - 2*(t*128 + 64)
P_mid = t_arr * 128 + 64
ideal_h = next_rnd.ideal(P_mid + 0.5) - 2 * P_mid
print(f"ideal_h range: [{ideal_h.min()}, {ideal_h.max()}]")
print(f"  mean(w13+w12+cub4 - ideal_h) = {np.mean(w13+w12+cub4 - ideal_h):.3f}, max|diff-mean| = {np.max(np.abs((w13+w12+cub4 - ideal_h) - np.mean(w13+w12+cub4 - ideal_h))):.3f}")
print(f"  mean(w13+w12_t11+cub3 - ideal_h) = {np.mean(w13+w12_t11+cub3_signed - ideal_h):.3f}, max|diff-mean| = {np.max(np.abs((w13+w12_t11+cub3_signed - ideal_h) - np.mean(w13+w12_t11+cub3_signed - ideal_h))):.3f}")
print(f"  mean(w13+w12_t10+cub3 - ideal_h) = {np.mean(w13+w12_t10+cub3_signed - ideal_h):.3f}, max|diff-mean| = {np.max(np.abs((w13+w12_t10+cub3_signed - ideal_h) - np.mean(w13+w12_t10+cub3_signed - ideal_h))):.3f}")

def fit_lp(w_l, raw_err, to_l):
    S = 1e9
    bits_33 = ((w_l[:, None] >> np.arange(33)) & 1).astype(np.float64)
    idx_act = np.unique(np.concatenate([np.arange(16), np.argsort(to_l - np.abs(raw_err))[:600], np.arange(0, len(w_l), 70)]))
    sl_all = None
    for it in range(12):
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

cands = [
    ("Ideal cubic (reference)", None),
    ("w13 + w12 + cub4 - 4", w13 + w12 + cub4 - 4),
    ("w13 + w12 + cub3_8bin - 4", w13 + w12 + cub3_signed - 4),
    ("w13 + w12_t11 + cub4 - 7", w13 + w12_t11 + cub4 - 7),
    ("w13 + w12_t11 + cub3_8bin - 7", w13 + w12_t11 + cub3_signed - 7),
    ("w13 + w12_t10 + cub3_8bin - 15", w13 + w12_t10 + cub3_signed - 15),
    ("w13_t12 + w12_t11 + cub3 - 10", w13_t12 + w12_t11 + cub3_signed - 10),
]
best_alg = None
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
    m, nf, ch, wx, b_s, d_s = fit_lp(w_l, raw_err, to_l)
    print(f"  {name:34s}: out={out_r:2d} | margin={m:11d} | phase={ch:7.3f} | fails={nf:3d} | worst_x={wx}")
    if h_base is not None and nf == 0 and out_r == 0 and (best_alg is None or ch < best_alg[1]):
        best_alg = (name, ch, h_p, b_s, d_s)

if best_alg is not None:
    nm, ch, h_p, b_s, d_s = best_alg
    section(f"2. FULL-DOMAIN (3,133,452) VERIFICATION OF ALGEBRAIC LINEAR MODEL: {nm}")
    min_sl_full = 10**18; fails_full = 0; out_full = 0; worst_x_full = 0
    for s in range(1, N + 1, 262144):
        xs_b = np.arange(s, min(s + 262144, N + 1), dtype=np.int64)
        kb, nb, qb, db, gb = next_rnd.inputx(xs_b)
        Pb = next_rnd.second(~next_rnd.tapered(gb, db, 5, 12, 5)[0], db)
        Pc = Pb ^ np.maximum(0, kb - 7)
        ub = 2 * Pc + h_p[(Pc >> 7) + 2048]
        out_full += int(np.sum((ub < -(1 << 19)) | (ub >= (1 << 19))))
        yb, _ = next_rnd.main(qb, ub)
        wb = next_rnd.observable(yb, kb)
        tab, tob = next_rnd.reference(xs_b)
        offb = exception.offset(xs_b).astype(np.uint64) << 61
        eb = ((wb.astype(np.uint64) << 28) + offb - tab).view(np.int64) + b_s + ((wb[:, None] >> np.arange(33)) & 1) @ d_s
        slb = tob - np.abs(eb)
        fails_full += int(np.sum(slb <= 0))
        if int(slb.min()) < min_sl_full:
            min_sl_full = int(slb.min())
            worst_x_full = int(xs_b[np.argmin(slb)])
    ch_full = (33.0 / 4.0) * (0.56 * math.log2((2**64) * 33.0 / (math.pi * min_sl_full)) + 5.3) + 0.25 if min_sl_full > 0 else 999.0
    print(f"  ALL 3,133,452 INPUTS: out_of_20b={out_full}, fails={fails_full}, min_slack={min_sl_full}, phase={ch_full:.4f}, worst_x={worst_x_full}")

# ============================================================================
# 3. 2-SEGMENT QUADRATIC ARITHMETIC Q_0(v) FOR BM_12 (AND BM_11)!
# ============================================================================
section("3. GATE-EFFICIENT 2-SEGMENT QUADRATIC ARITHMETIC ENCODING OF Q_0(v) FOR BM_12")
vs = np.arange(128, dtype=np.int64)
ds = 257 + 2 * vs
# Exact valid [Q12_lo, Q12_hi] for fusion36 (conservative bound |U| <= 524288, exact on v=0..127!)
# Note: for v=0, u_min=-520161, u_max=524286 so Q=127 works!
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

# Split by v6 = v >> 6 (ONLY 1 BIT!!), vl = v & 63 (6 bits), t = vl - 32 in [-32..31]!
# For seg 0 (v=0..63): Q_approx = (A0 - S0*vl + c0(t_top3)) >> sh
# For seg 1 (v=64..127): Q_approx = (A1 - S1*vl + c1(t_top3)) >> sh
# Notice: if S0 = 5 (shift 3 -> 5/8 = 1/2 + 1/8!) and S1 = 3 (shift 3 -> 3/8 = 1/4 + 1/8!):
#   Then S_seg * vl = (vl << 1)*(1 - v6) + (vl) + ... NO, EVEN SIMPLER:
#   5*vl = 4*vl + vl  (1 adder!)
#   3*vl = 2*vl + vl  (1 adder!)
#   SO WITH v6 CONTROLLING JUST ONE SHIFT (2*vl vs 4*vl!), S[v6]*vl = vl + (2*vl << (1-v6))!!
#   WAIT A SECOND!! TEST THAT!!
for seg, (s_cands) in [(0, [(3, 5), (4, 10), (4, 11), (3, 6)]), (1, [(3, 3), (4, 6), (4, 5), (2, 1)])]:
    v_seg = np.arange(seg * 64, (seg + 1) * 64)
    vl = v_seg & 63
    # Folded magnitude of t = vl - 32: top 3 bits of |t| = (vl ^ (-(vl>>5))) ... wait:
    # For vl in 0..63: sign = vl >> 5 (0 for 0..31, 1 for 32..63), mag5 = np.where(vl < 32, 31 - vl, vl - 32) in 0..31!
    mag5 = np.where(vl < 32, 31 - vl, vl - 32)
    m3 = mag5 >> 2  # 0..7 (ONLY 3 BITS: (vl[2..4] ^ ~vl[5])!!)
    for sh, sl in s_cands:
        # Try finding a monotone 8-entry quadratic offset c[m3] (in 0..63) + constant A such that
        #   Q_lo[v] <= (A - sl*vl + c[m3]) >> sh <= Q_hi[v] for all vl in 0..63!
        # For each m3 in 0..7, find feasible interval for (A + c[m3])!
        lo_m = []; hi_m = []
        ok = True
        for b3 in range(8):
            idx = np.flatnonzero(m3 == b3)
            # Need Q_lo << sh <= A + c[b3] - sl*vl <= ((Q_hi+1) << sh) - 1
            a_l = int(np.max((Q12_lo[v_seg[idx]] << sh) + sl * vl[idx]))
            a_h = int(np.min(((Q12_hi[v_seg[idx]] + 1) << sh) - 1 + sl * vl[idx]))
            if a_l > a_h: ok = False
            lo_m.append(a_l); hi_m.append(a_h)
        if ok:
            # Subtract base = lo_m[0] to see how tiny c[m3] is!!
            base = lo_m[0]
            # Shift c[m3] to be multiples of 2^k or minimal values!
            c_min = [max(0, lo_m[i] - base) for i in range(8)]
            c_max = [hi_m[i] - base for i in range(8)]
            print(f"  SEG {seg} (sh={sh}, sl={sl}): FEASIBLE!! base={base}, c[m3] intervals = {list(zip(c_min, c_max))}")
        else:
            print(f"  SEG {seg} (sh={sh}, sl={sl}): infeasible (bad m3: {[b for b in range(8) if lo_m[b]>hi_m[b]]})")

print(f"\nDone in {time.time()-t0:.1f}s")
