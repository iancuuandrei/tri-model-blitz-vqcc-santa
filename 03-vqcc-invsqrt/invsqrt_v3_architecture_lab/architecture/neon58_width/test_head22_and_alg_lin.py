import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys, json, time
from pathlib import Path
import numpy as np

t0 = time.time()
HERE = Path(__file__).resolve().parent
F36 = HERE / "fusion36_copy"
ROOT = HERE.parent.parent
sys.path.insert(0, str(F36))
sys.path.insert(0, str(F36 / "vendor"))

import core, oracle, angles, idle, numeric, folded, router, exception
from vendor import imodel as M

def section(title):
    print(f"\n{'='*76}\n[{time.time()-t0:5.1f}s] {title}\n{'='*76}", flush=True)

N = 3133452
h_cor = folded.correction()

# ============================================================================
# TEST A: DIRECT 22-BIT (reg[0..21]) AND 21-BIT (reg[0..20]) BM_HEAD SIGN MAPS
# Across ALL 3,133,452 inputs of fusion36!
# ============================================================================
section("TEST A: DIRECT 22-BIT & 21-BIT NON-RESTORING BM_HEAD (ALL 3,133,452 INPUTS)")
# Trace R_t starting at R_16 = 2^27 + u_adj - 3*d*2^17 (from fusion36/head.py:init!)
# At step t = 16, 15, 14, 13, 12, 11:
#   s_t = (R_t >= 0)  [note: this is the quotient digit at position t!]
#   R_{t-1} = R_t - (2*s_t - 1) * (d << t)
# Check whether s_t is uniquely determined by:
#   (1) (v[0..6], (R_t >> 21) & 1)             [22-bit wire reg[21] only!]
#   (2) (v[0..6], (R_t >> 20) & 3)             [22-bit wires reg[20..21]]
#   (3) (v[0..6], (R_t >> 19) & 7)             [22-bit wires reg[19..21]]
#   (4) (v[0..6], (R_t >> 20) & 1)             [21-bit wire reg[20] only!]
#   (5) (v[0..6], (R_t >> 19) & 3)             [21-bit wires reg[19..20]]
#   AND ALSO check REVERSE direction (given R_{t-1} mod 2^22 or mod 2^21, can we determine s_t?!):
#   Notice in reverse, before undoing row t, reg holds R_{t-1} (NOT R_t)!
#   WAIT A SECOND! In reduced.py:
#     Going forward, frame_t computes s_t from (v, reg_before_t)!
#     Going reverse, SPEC[t] computes s_t (actually s_t ^ s_{t+1}) from (v, reg_after_t = R_{t-1})!
#   So we MUST check BOTH:
#     FWD: (v, R_t[top])   -> s_t  (and s_t ^ s_{t+1}!)
#     REV: (v, R_{t-1}[top]) -> s_t (and s_t ^ s_{t+1}!)

ts_check = [16, 15, 14, 13, 12, 11]
# Maps: maps[(mode, t, nb_top)] = dict(key -> set of target bits)
# mode in ("fwd22", "rev22", "fwd21", "rev21", "fwd22_dx", "rev22_dx")
maps = {}
for t in ts_check:
    for mode in ("fwd22_1b", "fwd22_2b", "rev22_1b", "rev22_2b", "rev22_3b",
                 "fwd21_1b", "fwd21_2b", "rev21_1b", "rev21_2b", "rev21_3b"):
        maps[(mode, t)] = {}

# Also check if R_12 fits in 22 bits and R_11 fits in 21 bits!
max_abs_R = {t: 0 for t in [16, 15, 14, 13, 12, 11, 10]}

def update_map(mp, key_arr, val_arr):
    pairs = np.unique((key_arr << 1) | val_arr)
    for pr in pairs:
        k_i = int(pr >> 1)
        v_i = int(pr & 1)
        if k_i in mp:
            mp[k_i] |= (1 << v_i)
        else:
            mp[k_i] = (1 << v_i)

for s in range(1, N + 1, 262144):
    xs = np.arange(s, min(s + 262144, N + 1), dtype=np.int64)
    k, q, P, _, _ = exception.adjust_pre_div2(xs)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    u_adj = u ^ idle.folded_bit(q, u, k)
    v = q - 128
    d = 2 * q + 1
    rem = (1 << 27) + u_adj - 3 * d * (1 << 17)
    max_abs_R[16] = max(max_abs_R[16], int(np.max(np.abs(rem))))
    for t in ts_check:
        st = (rem >= 0).astype(np.int64)
        rem_next = rem - (2 * st - 1) * (d << t)
        max_abs_R[t - 1] = max(max_abs_R[t - 1], int(np.max(np.abs(rem_next))))
        # FWD keys from rem
        update_map(maps[("fwd22_1b", t)], (v << 1) | ((rem >> 21) & 1), st)
        update_map(maps[("fwd22_2b", t)], (v << 2) | ((rem >> 20) & 3), st)
        update_map(maps[("fwd21_1b", t)], (v << 1) | ((rem >> 20) & 1), st)
        update_map(maps[("fwd21_2b", t)], (v << 2) | ((rem >> 19) & 3), st)
        # REV keys from rem_next
        update_map(maps[("rev22_1b", t)], (v << 1) | ((rem_next >> 21) & 1), st)
        update_map(maps[("rev22_2b", t)], (v << 2) | ((rem_next >> 20) & 3), st)
        update_map(maps[("rev22_3b", t)], (v << 3) | ((rem_next >> 19) & 7), st)
        update_map(maps[("rev21_1b", t)], (v << 1) | ((rem_next >> 20) & 1), st)
        update_map(maps[("rev21_2b", t)], (v << 2) | ((rem_next >> 19) & 3), st)
        update_map(maps[("rev21_3b", t)], (v << 3) | ((rem_next >> 18) & 7), st)
        rem = rem_next

print("Max |R_t| after each step (signed capacity: 22b=2,097,152, 21b=1,048,576):")
for t in [16, 15, 14, 13, 12, 11, 10]:
    print(f"  after t={t+1:2d} -> R_{t:2d}: max|R| = {max_abs_R[t]:10d}  (bits needed = {max_abs_R[t].bit_length()+1})")

print("\nSign determinism (conflicts / care_states) on ALL 3,133,452 inputs:")
print(f"{'t':>3s} | {'fwd22_1b':>11s} | {'rev22_1b':>11s} | {'rev22_2b':>11s} | {'fwd21_1b':>11s} | {'rev21_1b':>11s} | {'rev21_2b':>11s} | {'rev21_3b':>11s}")
print("-" * 96)
for t in ts_check:
    cols_s = []
    for mode in ("fwd22_1b", "rev22_1b", "rev22_2b", "fwd21_1b", "rev21_1b", "rev21_2b", "rev21_3b"):
        mp = maps[(mode, t)]
        conf = sum(1 for val in mp.values() if val == 3)
        cols_s.append(f"{conf:3d}/{len(mp):4d}")
    print(f"{t:3d} | " + " | ".join(f"{s:>11s}" for s in cols_s))

# For every conflict-free 22-bit map, find MINIMAL v support (how many bits of v are needed!) and exact GF(2) degree!
print("\nMinimal support & GF(2) degree for conflict-free 22-bit FWD and REV maps:")
def analyze_bool_map(mp, n_r_bits):
    # key = (v << n_r_bits) | r_bits
    if any(val == 3 for val in mp.values()):
        return None
    # Check minimal v[k_lo..6] support
    for k_lo in range(6, -1, -1):
        sub = {}
        ok = True
        for kk, vv in mp.items():
            v_i = kk >> n_r_bits
            r_i = kk & ((1 << n_r_bits) - 1)
            sk = ((v_i >> k_lo) << n_r_bits) | r_i
            bit = 1 if vv == 2 else 0
            if sk in sub and sub[sk] != bit:
                ok = False; break
            sub[sk] = bit
        if ok:
            n_in = (7 - k_lo) + n_r_bits
            # Find minimum GF(2) degree on care set sub!
            xs_k = np.array(sorted(sub.keys()), dtype=np.int64)
            ys_k = np.array([sub[int(x)] for x in xs_k], dtype=np.uint8)
            def pack(a): return int.from_bytes(np.packbits(a, bitorder='little'), 'little')
            z_pk = pack(ys_k)
            min_deg = None
            basis = {}
            for deg in range(n_in + 1):
                for m in range(1 << n_in):
                    if bin(m).count("1") != deg: continue
                    col = ((xs_k & m) == m).astype(np.uint8)
                    w = pack(col)
                    while w:
                        p = w.bit_length() - 1
                        if p not in basis:
                            basis[p] = w; break
                        w ^= basis[p]
                # Check if z_pk is in span(basis)
                rem_z = z_pk
                while rem_z:
                    p = rem_z.bit_length() - 1
                    if p not in basis: break
                    rem_z ^= basis[p]
                if rem_z == 0:
                    min_deg = deg
                    break
            return dict(v_lo=k_lo, n_v=7-k_lo, n_r=n_r_bits, n_in=n_in, care=len(sub), ones=int(ys_k.sum()), min_deg=min_deg)
    return None

for t in ts_check:
    for mode, nr in [("fwd22_1b", 1), ("rev22_1b", 1), ("rev22_2b", 2), ("fwd21_1b", 1), ("rev21_1b", 1), ("rev21_2b", 2)]:
        res = analyze_bool_map(maps[(mode, t)], nr)
        if res is not None:
            print(f"  t={t:2d} {mode:9s}: v[{res['v_lo']}..6]+r({nr}b) = {res['n_in']} vars, care={res['care']:3d}, ones={res['ones']:3d}, min_GF2_deg={res['min_deg']}")

# ============================================================================
# TEST B: LINEAR DIV1+DIV2 + FAMILY-C ALGEBRAIC 7-ROW FOLDED CORRECTION (NO W12!)
# ============================================================================
section("TEST B: LINEAR DIV1+DIV2 + ALGEBRAIC FOLDED (3/2 P^2 + 5/4 P^3) PRECISION TEST")
# Import exact linear divider math from architecture/next/rounding.py (read-only!)
NEXT_DIR = ROOT / "architecture" / "next"
NEWLIN_DIR = ROOT / "architecture" / "new_linear"
sys.path.insert(0, str(NEXT_DIR))
sys.path.insert(0, str(NEWLIN_DIR))
import rounding as next_rnd

# Build algebraic h_lin(t) = w_f36(t) + w_half(t) + cub_lin(t) + shift, parity forced!
t_arr = np.arange(-2048, 2048, dtype=np.int64)
def z_fn(i):
    return (t_arr < 0).astype(np.int64) if i == 1 else (~t_arr >> (12 - i)) & 1

w_f36 = np.full(4096, 2048, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 13:
            w_f36 -= (z_fn(i) ^ z_fn(j)) << (13 - i - j)

w_half = np.full(4096, 1024, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 12:
            w_half -= (z_fn(i) ^ z_fn(j)) << (12 - i - j)

# 3-bit magnitude cubic (ONLY 3 folded bits A, B, D -> same 4 ANDs as fusion36 last_word!!)
# Wait: check BOTH 3-bit (clock=3) and 4-bit (clock=4) cubic!
u4 = sum((1 - 2 * z_fn(j)) * 2.0 ** (18 - j) for j in range(1, 5))
cub4 = np.rint(1.25 * (u4 ** 3) / float(1 << 50)).astype(np.int64)
# Check exact error on a representative 40k sample using next's linear divider + refit LP!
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

from scipy.optimize import linprog
# Standard cyclic router (without fusion36's extra k=9 bit11 toggle)

# Let's test standard cyclic router (without fusion36's extra k=9 bit11 toggle)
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

for name, h_base in [
    ("7-row (w13+w12) + cub4, shift=-4", w_f36 + w_half + cub4 - 4),
    ("7-row (w13+w12) + cub4, shift=-5", w_f36 + w_half + cub4 - 5),
    ("7-row (w13+w12) + cub4, shift=-6", w_f36 + w_half + cub4 - 6),
    ("6-row (w13+w11) + cub4, shift=-5", w_f36 + (w_half - (w_half & 1)) + cub4 - 5),
]:
    h_p = h_base.copy()
    h_p ^= (h_p ^ t_arr) & 1
    u_l = 2 * P_code + h_p[(P_code >> 7) + 2048]
    # Check U range!
    in_rng = (u_l >= -(1 << 19)) & (u_l < (1 << 19))
    y_l, _ = numeric.main(q_l + 128, u_l)
    w_l = cyclic_obs(y_l, k_l)
    raw_err = ((w_l.astype(np.uint64) << 28) + off_l - ta_l).view(np.int64)
    # Solve LP for max margin over 33 deltas + bias (on top 2500 tightest points + iterative cutting plane!)
    # Variables: [margin, bias, d_0..d_32] (35 vars)
    bits_33 = ((w_l[:, None] >> np.arange(33)) & 1).astype(np.float64)
    # Start with 500 worst + 500 random
    idx_act = np.unique(np.concatenate([np.argsort(to_l - np.abs(raw_err))[:600], np.arange(0, len(xs_s), 50)]))
    for it in range(5):
        n_a = len(idx_act)
        B_a = bits_33[idx_act]
        r_a = raw_err[idx_act].astype(np.float64)
        t_a = to_l[idx_act].astype(np.float64)
        #  margin + bias + B*d <=  t_a - r_a
        #  margin - bias - B*d <=  t_a + r_a
        A_ub = np.vstack([
            np.hstack([np.ones((n_a, 1)),  np.ones((n_a, 1)),  B_a]),
            np.hstack([np.ones((n_a, 1)), -np.ones((n_a, 1)), -B_a]),
        ])
        b_ub = np.concatenate([t_a - r_a, t_a + r_a])
        c_obj = np.zeros(35); c_obj[0] = -1.0
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * 35, method="highs")
        if not res.success:
            break
        sol = res.x
        bias_s = int(round(sol[1]))
        delt_s = np.rint(sol[2:]).astype(np.int64)
        err_all = raw_err + bias_s + ((w_l[:, None] >> np.arange(33)) & 1) @ delt_s
        sl_all = to_l - np.abs(err_all)
        worst_idx = np.argsort(sl_all)[:200]
        new_idx = np.unique(np.concatenate([idx_act, worst_idx]))
        if len(new_idx) == len(idx_act):
            break
        idx_act = new_idx
    min_sl = int(sl_all.min())
    n_fail = int(np.sum(sl_all <= 0))
    # Approximate phase equivalent cost of 33 rotations at margin min_sl:
    # Each rotation costs ~7.23 equiv at 38.67M margin; formula: sum_j (log2(pi/eps)...) wait let's print margin!
    print(f"  {name:36s}: in_20b={int(np.sum(~in_rng)):3d} out | min_slack={min_sl:12d} (f36=38.67M), fails={n_fail:4d}, worst_x={int(xs_s[np.argmin(sl_all)])}")

print(f"\nDone in {time.time()-t0:.1f}s")
