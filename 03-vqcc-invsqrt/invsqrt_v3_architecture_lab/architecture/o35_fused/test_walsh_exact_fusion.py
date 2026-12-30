# SPDX-License-Identifier: Apache-2.0
"""TEST THE EXACT ZERO-AND WALSH-HADAMARD CUBIC DECOMPOSITION OF 64*t^3!
64*t^3 is EXACTLY degree 3 in Walsh basis s_k = (-1)^z_k -> ZERO AND gates for all terms!
Let's check exact bit-column counts, compressor AND counts, and accuracy (both p0_base AND j6_1, L=6 & L=7)!"""
import os, sys, time
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
CURVE = HERE.parent / "o35_curve"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))
sys.path.insert(0, str(CURVE))
sys.path.insert(0, str(HERE))

from short_parity import objective, N
from screen_v2 import z_bits
from verify_full_domain_taps import load_front_db, SN0, BASE_CFG
from explore_sweet_spots import folded_square_partial_h
from screen_joint_candidates import eval_relaxed_lp_clean

# 1. Compute EXACT Walsh coefficients of 64*t^3 and compare compact dyadic (power-of-2) truncations!
# Recall: t = sum_{k>=1} 2^{-k} s_k where s_k = 1 - 2*z_k (exact on midpoint grid (2T+1)/2^B!).
# Therefore:
#   64 * t^3 = sum_{j>=1} 64*(1 - 2*4^{-j})*2^{-j} * s_j
#            + 384 * sum_{1<=i<j<k} 2^{-(i+j+k)} * s_i*s_j*s_k
# Converting s = 1 - 2*z:
#   64 * t^3 = Const - 2 * [ sum_j W1[j]*z_j + sum_{i<j<k} W3[i,j,k]*(z_i^z_j^z_k) ]
# where W1[j] and W3[i,j,k] are in P-units (1 = weight 2 in U, 1/2 = weight 1 in U)!
print("=== EXACT WALSH COEFFICIENTS OF 64*t^3 (in U-units = 2 * P-units) ===")
for j in range(1, 9):
    c_u = 128.0 * (1.0 - 2.0 * (4.0 ** (-j))) * (2.0 ** (-j))
    print(f"  z[{j}]:       exact_U = {c_u:8.4f}  (P-unit = {c_u/2:7.4f})")
print("  Degree-3 terms (z_i ^ z_j ^ z_k) with exact_U >= 0.5:")
d3_terms = []
for i in range(1, 8):
    for j in range(i + 1, 8):
        for k in range(j + 1, 9):
            c_u = 768.0 * (2.0 ** (-(i + j + k)))
            if c_u >= 0.5:
                d3_terms.append((i, j, k, c_u))
                print(f"  z[{i}]^z[{j}]^z[{k}]: exact_U = {c_u:8.4f}  (P-unit = {c_u/2:7.4f})")

def eval_walsh_spec(Z, spec_u, const_shift=None):
    """Evaluate C - sum_t w_u * term_t(Z) in U-units, where each term is a tuple of Z indices."""
    acc = np.zeros_like(Z[1], dtype=np.int64)
    tot_w = 0
    for idxs, w_u in spec_u:
        bit = Z[idxs[0]].copy()
        for ii in idxs[1:]:
            bit ^= Z[ii]
        acc += int(w_u) * bit
        tot_w += int(w_u)
    if const_shift is None:
        const_shift = tot_w // 2
    return const_shift - acc

def bit_column_profile(spec_u):
    """Count how many bits sit at each U-weight 2^k (k=0..5 -> P-col k-1) and exact CSA AND count to reduce to 1 word!"""
    # Using signed-digit / positive binary weights:
    cols = {k: 0 for k in range(7)}
    for _, w_u in spec_u:
        w = abs(int(w_u))
        for k in range(7):
            if (w >> k) & 1:
                cols[k] += 1
    # Also compute exact CSA (3:2 / 2:2) AND count to reduce column heights to <= 1 per column!
    h = [cols[k] for k in range(7)]
    ands = 0
    # At col 0 (P col -1): we only need carries into col 1 (col 0 sum bit is dropped by & ~1, or combined with B/h!)
    # Count ANDs to reduce cols 0..5 to height <= 1 (exact Wallace/Dadda tree):
    hc = h[:]
    for k in range(6):
        while hc[k] >= 3:
            hc[k] -= 2
            hc[k + 1] += 1
            ands += 1
        if hc[k] == 2:
            if k == 0:
                # At col 0, 2 bits -> 1 half-adder (1 AND) produces 1 carry at col 1, drop sum bit (or keep)!
                hc[k] -= 1
                hc[k + 1] += 1
                ands += 1
            else:
                hc[k] -= 1
                hc[k + 1] += 1
                ands += 1
    return cols, ands

# Construct ultra-sparse power-of-2 Walsh specs!
# Trick: replace 28 = 32 - 4, 12 = 16 - 4, 15 = 16 - 1, 6 = 8 - 2, 3 = 4 - 1 using COMPLEMENTED bits (~bit = 1 - bit)!!
# WAIT A SECOND!! CHECK THAT!!
#   -28*z2 = -32*z2 + 4*z2 = -32*z2 + 4 - 4*(~z2) -> ONLY TWO BITS (32 and 4) instead of THREE (16+8+4)!!
#   -15*z3 = -16*z3 + 1*z3 = -16*z3 + 1 - 1*(~z3) -> ONLY TWO BITS (16 and 1) instead of FOUR (8+4+2+1)!!
#   -12*p123 = -16*p123 + 4 - 4*(~p123) -> ONLY TWO BITS (16 and 4)!!
#   -6*p124 = -8*p124 + 2 - 2*(~p124) -> ONLY TWO BITS (8 and 2)!!
#   -3*p125 = -4*p125 + 1 - 1*(~p125) -> ONLY TWO BITS (4 and 1)!!
#   -3*p134 = -4*p134 + 1 - 1*(~p134) -> ONLY TWO BITS (4 and 1)!!
# EVEN BETTER: WHAT IF WE ROUND EVERY COEFFICIENT TO A **SINGLE POWER OF 2** (OR 2 POWERS OF 2)!!

specs = {
    # Exact rounded-to-int Walsh (20 terms):
    "W_exact20": [
        ((1,), 32), ((2,), 28), ((3,), 16), ((4,), 8), ((5,), 4), ((6,), 2), ((7,), 1),
        ((1,2,3), 12), ((1,2,4), 6), ((1,2,5), 3), ((1,3,4), 3),
        ((1,2,6), 2), ((1,3,5), 2), ((2,3,4), 1),
        ((1,2,7), 1), ((1,3,6), 1), ((1,4,5), 1), ((2,3,5), 1),
    ],
    # Ultra-clean NAF-friendly (every coeff is power of 2 or 3*2^k!) - ONLY 14 terms!
    "W_clean14": [
        ((1,), 32), ((2,), 28), ((3,), 16), ((4,), 8), ((5,), 4), ((6,), 2), ((7,), 1),
        ((1,2,3), 12), ((1,2,4), 6), ((1,2,5), 3), ((1,3,4), 3),
        ((1,2,6), 2), ((1,3,5), 2), ((2,3,4), 2),
    ],
    # EVEN-IN-U ONLY (ALL coeffs EVEN -> ZERO col 0 bits!! ONLY 11 terms!!):
    "W_even11": [
        ((1,), 32), ((2,), 28), ((3,), 16), ((4,), 8), ((5,), 4), ((6,), 2),
        ((1,2,3), 12), ((1,2,4), 6), ((1,2,5), 4), ((1,3,4), 4),
        ((1,2,6), 2), ((1,3,5), 2), ((2,3,4), 2),
    ],
    # PURE POWER-OF-2 EVEN-IN-U (replace 28->28, 12->12, 6->6, 3->4/2):
    "W_even_p2_10": [
        ((1,), 32), ((2,), 28), ((3,), 16), ((4,), 8), ((5,), 4), ((6,), 2),
        ((1,2,3), 12), ((1,2,4), 6), ((1,2,5), 4), ((1,3,4), 4),
        ((1,2,6), 2), ((1,3,5), 2),
    ],
    # PURE 12-term rounded with NAF:
    "W_exact16_even": [
        ((1,), 32), ((2,), 28), ((3,), 16), ((4,), 8), ((5,), 4), ((6,), 2),
        ((1,2,3), 12), ((1,2,4), 6), ((1,2,5), 4), ((1,3,4), 2),
        ((1,2,6), 2), ((1,3,5), 2), ((2,3,4), 2),
    ],
    # Super-sparse 9-term EVEN-IN-U (ONLY 3 degree-3 terms!!):
    "W_sparse9": [
        ((1,), 32), ((2,), 28), ((3,), 16), ((4,), 8), ((5,), 4), ((6,), 2),
        ((1,2,3), 12), ((1,2,4), 8), ((1,2,5), 4), ((1,3,4), 4),
    ],
    # Ultra-accurate 1-bit NAF exact (with -1 on z3, +1 on small terms):
    "W_exact_all22": [
        ((1,), 32), ((2,), 28), ((3,), 15), ((4,), 8), ((5,), 4), ((6,), 2), ((7,), 1),
        ((1,2,3), 12), ((1,2,4), 6), ((1,2,5), 3), ((1,3,4), 3),
        ((1,2,6), 2), ((1,3,5), 2), ((2,3,4), 2),
        ((1,2,7), 1), ((1,3,6), 1), ((1,4,5), 1), ((2,3,5), 1),
    ],
}

# Check accuracy on legal |T| <= 8128!
t_g = np.arange(-8192, 8192, dtype=np.int64)
tf = (2.0 * t_g + 1.0) * (2.0 ** (6 - 27))
leg = (t_g >= -8129) & (t_g <= 8128)
c34_ex = (1 << 27) * (tf ** 3 / (1.0 - tf))
c3_ex = (1 << 27) * (tf ** 3)
Zg = z_bits(t_g, 14)

print("\n=== ZERO-AND WALSH CUBICS: ACCURACY & EXACT CSA COMPRESSOR COST ===")
for name, sp in specs.items():
    c = eval_walsh_spec(Zg, sp)
    e3 = c[leg] - c3_ex[leg]
    e34 = c[leg] - c34_ex[leg]
    cols, ands = bit_column_profile(sp)
    print(f"  {name:16s} | max={int(c[leg].max()):2d} | err3=[{e3.min():+5.2f},{e3.max():+5.2f}] span3={np.ptp(e3):4.2f} | "
          f"err34=[{e34.min():+5.2f},{e34.max():+5.2f}] span34={np.ptp(e34):4.2f} | cols={list(cols.values())[:6]} | CSA_ANDs={ands}")

# WAIT A SECOND!! CHECK NAF (signed-bit using ~bit) BIT COUNTS TOO!!
# With NAF: 28 = 32 - 4 (2 bits instead of 3), 12 = 16 - 4 (2 bits), 6 = 8 - 2 (2 bits), 15 = 16 - 1 (2 bits), 3 = 4 - 1 (2 bits)!
def naf_profile(spec_u):
    cols = {k: 0 for k in range(7)}
    for _, w_u in spec_u:
        w = int(w_u)
        # Convert w to NAF:
        k = 0
        while w > 0:
            if w & 1:
                d = 2 - (w & 3)  # +1 or -1
                cols[k] += 1
                w = (w - d) >> 1
            else:
                w >>= 1
            k += 1
    hc = [cols[k] for k in range(7)]
    ands = 0
    for k in range(6):
        while hc[k] >= 3:
            hc[k] -= 2; hc[k + 1] += 1; ands += 1
        if hc[k] == 2:
            hc[k] -= 1; hc[k + 1] += 1; ands += 1
    return cols, ands

print("\n=== SAME WALSH CUBICS WITH NAF (~bit) ENCODING ===")
for name, sp in specs.items():
    cols, ands = naf_profile(sp)
    print(f"  {name:16s} | NAF cols(wt 1,2,4,8,16,32)={list(cols.values())[:6]} | NAF CSA_ANDs={ands}")

# ALSO TEST ON 104K HARD PROBE (p0_base AND j6_1, L=6 nh=6,5,3 AND L=7 nh=5)!
ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
p0 = load_front_db("p0_base"); p_j61 = load_front_db("j6_1")
p_all = p0["p"].astype(np.int64); q_all = p0["q"].astype(np.int64); k_all = p0["k"].astype(np.int64)
xs_all = np.arange(1, N + 1, dtype=np.int64)
n_all = np.empty(N, dtype=np.int64); n_all[3:] = xs_all[3:] << (2 * k_all[3:])
for i in range(3): n_all[i] = SN0[i]
c_all = (2 * q_all + 1) * 8.0; t_all = (c_all - np.sqrt(n_all.astype(np.float64))) / c_all
dp2_all = 2.0 * (p_all - (1 << 26) * t_all)
idx = np.unique(np.concatenate([
    np.arange(0, 2048, dtype=np.int64),
    np.argpartition(dp2_all, 15000)[:15000],
    np.argpartition(-dp2_all, 15000)[:15000],
    np.argpartition(-np.abs(p_all), 15000)[:15000],
    np.arange(0, N, 53, dtype=np.int64),
]))
q_p = q_all[idx]; k_p = k_all[idx]; ref_p = ref["ref"][idx]; tol_p = ref["tol"][idx]

for fmode, db in [("p0_base", p0), ("j6_1", p_j61)]:
    p = db["p"][idx].astype(np.int64)
    print(f"\n=== ZERO-AND WALSH CUBICS ON 104K HARD PROBE [{fmode}] ===")
    for L, nh_k in ([(6, 6), (6, 5)] if fmode == "p0_base" else [(6, 3), (6, 5), (7, 5)]):
        B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
        tg = np.arange(-half_n, half_n, dtype=np.int64)
        Z = z_bits(tg, B)
        sq, _, _, _ = folded_square_partial_h(Z, B, so, nh_k, max_i=7)
        for name, sp in specs.items():
            c3 = eval_walsh_spec(Z, sp)
            # Check NO-CAP vs cap60!
            for cap_lbl, cap_v in [("nocap", 999), ("cap60", 60)]:
                if cap_lbl == "cap60" and int(c3.max()) <= 60:
                    continue
                c3c = np.minimum(c3, cap_v)
                best = (-1e30, None)
                for ub in ([-1, 0, 1] if fmode == "j6_1" else [0, 1]):
                    # Check U_max <= 2^20 - 2 at T_top = 520223 >> L:
                    if int((sq[(520223 >> L) + half_n] + c3c[(520223 >> L) + half_n] + ub) & ~1) > 8128:
                        continue
                    fe = ((sq + c3c + ub) & ~1)[(p >> L) + half_n]
                    mf, mr, mi = eval_relaxed_lp_clean(q_p, k_p, p, fe, ref_p, tol_p, BASE_CFG["delta"])
                    if mr > best[0]: best = (mr, (ub, mf, mr, mi))
                if best[1] is None:
                    continue
                ub, mf, mr, mi = best[1]
                ph = f"{objective(mr):8.3f}" if mr > 0 else "    FAIL"
                if mr > 0:
                    print(f"  L={L} h={nh_k} {name:14s} {cap_lbl:5s} ub={ub:+d} | M_rel={mr:11.0f} | {mi[0]:4d}/{mi[1]:<4d} | {ph}", flush=True)
