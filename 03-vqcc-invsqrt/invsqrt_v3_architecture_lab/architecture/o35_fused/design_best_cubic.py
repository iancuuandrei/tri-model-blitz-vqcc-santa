# SPDX-License-Identifier: Apache-2.0
"""1. Test ultra-low-AND L64 + 4-var R_tiny (+2 m5 terms) cubics on 104k hard probe!
   2. Synthesize exact minimum-AND shared XOR-AND DAGs for:
      - 4q_2and_nocap62, 4q_1and_nocap62, 4q_lin_nocap62, 4qP_2and_nocap62
      - R_64 4-var (m1..m4) 4-bit table!
   So we can compare EXACT total FIVE_T + phase_T across ALL candidates!"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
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

# ==============================================================================
# PART 1: EXACT 4-VAR (m1..m4) BOOLEAN DAG FOR R_64 (PLUS TINY m5 TERMS)!
# ==============================================================================
# Notice: on 16 bins (m1..m4), R_64(x) = 64*x*(1 - x^2) + tiny t^4 shift!
# On legal |T| <= 8128, exact target is: c34_ex(t) = 64*t^3 / (1 - t/128)!
# Wait: L64(t) = 63 - (64*z1 + 32*z2 + 16*z3 + 8*z4 + 4*z5 + 2*z6 + z7) = 64*t (within 0.5)!
# So R_target(t) = L64(t) - c34_ex(t) = sgn * (64*|t|*(1 - t^2)) - 0.5*t^4!
# Notice R_target(t) is ALMOST ODD in t (the t^4 term is -0.5 at |t|=1, tiny!).
t_g = np.arange(-8192, 8192, dtype=np.int64)
tf = (2.0 * t_g + 1.0) * (2.0 ** (6 - 27))
leg = (t_g >= -8129) & (t_g <= 8128)
c34_ex = (1 << 27) * (tf ** 3 / (1.0 - tf))
Zg = z_bits(t_g, 14)
z1 = Zg[1]; sgn = 1 - 2 * z1
m = [None] + [1 - (z1 ^ Zg[k + 1]) for k in range(1, 9)]
L64 = 63 - (64*Zg[1] + 32*Zg[2] + 16*Zg[3] + 8*Zg[4] + 4*Zg[5] + 2*Zg[6] + Zg[7])
L64e = 62 - (64*Zg[1] + 32*Zg[2] + 16*Zg[3] + 8*Zg[4] + 4*Zg[5] + 2*Zg[6])
idx4 = 8*m[1] + 4*m[2] + 2*m[3] + m[4]
idx5 = 2*idx4 + m[5]

# Fit optimal 16-entry table t4[0..15] + slope on m5 for q0 and q3!
# Specifically: R(m1..m5) = t4[idx4] + 2*(q0 & m5) - 2*(q3 & m5) - 2*(q3 & m3 & m5)
# Wait: on q3:
#   bin 12 (m3=0, m4=0): [21.00 -> 17.67] (delta -3.3 -> -2*m5!)
#   bin 13 (m3=0, m4=1): [17.67 -> 13.12] (delta -4.5 -> -2*m5!)
#   bin 14 (m3=1, m4=0): [13.12 ->  7.27] (delta -5.8 -> -3*m5 or -4*m5!)
#   bin 15 (m3=1, m4=1): [ 7.27 ->  0.00] (delta -7.3 -> -4*m5!)
# Notice on bin 15, m5=1 -> x in [0.96875, 1.0]: 64*x*(1-x^2) in [3.8, 0.0], mid = 1.9 -> round = 2!
# With t4[15] = 6 and -4*(q3 & m3 & m5) -> m5=0: 6 (exact [7.3, 3.8], mid 5.6!), m5=1: 2 (exact [3.8, 0.0], mid 1.9!)!!
# Wait: check `t4` + `2*(q0 & m5) - 2*(q3 & m5) - 2*(q3 & m3 & m5)`:
#   ONLY 3 `m5`-terms, ALL EVEN IN U (P-unit weights +1, -1, -1 -> i.e. 1 bit `(q0^q3)&m5` + 1 bit `q3&m3&m5`!!)
#   WAIT A SECOND!! Look at `2*(q0 & m5) - 2*(q3 & m5)`!!
#   q0 = ~m1 & ~m2, q3 = m1 & m2!
#   So `2*(q0 & m5) - 2*(q3 & m5) = 2 * (1 - 2*m1) * (~(m1 ^ m2) & m5)`!!
#   And `q0 & m5` and `q3 & m5` are EVEN SIMPLER if we absorb the `-2*q3` into `t4` so ALL terms are POSITIVE (`~m5` on q3!):
#   - On q0: `+2 * m5`
#   - On q3 & ~m3: `+2 * (~m5)`  (shifted `t4[12,13]` down by 2!)
#   - On q3 &  m3: `+4 * (~m5)`  (shifted `t4[14,15]` down by 4!)
#   CHECK!! On q0, q3&~m3, q3&m3:
#     `t_m5_a = (~(m1 ^ m2)) & (m5 ^ m1)`  (weight +2 in U = +1 in P! ONLY 1 AND!! Wait: on q0 (m1=0): m5; on q3 (m1=1): ~m5!!)
#     `t_m5_b = (m1 & m2 & m3 & ~m5)`       (weight +2 in U = +1 in P! On q3&m3: adds another +2*~m5 -> total +4*~m5!!)
#   **HOLD EVERYTHING!! ONLY *TWO* EXTRA BITS (`t_m5_a` AND `t_m5_b`), BOTH EVEN IN U, ONLY 2-3 ANDs!!**

q0 = (1 - m[1]) & (1 - m[2])
q3 = m[1] & m[2]
eq12 = 1 - (m[1] ^ m[2])  # q0 | q3 (ZERO ANDs!)
t_m5_a = eq12 & (m[5] ^ m[1])          # +2 in U on (q0 & m5) or (q3 & ~m5)
t_m5_b = q3 & m[3] & (1 - m[5])        # +2 in U on (q3 & m3 & ~m5)

# Optimal 16-entry t4_u2 (EVEN in U, P-units in 0..12!) and t4_u1 (1-ULP in U) by exact Chebyshev center per bin!
def fit_t4_given_m5(L_arr, m5_corr, step=2):
    t4 = np.zeros(16, dtype=np.int64)
    # Target for sgn * (t4[idx4] + m5_corr) = L_arr - c34_ex  =>  t4[idx4] ≈ sgn*(L_arr - c34_ex) - m5_corr
    rem = sgn * (L_arr - c34_ex) - m5_corr
    for b in range(16):
        mask = leg & (idx4 == b)
        lo, hi = rem[mask].min(), rem[mask].max()
        mid = 0.5 * (lo + hi)
        t4[b] = step * int(np.rint(mid / step))
    return t4

m5_c2 = 2 * t_m5_a + 2 * t_m5_b
# Also check adding 1-ULP `m5` term on q1 (bins 4..7, slope ~+2.5 -> +1*m5) & q3 (bins 12..15 -> +1*~m5)!
m5_c1 = m5_c2 + (q0 & m[5])  # optional
t4_e_u2 = fit_t4_given_m5(L64e, m5_c2, step=2)
t4_e_u1 = fit_t4_given_m5(L64e, m5_c2, step=1)
t4_f_u1 = fit_t4_given_m5(L64,  m5_c2, step=1)
t4_f_u2 = fit_t4_given_m5(L64,  m5_c2, step=2)
# Also check with 3-bit m5 correction (even cleaner: +2*t_m5_a + 2*t_m5_b + 1*(~m1&m2&m5)):
m5_c3 = 2 * t_m5_a + 2 * t_m5_b + ((1 - m[1]) & m[2] & m[5]) + (q3 & (1 - m[3]) & (1 - m[5]))
t4_f_u1_b = fit_t4_given_m5(L64, m5_c3, step=1)

# ALSO CHECK: Optimal Chebyshev 5-var table (32 bins) for L64e_u2, L64e_u1, L64_u1!
t5_e_u2 = np.zeros(32, dtype=np.int64)
t5_f_u1 = np.zeros(32, dtype=np.int64)
for b in range(32):
    mk = leg & (idx5 == b)
    rem_e = sgn[mk] * (L64e[mk] - c34_ex[mk])
    rem_f = sgn[mk] * (L64[mk] - c34_ex[mk])
    t5_e_u2[b] = 2 * int(np.rint(0.5 * (rem_e.min() + rem_e.max()) / 2.0))
    t5_f_u1[b] = int(np.rint(0.5 * (rem_f.min() + rem_f.max())))

print("=== L64 + ULTRA-COMPACT 4-VAR (+2 m5 TERMS) CUBICS ===")
cands_l64 = {
    "L64e_t4u2_m5ab": (L64e, t4_e_u2[idx4] + m5_c2),
    "L64_t4u2_m5ab":  (L64,  t4_f_u2[idx4] + m5_c2),
    "L64e_t4u1_m5ab": (L64e, t4_e_u1[idx4] + m5_c2),
    "L64_t4u1_m5ab":  (L64,  t4_f_u1[idx4] + m5_c2),
    "L64_t4u1_m5c3":  (L64,  t4_f_u1_b[idx4] + m5_c3),
    "L64e_t5u2_cheb": (L64e, t5_e_u2[idx5]),
    "L64_t5u1_cheb":  (L64,  t5_f_u1[idx5]),
}
print("  t4_e_u2 >> 1 (0..12):", (t4_e_u2 >> 1).tolist())
print("  t4_f_u2 >> 1 (0..12):", (t4_f_u2 >> 1).tolist())
for nm, (L_a, R_a) in cands_l64.items():
    c = L_a - sgn * R_a
    e = c[leg] - c34_ex[leg]
    print(f"  {nm:16s} | max={int(c[leg].max()):2d} | err34=[{e.min():+5.2f},{e.max():+5.2f}] span={np.ptp(e):4.2f} std={e.std():.3f}")

# Check exact 4-var AND count of t4_e_u2 >> 1 (4 outputs on 4 inputs m1..m4!)!
# Notice ANY 4-input function can be decomposed over the 11 nonlinear monomials of (m1,m2,m3,m4),
# OR better: over 4-input AND gates! Let's print the 4 bits of t4_e_u2 >> 1 and t4_f_u2 >> 1!
def anf4(vals):
    a = vals.copy() & 1
    for i in range(4):
        step = 1 << i
        for j in range(0, 16, 2 * step):
            a[j + step:j + 2 * step] ^= a[j:j + step]
    vn = ("m1", "m2", "m3", "m4")
    nz = np.flatnonzero(a)
    return " ^ ".join(("1" if x == 0 else "*".join(vn[k] for k in range(4) if (x >> (3-k)) & 1)) for x in nz)

print("\n  ANF of t4_e_u2 >> 1 (4-bit P-units, 4 vars m1..m4):")
t4p = t4_e_u2 >> 1
for b in (3, 2, 1, 0):
    print(f"    B{b}: {anf4((t4p >> b) & 1)}")

# Also run 104k HARD PROBE on j6_1 (L=6 h=3, L=6 h=5, L=7 h=5) for these!!
ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
p_j61 = load_front_db("j6_1")
p0 = load_front_db("p0_base")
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
p = p_j61["p"][idx].astype(np.int64)

print("\n=== 104K HARD PROBE ON [j6_1] FOR L64 + 4-VAR (+2 m5) CUBICS ===")
for L, nh_k in [(6, 3), (6, 5), (7, 5)]:
    B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
    tg = np.arange(-half_n, half_n, dtype=np.int64)
    Z = z_bits(tg, B)
    sq, _, _, _ = folded_square_partial_h(Z, B, so, nh_k, max_i=7)
    z1_l = Z[1]; sgn_l = 1 - 2 * z1_l
    ml = [None] + [1 - (z1_l ^ Z[k + 1]) for k in range(1, 9)]
    i4 = 8*ml[1] + 4*ml[2] + 2*ml[3] + ml[4]
    i5 = 2*i4 + ml[5]
    q0_l = (1 - ml[1]) & (1 - ml[2]); q3_l = ml[1] & ml[2]
    eq12_l = 1 - (ml[1] ^ ml[2])
    ta = eq12_l & (ml[5] ^ ml[1]); tb = q3_l & ml[3] & (1 - ml[5])
    mc2 = 2 * ta + 2 * tb
    mc3 = mc2 + ((1 - ml[1]) & ml[2] & ml[5]) + (q3_l & (1 - ml[3]) & (1 - ml[5]))
    L64_l = 63 - (64*Z[1] + 32*Z[2] + 16*Z[3] + 8*Z[4] + 4*Z[5] + 2*Z[6] + Z[7])
    L64e_l = 62 - (64*Z[1] + 32*Z[2] + 16*Z[3] + 8*Z[4] + 4*Z[5] + 2*Z[6])
    cs = {
        "L64e_t4u2_m5ab": L64e_l - sgn_l * (t4_e_u2[i4] + mc2),
        "L64_t4u2_m5ab":  L64_l  - sgn_l * (t4_f_u2[i4] + mc2),
        "L64e_t4u1_m5ab": L64e_l - sgn_l * (t4_e_u1[i4] + mc2),
        "L64_t4u1_m5ab":  L64_l  - sgn_l * (t4_f_u1[i4] + mc2),
        "L64_t4u1_m5c3":  L64_l  - sgn_l * (t4_f_u1_b[i4] + mc3),
        "L64e_t5u2_cheb": L64e_l - sgn_l * t5_e_u2[i5],
        "L64_t5u1_cheb":  L64_l  - sgn_l * t5_f_u1[i5],
    }
    for nm, c3 in cs.items():
        best = (-1e30, None)
        for ub in (-1, 0, 1):
            if int((sq[(520223 >> L) + half_n] + c3[(520223 >> L) + half_n] + ub) & ~1) > 8128:
                continue
            fe = ((sq + c3 + ub) & ~1)[(p >> L) + half_n]
            mf, mr, mi = eval_relaxed_lp_clean(q_p, k_p, p, fe, ref_p, tol_p, BASE_CFG["delta"])
            if mr > best[0]: best = (mr, (ub, mf, mr, mi))
        if best[1] is None: continue
        ub, mf, mr, mi = best[1]
        if mr > 0:
            print(f"  L={L} h={nh_k} {nm:15s} ub={ub:+d} | M_rel={mr:11.0f} | {mi[0]:4d}/{mi[1]:<4d} | {objective(mr):8.3f}", flush=True)
