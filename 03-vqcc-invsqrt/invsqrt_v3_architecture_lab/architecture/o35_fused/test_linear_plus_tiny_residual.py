# SPDX-License-Identifier: Apache-2.0
"""TEST THE LINEAR-PLUS-TINY-RESIDUAL BREAKTHROUGH!
64*t^3 = L_zero_and(Z) + R_tiny(m1..m5)!!
1) L_64 = 64*t = 63 - (64*z1 + 32*z2 + 16*z3 + 8*z4 + 4*z5 + 2*z6 + z7) -> ONE ZERO-AND WORD (T[7..13])!
   Residual R_64 = 64*t^3 - 64*t = -64*t*(1 - t^2) in [-24.6, +24.6] U ([-12, +12] P = 4 BITS!!),
   AND vanishes at BOTH t=0 AND t=1!!
2) L_walsh = 45 - (32*z1 + 28*z2 + 16*z3 + 8*z4 + 4*z5 + 2*z6) -> ZERO ANDs!
   Residual R_w in [-17, +17] U ([-8, +8] P = 4 BITS!!)!
Let's check accuracy, exact AND count of R_tiny, AND 104k hard probe on j6_1 (L=6 h=3, L=7 h=5) AND p0_base!!"""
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

# Analyze R_64(t) = 64*t^3 - 64*t on 5-bit magnitude m1..m5 (32 values of |t| in [0, 1))!
# Notice R_64(t) = -sgn * 64*|t|*(1 - |t|^2), where mag_R(x) = 64*x*(1 - x^2) in [0, 24.63] (U units) = [0, 12.3] (P units)!
xs32 = (np.arange(32) + 0.5) / 32.0
xs16 = (np.arange(16) + 0.5) / 16.0
r64_32 = 64.0 * xs32 * (1.0 - xs32 ** 2)
r64_16 = 64.0 * xs16 * (1.0 - xs16 ** 2)
print("=== R_64(x) = 64*x*(1 - x^2) ON 16 BINS (m1..m4 ONLY — 4 VARIABLES!!) ===")
for i in range(16):
    # Exact range across bin [i/16, (i+1)/16]:
    x0, x1 = i / 16.0, (i + 1) / 16.0
    v0, v1 = 64 * x0 * (1 - x0**2), 64 * x1 * (1 - x1**2)
    vm = 64 * ((x0+x1)/2) * (1 - ((x0+x1)/2)**2)
    print(f"  m1..4={i:04b} ({i:2d}): [{min(v0,v1):5.2f}, {max(v0,v1):5.2f}] mid={vm:5.2f} -> round={round(vm):2d} (even={2*round(vm/2):2d})")

# Check max error if R_64 ONLY depends on 4 bits (m1..m4) vs 5 bits (m1..m5)!!
t_g = np.arange(-8192, 8192, dtype=np.int64)
tf = (2.0 * t_g + 1.0) * (2.0 ** (6 - 27))
leg = (t_g >= -8129) & (t_g <= 8128)
c34_ex = (1 << 27) * (tf ** 3 / (1.0 - tf))
Zg = z_bits(t_g, 14)
z1 = Zg[1]; sgn = 1 - 2 * z1
m = [None] + [1 - (z1 ^ Zg[k + 1]) for k in range(1, 9)]
L64 = 63 - (64*Zg[1] + 32*Zg[2] + 16*Zg[3] + 8*Zg[4] + 4*Zg[5] + 2*Zg[6] + Zg[7])
# Also L64_even (ONLY 6 bits z1..z6, ZERO z7!!):
L64e = 62 - (64*Zg[1] + 32*Zg[2] + 16*Zg[3] + 8*Zg[4] + 4*Zg[5] + 2*Zg[6])
# Wait: at t = +1 (z1..z6 = 0): L64e = +62 -> ZERO CAP NEEDED AT ub = -1!!

# Check exact 4-var R_64 (16 entries -> 5 bits b4..b0, OR EVEN-IN-U 4 bits B3..B0 = [0..12]!!):
idx4 = 8*m[1] + 4*m[2] + 2*m[3] + m[4]
idx5 = 2*idx4 + m[5]

# Optimal midpoint values on 16 bins (m1..m4) and 32 bins (m1..m5):
tab4_u1 = np.rint(r64_16).astype(np.int64)
tab4_u2 = 2 * np.rint(r64_16 / 2.0).astype(np.int64)  # EVEN IN U!! ONLY 4 BITS (0..12 in P-units)!!
tab5_u1 = np.rint(r64_32).astype(np.int64)
tab5_u2 = 2 * np.rint(r64_32 / 2.0).astype(np.int64)  # EVEN IN U!! ONLY 4 BITS (0..12 in P-units)!!
# Also check exact 4-bit (0..12) table WITH 1-bit linear m5 slope? Wait: first check pure 4-var and 5-var!
# Also check R_64 + small quartic/edge fix (at idx4=15, t=0.968..1.0: L64e = 60..62, exact c34 = 58..63 -> R_64 = 2..0!)

# ALSO CHECK: L_32 = 32*t (5-bit ZERO-AND word [z6,z5,z4,z3,z2] + 16*z1) -> R_32 = 64*t^3 - 32*t in [-8, +32]!
# AND L_48 = 48*t!
# Wait: L64e ONLY needs ONE 6-bit ZERO-AND word [z6, z5, z4, z3, z2, z1] (ZERO CNOTs, ZERO ANDs)!!
print("\n=== ACCURACY OF L_64(ZERO-AND) - sgn * R_tiny(m1..m4 or m1..m5) ===")
cands = {
    "L64e_R4_u2": L64e - sgn * tab4_u2[idx4],  # EVEN IN U (ONLY 4 BITS B3..B0, 4 VARS m1..m4!!)
    "L64e_R4_u1": L64e - sgn * tab4_u1[idx4],  # 5 BITS, 4 VARS m1..m4!!
    "L64_R4_u1":  L64  - sgn * tab4_u1[idx4],  # 5 BITS, 4 VARS m1..m4!
    "L64e_R5_u2": L64e - sgn * tab5_u2[idx5],  # EVEN IN U (ONLY 4 BITS B3..B0, 5 VARS m1..m5!!)
    "L64e_R5_u1": L64e - sgn * tab5_u1[idx5],  # 5 BITS, 5 VARS m1..m5!
    "L64_R5_u1":  L64  - sgn * tab5_u1[idx5],
}
# Check ALSO: R_64 with ONLY 4-var m1..m4 PLUS a 1-bit m5 correction on the steep bins (m1=1, m2=1 -> slope is -4/bin)!
# On m1=1, m2=1 (bins 12..15): R_64 drops from 21 to 0 (-5.2 per 1/16 bin -> -2.6 per m5 bit!!)!
# So adding `-2 * (m1 & m2 & m5)` (wait: OR `+2 * (~m5)` on q3!) cuts 4-var error IN HALF for 1 AND!!
tab4_q3m5 = tab4_u2.copy()
# Re-center bins 12..15 for -2*(2*m5 - 1) = +2 - 4*m5 (Wait: -2*m5 + 1 -> +2 when m5=0, -2 when m5=1!):
r64_q3m5 = np.where((idx4 >= 12), tab4_u2[idx4] + 2 - 4*m[5], tab4_u2[idx4])
# Wait: on bins 0..3 (m1=0, m2=0), R_64 rises from 0 to 15 (+4 per bin -> +2 per m5 bit!)!
# So on q0 (m1=0, m2=0): `-2 + 4*m5` (i.e. +2 when m5=1, -2 when m5=0)!
# Notice q0 (`~m1 & ~m2`) and q3 (`m1 & m2`) are BOTH `m1 == m2`!!
# **WHOA!! `~(m1 ^ m2)` IS A ZERO-AND WIRE!!**
# ON `m1 == m2` (`q=0` AND `q=3`), slope has magnitude `4*m5` with sign `(1 - 2*m1)`!!
# CHECK THAT!!
#   - q=0 (`m1=0, m2=0`): slope = +64*(1 - 0) = +64 -> per 1/32 step = +2 -> +2*(2*m5 - 1) = -2 + 4*m5? No, +1 per half-bin = +2*m5!
#   - q=3 (`m1=1, m2=1`): slope = 64*(1 - 3*(7/8)^2) = -83 -> per 1/32 step = -2.6 -> -2*(2*m5 - 1) = +2 - 4*m5!
# Let's check exact optimal 4-var + `~(m1^m2) & m5`!
r64_4_plus_m5 = np.where(m[1] == m[2],
                         np.where(m[1] == 0, 2 * np.rint((r64_16[idx4] - 1.0 + 2.0*m[5])/2.0),
                                             2 * np.rint((r64_16[idx4] + 1.5 - 3.0*m[5])/2.0)),
                         tab4_u2[idx4]).astype(np.int64)
# Even cleaner: exact 1-line `tab4_base[idx4] + 2*(q0 & m5) - 2*(q3 & m5)`!
t4b = np.array([0, 4, 8, 12,  16, 18, 22, 24,  24, 24, 24, 22,  22, 18, 12, 6], dtype=np.int64)
r64_clean = t4b[idx4] + 2 * ((1 - m[1]) & (1 - m[2]) & m[5]) - 4 * (m[1] & m[2] & m[5])
cands["L64e_R4_clean_m5"] = L64e - sgn * r64_clean

for nm, c in cands.items():
    e = c[leg] - c34_ex[leg]
    print(f"  {nm:18s} | max={int(c[leg].max()):2d} | err34=[{e.min():+5.2f},{e.max():+5.2f}] span={np.ptp(e):4.2f} std={e.std():.3f}")

# Print ANF of ALL 4 BITS of tab4_u2 >> 1 (values in 0..12, ONLY 4 VARIABLES m1..m4!!)!
print("\n=== 4-VAR (m1..m4) 4-BIT TABLE FOR R_64 (B3..B0 in P-units, 0..12!) ===")
t4p = tab4_u2 >> 1
print("  t4p (0..12) =", t4p.tolist())
def anf4(vals):
    a = vals.copy() & 1
    for i in range(4):
        step = 1 << i
        for j in range(0, 16, 2 * step):
            a[j + step:j + 2 * step] ^= a[j:j + step]
    vn = ("m1", "m2", "m3", "m4")
    nz = np.flatnonzero(a)
    return " ^ ".join(("1" if x == 0 else "*".join(vn[k] for k in range(4) if (x >> (3-k)) & 1)) for x in nz)
for b in (3, 2, 1, 0):
    print(f"  B{b} (wt {1<<b} in P): {anf4((t4p >> b) & 1)}")

# Also check 104k HARD PROBE on p0_base AND j6_1!!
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
    print(f"\n=== L64 + TINY 4-BIT RESIDUAL ON 104K HARD PROBE [{fmode}] ===")
    for L, nh_k in ([(6, 6), (6, 5)] if fmode == "p0_base" else [(6, 3), (6, 5), (7, 5)]):
        B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
        tg = np.arange(-half_n, half_n, dtype=np.int64)
        Z = z_bits(tg, B)
        sq, _, _, _ = folded_square_partial_h(Z, B, so, nh_k, max_i=7)
        z1_l = Z[1]; sgn_l = 1 - 2 * z1_l
        ml = [None] + [1 - (z1_l ^ Z[k + 1]) for k in range(1, 9)]
        i4 = 8*ml[1] + 4*ml[2] + 2*ml[3] + ml[4]
        i5 = 2*i4 + ml[5]
        L64_l = 63 - (64*Z[1] + 32*Z[2] + 16*Z[3] + 8*Z[4] + 4*Z[5] + 2*Z[6] + Z[7])
        L64e_l = 62 - (64*Z[1] + 32*Z[2] + 16*Z[3] + 8*Z[4] + 4*Z[5] + 2*Z[6])
        cs = {
            "L64e_R4_u2": L64e_l - sgn_l * tab4_u2[i4],
            "L64e_R4_u1": L64e_l - sgn_l * tab4_u1[i4],
            "L64e_R5_u2": L64e_l - sgn_l * tab5_u2[i5],
            "L64e_R5_u1": L64e_l - sgn_l * tab5_u1[i5],
            "L64_R5_u1":  L64_l  - sgn_l * tab5_u1[i5],
            "L64e_R4_m5": L64e_l - sgn_l * (t4b[i4] + 2*((1-ml[1])&(1-ml[2])&ml[5]) - 4*(ml[1]&ml[2]&ml[5])),
        }
        for nm, c3 in cs.items():
            best = (-1e30, None)
            for ub in ([-1, 0, 1] if fmode == "j6_1" else [0, 1]):
                if int((sq[(520223 >> L) + half_n] + c3[(520223 >> L) + half_n] + ub) & ~1) > 8128:
                    continue
                fe = ((sq + c3 + ub) & ~1)[(p >> L) + half_n]
                mf, mr, mi = eval_relaxed_lp_clean(q_p, k_p, p, fe, ref_p, tol_p, BASE_CFG["delta"])
                if mr > best[0]: best = (mr, (ub, mf, mr, mi))
            if best[1] is None: continue
            ub, mf, mr, mi = best[1]
            if mr > 0:
                print(f"  L={L} h={nh_k} {nm:12s} ub={ub:+d} | M_rel={mr:11.0f} | {mi[0]:4d}/{mi[1]:<4d} | {objective(mr):8.3f}", flush=True)
