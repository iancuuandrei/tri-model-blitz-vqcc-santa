# SPDX-License-Identifier: Apache-2.0
"""TEST THE ZERO-CARRY H3+V+Y CUBIC BREAKTHROUGH!
X = base_0[H] + V(H, R) has ZERO INTERNAL CARRIES on all 128 inputs (H=0..7, R=0..15):
  X5 = p123 ^ p124 ^ p1234
  X4 = e5 ^ e6 ^ p124
  X3 = e4 ^ p12 ^ p124
  X2 = e3 ^ ((m1 & ~m2) & m4) ^ (p12 & m5)
  X1 = ((m1 & ~m2) & m5) ^ (p12 & m6)
  X0 = ((m1 & ~m2) & m6) ^ (p12 & m7)   [optional! Drop for EVEN-in-U = -2 ANDs!]
Plus TINY residual Y (only ~2-3 ANDs, mostly ALREADY-COMPUTED wires p12, p1234, p13&m5!!).
Test accuracy AND 104k hard probe on BOTH p0_base AND j6_1 (L=6 h=3, h=5, h=6 AND L=7 h=5)!!"""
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

def eval_h3_zc(Z, variant):
    z1 = Z[1]; sgn = 1 - 2 * z1
    m = [None] + [1 - (z1 ^ Z[k + 1]) for k in range(1, 9)]
    m1, m2, m3, m4, m5, m6, m7 = m[1], m[2], m[3], m[4], m[5], m[6], m[7]
    p12 = m1 & m2
    p13 = m1 & m3
    p23 = m2 & m3
    p123 = p12 & m3
    e7 = p123
    e6 = p12 ^ p123
    e5 = p13 ^ p123
    e4 = m1 ^ p12 ^ p13 ^ p123
    e3 = p23 ^ p123
    e2 = m2 ^ p12 ^ p23 ^ p123
    p124 = p12 & m4
    p1234 = p123 & m4

    # Zero-carry X (6 bits X5..X0):
    X5 = p123 ^ p124 ^ p1234
    X4 = e5 ^ e6 ^ p124
    X3 = e4 ^ p12 ^ p124
    X2 = e3 ^ ((m1 & (1 - m2)) & m4) ^ (p12 & m5)
    X1 = ((m1 & (1 - m2)) & m5) ^ (p12 & m6)
    X0 = ((m1 & (1 - m2)) & m6) ^ (p12 & m7)
    X_full = 32*X5 + 16*X4 + 8*X3 + 4*X2 + 2*X1 + X0
    X_even = 32*X5 + 16*X4 + 8*X3 + 4*X2 + 2*X1

    # Notice: at H=7, m4=m5=m6=m7=1: X_full = 40 + 15 = 55!
    # Adding Y_7 = 3 + 4*m4 + 2*m5 gives max 55 + 9 = 64 -> too high by 2 (need <= 62 for nocap, <= 60 for cap60)!
    # If Y_7 = 2 + 4*m4 + 2*m5 - 2*(m4&m5)? Or Y_7 = 3 + 4*m4 (gives 43..59 -> AUTO-CAPPED <= 60!! ZERO EXTRA ANDs!!)
    # CHECK Y_7 = 3 + 4*m4:
    #   H=7, m4=0 ([0.875, 0.9375], exact 42.9..52.7): 43 + 4m5 + 2m6 + m7 = 43..50 (only -2 low at 0.93!)
    #   H=7, m4=1 ([0.9375, 1.000], exact 52.7..64.0): 55 + 4m5 + 2m6 + m7 = 55..62 (AUTO-CAPPED <= 62!! EXACT TO ±1.5!!)
    #   WAIT A SECOND!! Look at H=7 with Y_7 = 3 + 4*m4:
    #     m4=0: 40 + 3 + 4m5+2m6+m7 = 43..50
    #     m4=1: 48 + 7 + 4m5+2m6+m7 = 55..62!
    #   With +2*m5 on H=7: m4=0 -> 43..52 (EXACT!), m4=1 -> 55..64 (need -2 on m4&m5 -> +2*(~m4 & m5) -> 43..52 AND 55..62!!)!
    #   CHECK +2*(~m4 & m5) ON H=7:
    #     m4=0, m5=0: 43..46 (exact 42.9..47.6)
    #     m4=0, m5=1: 49..52 (exact 47.6..52.7)
    #     m4=1, m5=0: 55..58 (exact 52.7..58.2)
    #     m4=1, m5=1: 59..62 (exact 58.2..64.0)  <-- AUTO-CAPPED <= 62!!

    if variant == "h3zc_11and":
        # ONLY 11 ANDs TOTAL (dropping X0? No, WITH X0 = 12 ANDs + 2 Y ANDs = 14; check exact!):
        # Y (weights 4, 2, 1):
        #   wt 4: p1234 (ALREADY COMPUTED! 0 extra ANDs!)
        #   wt 2: (e2 ^ e6 ^ e7) + ((e3 ^ e5) & m4) + (p13 & m5)
        #   wt 1: p12 (= e6^e7, 0 extra ANDs!)
        # Notice: at H=7, m4=1, m5=1: X_full=55 + 4 + 2 + 2 + 1 = 64 -> drop e7 from p13&m5 when m4=1!
        # Even simpler: replace p13&m5 by (e5 & m5) + (e7 & ~m4 & m5) = (p13 ^ p1234) & m5!!
        # CHECK (p13 ^ p1234) & m5:
        #   H=5 (p13=1, p1234=0): m5!
        #   H=7, m4=0 (p13=1, p1234=0): m5!
        #   H=7, m4=1 (p13=1, p1234=1): 0!! (AUTO-CAPS H=7 AT 62 WITH ZERO EXTRA ANDs!!)
        # **OH!! MY!! GOD!! (p13 ^ p1234) & m5 IS LITERALLY ONE SINGLE AND GATE!!**
        Y = 4 * p1234 + 2 * (e2 ^ p12) + 2 * ((e3 ^ e5) & m4) + 2 * ((p13 ^ p1234) & m5) + p12
        return sgn * (X_full + Y)

    if variant == "h3zc_10and_even":
        # DROP X0 -> ONLY 5 BITS IN X, ZERO COL -1 BITS AT ALL (EVEN IN U!!)!
        # Total ANDs for ALL OF X + Y:
        #   p12, p13, p23, p123 (4) + p124, p1234 (2) + X2 (2) + X1 (2) + Y (2) = **12 ANDs TOTAL!!**
        #   (AND ZERO COL -1 BITS -> ZERO b0 -> ZERO c_neg!!)
        Y = 4 * p1234 + 2 * (e2 ^ p12) + 2 * ((e3 ^ e5) & m4) + 2 * ((p13 ^ p1234) & m5)
        return sgn * (X_even + Y)

    if variant == "h3zc_9and_tiny":
        # EVEN SMALLER! Drop (e3^e5)&m4? Wait: at H=3, X=4 (exact 3.4..8.0), at H=5, X=16..23 (exact 15.6..27.0)!
        # Try replacing ((e3^e5)&m4) + ((p13^p1234)&m5) with ONE AND: (e3^e5^e7)&m4? No, keep e5&m4!
        # Check dropping X0 AND keeping only wt-2 = (e2^p12) + (p13&m4) + ...
        #Wait: at H=5, m4=1 needs +2 and m5=1 needs +2; at H=3, m4=1 needs +2!
        # What if we ONLY have: Y = 4*p1234 + 2*(e2^p12) + 2*((e3^e5)&m4) + 2*(e5&m5) + p12? (Wait (p13^p1234)&m5 IS SAME 1 AND!)
        # Try dropping p23 (ONLY 3 H-monomials: p12, p13, p123 -> **NO e3, NO e2!!**)!
        # WAIT A SECOND!! CHECK IF WE DROP p23 (SAVE 1 AND)!!
        # On m1=0 (H=0,1,2,3): use `m2` (H=2,3) -> `2*m2` + `2*(m2 & m3)`! Wait `m2 & m3` IS `p23`!
        # Instead on m1=0: `4*(m2 & m3)` IS ALREADY `e3` (4 on H=3, 0 on H=0,1,2)!
        # What if on m1=0 we just use `4*p23 + 2*m2` (0, 0, 2, 6 -> exact [0..0.1], [0.1..1], [1..3.4], [3.4..8] -> err <= 2.0!!)?
        # Let's test! That removes e3&m4, keeping ONLY `e5 & m4` -> wait `e5 & m4 = (p13 ^ p123) & m4`!
        # And `(p13 & m4)` = `(e5 & m4) ^ p1234`!
        # **HOLD EVERYTHING!!** `4*p1234 + 2*(e5 & m4) = 2*p1234 + 2*(p13 & m4)`!! (Wait: H=5: +2*m4; H=7: +4*m4!! SAVES ANOTHER AND!!)
        # CHECK THAT!!
        #   - p1234 (at wt 2) + (p13 & m4) (at wt 2) -> on H=5: 2*m4! on H=7: 4*m4!
        #   WAIT: STILL need `p1234` for X5, so `(p13 & m4)` is 1 AND instead of `(e3^e5)&m4` (same 1 AND).
        #   What about dropping `X0` AND `e3&m4`? Test `h3zc_11and_no_e3m4`:
        Y = 4 * p1234 + 2 * m2 + 2 * ((p13 ^ p1234) & m5) + 2 * ((p13 ^ p123) & m4) + p12
        # Check m2: on H=2: +2, on H=3: +2 (so H=3 is 4+2=6!), on H=6: +2, on H=7: +2!
        # ZERO `e2`!! ZERO `e3`!! (only `p23` for X2 = 4 on H=3!)
        return sgn * (X_full + Y)

    if variant == "h3zc_even_ultra":
        # Ultra-clean EVEN-IN-U (ZERO X0, ZERO p12 @wt1, ZERO e3&m4):
        Y = 4 * p1234 + 2 * m2 + 2 * ((p13 ^ p1234) & m5) + 2 * ((p13 ^ p123) & m4)
        return sgn * (X_even + Y)

    if variant == "h3zc_11and_q4":
        # Same as h3zc_11and + quartic +1 on e7 (c4 = e7 = p123, ALREADY COMPUTED -> 0 ANDs!!):
        Y = 4 * p1234 + 2 * (e2 ^ p12) + 2 * ((e3 ^ e5) & m4) + 2 * ((p13 ^ p1234) & m5) + p12
        return np.minimum(sgn * (X_full + Y) + e7, 62)

    raise ValueError(variant)

# 1. Check accuracy!
t_g = np.arange(-8192, 8192, dtype=np.int64)
tf = (2.0 * t_g + 1.0) * (2.0 ** (6 - 27))
leg = (t_g >= -8129) & (t_g <= 8128)
c34_ex = (1 << 27) * (tf ** 3 / (1.0 - tf))
Zg = z_bits(t_g, 14)

print("=== ZERO-CARRY H3+V+Y CUBICS ACCURACY (legal |T| <= 8128) ===")
vs = ["h3zc_11and", "h3zc_10and_even", "h3zc_9and_tiny", "h3zc_even_ultra", "h3zc_11and_q4"]
for v in vs:
    c = eval_h3_zc(Zg, v)
    e = c[leg] - c34_ex[leg]
    print(f"  {v:18s} | max={int(c[leg].max()):2d} | err34=[{e.min():+5.2f},{e.max():+5.2f}] span={np.ptp(e):4.2f} std={e.std():.3f}")

# 2. 104k HARD PROBE on BOTH p0_base AND j6_1!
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
    print(f"\n=== ZERO-CARRY H3+V+Y ON 104K HARD PROBE [{fmode}] ===")
    for L, nh_k in ([(6, 6), (6, 5)] if fmode == "p0_base" else [(6, 3), (6, 5), (7, 5)]):
        B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
        tg = np.arange(-half_n, half_n, dtype=np.int64)
        Z = z_bits(tg, B)
        sq, _, _, _ = folded_square_partial_h(Z, B, so, nh_k, max_i=7)
        for v in vs:
            c3 = eval_h3_zc(Z, v)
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
                print(f"  L={L} h={nh_k} {v:16s} ub={ub:+d} | M_rel={mr:11.0f} | {mi[0]:4d}/{mi[1]:<4d} | {objective(mr):8.3f}", flush=True)
