# SPDX-License-Identifier: Apache-2.0
"""Optimize ultra-low-AND (8 to 12 ANDs TOTAL!) ZERO-CARRY H3+V+Y cubics!
Every single bit is explicitly constructed with ZERO internal carries and ZERO cap circuit!"""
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

def eval_h3zc_min(Z, variant):
    z1 = Z[1]; sgn = 1 - 2 * z1
    m = [None] + [1 - (z1 ^ Z[k + 1]) for k in range(1, 9)]
    m1, m2, m3, m4, m5, m6, m7 = m[1], m[2], m[3], m[4], m[5], m[6], m[7]
    # Core 6 ANDs:
    p12   = m1 & m2              # AND 1
    p13   = m1 & m3              # AND 2
    p23   = m2 & m3              # AND 3
    p123  = p12 & m3             # AND 4
    p124  = p12 & m4             # AND 5
    p1234 = p123 & m4            # AND 6
    e7 = p123; e6 = p12 ^ p123; e5 = p13 ^ p123
    e4 = m1 ^ p12 ^ p13 ^ p123; e3 = p23 ^ p123; e2 = m2 ^ p12 ^ p23 ^ p123

    # Exact zero-carry top 3 bits (0 extra ANDs!):
    X5 = p123 ^ p124 ^ p1234     # wt 32 (col 4)
    X4 = e5 ^ e6 ^ p124          # wt 16 (col 3)
    X3 = e4 ^ p12 ^ p124         # wt  8 (col 2)
    X_top = 32 * X5 + 16 * X4 + 8 * X3  # range: H0..3=0, H4=8, H5=16, H6=24+8m4, H7=40+8m4

    # Note: X2 = e3 ^ ((m1 & ~m2) & m4) ^ (p12 & m5) needs ONLY 2 ANDs:
    #   m14  = m1 & m4           # AND 7  (also gives (m1&~m2)&m4 = m14 ^ p124!)
    #   p125 = p12 & m5          # AND 8
    m14 = m1 & m4
    p125 = p12 & m5
    X2 = e3 ^ m14 ^ p124 ^ p125  # wt 4 (col 1) -> H3=4, H4=4m4, H5=4m4, H6=4m5, H7=4m5!

    if variant == "h3zc_12and_noX0":
        # DROP X0 (-2 ANDs!!), KEEP p12 at wt 1 (0 extra ANDs!!)!
        # Total ANDs = 6 (top) + 2 (X2) + 2 (X1: m15, p126) + 2 (Y: (e3^e5)&m4, (p13^p1234)&m5) = **12 ANDs TOTAL!!**
        # Even better: add +1*e4 + 1*e5 (= m1^p12, 0 ANDs!) or +1*p12 at wt 1 to center dropped X0 (avg +0.5 on H=4..7 = m1!!)!
        # CHECK +1 * m1 at wt 1: H=0..3: 0; H=4,5: +1 (midpoint of m6!); H=6,7: +1 (midpoint of m7!) -> Wait H=6,7 also had +1 from 27/43 -> +2 total (p12 @ wt 2 + m1 @ wt 1)!
        m15 = m1 & m5            # AND 9
        p126 = p12 & m6          # AND 10
        X1 = m15 ^ p125 ^ p126   # wt 2 (col 0)
        y1b = (e3 ^ e5) & m4     # AND 11
        y1c = (p13 ^ p1234) & m5 # AND 12
        # Check exact wt-1 bit: H=6,7 needs +1 (from 27/43) + avg(m7)=0.5 -> +1.5 -> +2 (p12@wt2); H=4,5 needs avg(m6)=0.5 -> +1 (e4^e5)!
        # Wait: let's test BOTH `+ m1` at wt 1 (gives +1 on H=4..7) AND `+ p12` at wt 1!
        # At H=6,7: 27 + R + 0 vs 24 + R + 2 + 1 = 27 + R (without m7, avg is 27 + R - 0.5 -> +3+0.5 = +3.5 -> +4?! No, +3 gives err [-1, 0]!).
        # With +1*m1 (on H=4..7) + 2*p12 (on H=6,7): H=4,5 gets +1 (avg m6=0.5, err ±0.5!), H=6,7 gets +3 (avg 3+m7=3.5, err ±0.5!)!
        # Wait: we ALREADY had `2*(e2^p12)`! So `H=6,7` gets `2*p12 + 1*m1 = +3` and `H=4,5` gets `1*m1 = +1`!! ZERO EXTRA ANDs!!
        mag = X_top + 4 * X2 + 4 * p1234 + 2 * X1 + 2 * (e2 ^ p12) + 2 * y1b + 2 * y1c + m1
        return sgn * mag + e7  # +e7 (quartic, 0 ANDs!) -> max = 54 + 4 + 2 + 1 + 1 = 62!

    if variant == "h3zc_11and_noX0_a":
        # 11 ANDs TOTAL! Drop X0 AND merge y1c into m15? Wait:
        # Look at X1 = (m1&~m2)&m5 ^ (p12&m6), y1c = (p13^p1234)&m5!
        # On H=4: m5; H=5: 2*m5; H=6: m6; H=7: m6 + (~m4&m5)!
        # What if we replace y1b = (e3^e5)&m4 (1 AND) with `e5 & m4`? Same 1 AND.
        # What if we drop `m15` and instead use `X1_alt = (p13^p1234)&m5` + `(p12&m6)` -> saves 1 AND (H=4 drops 2*m5 -> err ±1)!
        p126 = p12 & m6          # AND 9
        y1b = (e3 ^ e5) & m4     # AND 10
        y1c = (p13 ^ p1234) & m5 # AND 11
        # Add +1*e4 (at wt 2? No, wt 1 -> avg of 2*m5 + m6 on H=4 is 1.5 -> +2*e4!):
        mag = X_top + 4 * X2 + 4 * p1234 + 2 * (e2 ^ e4 ^ p12) + 2 * p126 + 2 * y1b + 4 * y1c - 2 * (e7 & (1 - m4) & m5) + m1
        # Wait: keep strictly 11 ANDs: `2 * y1c` on H=5,7 (not 4*y1c) + `2*(e4^e2^p12)`:
        mag = X_top + 4 * X2 + 4 * p1234 + 2 * (e2 ^ e4 ^ p12) + 2 * p126 + 2 * y1b + 2 * y1c + m1
        return sgn * mag + e7

    if variant == "h3zc_10and_fast":
        # ONLY **10 ANDs TOTAL**!!
        # Core 6 (p12, p13, p23, p123, p124, p1234) + 2 (X2: m14, p125) + 2 (y1b=(e3^e5)&m4, y1c=(p13^p1234)&m5)!
        # DROP BOTH X0 AND p126! Center H=4,5,6,7 with 0-AND terms:
        #   H=4: avg(2m5+m6) = 1.5 -> +2*e4 (0 ANDs!)
        #   H=5: 2*m4 + 2*m5 + avg(2m5+m6) -> 2*y1b + 2*y1c + 2*e5? Wait at H=5, m4=1,m5=1: 16+4+2+2+2=26 (exact 24..27!)
        #   H=6: avg(2m6+m7) = 1.5 -> +2*e6 (already in 2*p12!) + 2*e6!
        #   H=7: avg(2m6+m7) = 1.5 -> +2*e7!
        y1b = (e3 ^ e5) & m4     # AND 9
        y1c = (p13 ^ p1234) & m5 # AND 10
        # Check each H of `X_top + 4*X2 + 4*p1234 + 2*y1b + 2*y1c + base_fix[H]`:
        #   H=0: 0  (ex 0..0.1)
        #   H=1: 0  (ex 0.1..1.0)
        #   H=2: +2 (ex 1.0..3.4)
        #   H=3: 4 + 2*m4 (ex 3.4..8.0 -> m4=0: 4 vs [3.4..5.4], m4=1: 6 vs [5.4..8.0]!) -> +1*e3 -> 5, 7!
        #   H=4: 8 + 4*m4 + 2 (ex 8.0..15.6 -> m4=0: 10 vs [8..11.4], m4=1: 14 vs [11.4..15.6]!)
        #   H=5: 16 + 6*m4 + 2*m5 + 1 (ex 15.6..27.0 -> 00:17, 01:19, 10:23, 11:25!) -> +2*e5 -> 18, 20, 24, 26!!
        #   H=6: 24 + 8*m4 + 4*m5 + 4 (ex 27.0..42.9 -> 00:28, 01:32, 10:36, 11:40 -> +1 -> 29, 33, 37, 41!!)
        #   H=7: 40 + 12*m4 + 4*m5 + 2*(~m4&m5) + 4 (ex 42.9..64 -> 00:44, 01:50, 10:56, 11:60 -> +1 -> 45, 51, 57, 61!!)
        # Notice base_fix[H] = [0, 0, 2, 1, 2, 2, 5, 5] = 4*p12 + 2*(e2^e4^e5) + (e3^p12) -> ZERO EXTRA ANDs!!
        mag = X_top + 4 * X2 + 4 * p1234 + 4 * p12 + 2 * (e2 ^ e4 ^ e5) + 2 * y1b + 2 * y1c + (e3 ^ p12)
        return sgn * mag + e7

    if variant == "h3zc_11and_m15":
        # 11 ANDs TOTAL! Same as 10and_fast + 1 AND `m15 = m1 & m5` to fix H=4,5!
        m15 = m1 & m5            # AND 9
        y1b = (e3 ^ e5) & m4     # AND 10
        y1c = (p13 ^ p1234) & m5 # AND 11
        # On H=4: m15 = m5 -> 8 + 4*m4 + 2*m5 + 1 = [9,11,13,15] (EXACT to ±0.8!!)
        # On H=5: m15 + y1c = 2*m5 -> 16 + 6*m4 + 4*m5 + 0 = [16,20,22,26] -> +1 = [17,21,23,27]!!
        # On H=6: m15 = m5 -> 24 + 8*m4 + 6*m5? Too high (+2*m5)! Instead use `(m1 ^ p12) & m5` = `m15 ^ p125` (0 extra ANDs!!)!
        # WAIT A SECOND!! `p125` IS ALREADY COMPUTED (AND 8)!! SO `(m1 ^ p12) & m5 == m15 ^ p125` IS ONLY **1** AND!!
        e45_m5 = m15 ^ p125      # 2*m5 on H=4,5 ONLY!
        mag = X_top + 4 * X2 + 4 * p1234 + 4 * p12 + 2 * e2 + 2 * e45_m5 + 2 * y1b + 2 * y1c + (e3 ^ e4 ^ e5 ^ p12)
        return sgn * mag + e7

    if variant == "h3zc_10and_m6":
        # 10 ANDs TOTAL! Keep `p126` (fixes H=6,7!) + drop `y1b`? Wait test `m15 ^ p125` + `p126` = 2 ANDs (`X1`!)
        # And drop `y1c` (keep `y1b = (e3^e5)&m4`? No, check dropping `p23` -> 11 ANDs):
        m15 = m1 & m5            # AND 9
        p126 = p12 & m6          # AND 10
        X1 = m15 ^ p125 ^ p126
        # Check H=5 without y1b, y1c vs WITH only `y1 = (e5 & (m4 ^ m5))`? No, test 11 ANDs = 12and_noX0 minus p23!
        # Without p23 (ONLY 5 core ANDs: p12, p13, p123, p124, p1234!):
        #   On m1=0 (H=0..3): use `4*(m2&m3)` -> needs p23! If no p23, H=2,3 both get `4*m2` (err ±3 -> too big!).
        # So p23 IS worth keeping! Test exact 12and_noX0 without e7 quartic too:
        y1b = (e3 ^ e5) & m4     # AND 11
        y1c = (p13 ^ p1234) & m5 # AND 12
        mag = X_top + 4 * X2 + 4 * p1234 + 2 * X1 + 2 * (e2 ^ p12) + 2 * y1b + 2 * y1c + m1
        return sgn * mag

    raise ValueError(variant)

t_g = np.arange(-8192, 8192, dtype=np.int64)
tf = (2.0 * t_g + 1.0) * (2.0 ** (6 - 27))
leg = (t_g >= -8129) & (t_g <= 8128)
c34_ex = (1 << 27) * (tf ** 3 / (1.0 - tf))
Zg = z_bits(t_g, 14)

vs = ["h3zc_10and_fast", "h3zc_11and_m15", "h3zc_12and_noX0", "h3zc_10and_m6"]
print("=== ULTRA-COMPACT 10-TO-12-AND ZERO-CARRY H3+V+Y CUBICS ===")
for v in vs:
    c = eval_h3zc_min(Zg, v)
    e = c[leg] - c34_ex[leg]
    print(f"  {v:18s} | max={int(c[leg].max()):2d} | err34=[{e.min():+5.2f},{e.max():+5.2f}] span={np.ptp(e):4.2f} std={e.std():.3f}")

ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
p_j61 = load_front_db("j6_1"); p0 = load_front_db("p0_base")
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

print("\n=== 104K HARD PROBE ON [j6_1] ===")
for L, nh_k in [(6, 3), (6, 5), (7, 5)]:
    B = 20 - L; half_n = 1 << (B - 1); so = 27 - 2 * L
    tg = np.arange(-half_n, half_n, dtype=np.int64)
    Z = z_bits(tg, B)
    sq, _, _, _ = folded_square_partial_h(Z, B, so, nh_k, max_i=7)
    for v in vs:
        c3 = eval_h3zc_min(Z, v)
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
            print(f"  L={L} h={nh_k} {v:18s} ub={ub:+d} | M_rel={mr:11.0f} | {mi[0]:4d}/{mi[1]:<4d} | {objective(mr):8.3f}", flush=True)
