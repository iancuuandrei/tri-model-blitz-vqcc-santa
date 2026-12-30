# SPDX-License-Identifier: Apache-2.0
"""Direct search for MINIMUM-AND (K = 7..12 ANDs TOTAL for ALL 6 bits b5..b0!!)
zero-carry algebraic cubics approximating 64*t^3/(1-t) to span <= 4.2 U-units!
Every AND gate g_i = L_a(inputs, prev) & L_b(inputs, prev) is directly a core.Tape and_compute!"""
import os, sys, time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CURVE = HERE.parent / "o35_curve"
sys.path.insert(0, str(CURVE))
from screen_v2 import z_bits

# Exact target on 128 bins of m1..m7 (for |t| in [0, 8128/8192]):
# Note: legal |t| <= 8128/8192 = 0.9921875 -> bin 127 has |t| in [127/128, 8128/8192] = [0.9921875, 0.9921875]!
# Wait: bin 127 ONLY contains T = -8129 (neg) and T = +8128 (pos, t = 8128.5/8192 = 0.99225)!
# Actually bin m = 0..126 are full, bin 127 only hits |T| = 8128!
t_g = np.arange(-8192, 8192, dtype=np.int64)
tf = (2.0 * t_g + 1.0) * (2.0 ** (6 - 27))
leg = (t_g >= -8129) & (t_g <= 8128)
c34_ex = (1 << 27) * (tf ** 3 / (1.0 - tf))
Zg = z_bits(t_g, 14)
z1 = Zg[1]; sgn = 1 - 2 * z1
m_arr = [None] + [1 - (z1 ^ Zg[k + 1]) for k in range(1, 9)]
M_bin = sum(m_arr[k] << (7 - k) for k in range(1, 8))

# Compute exact [lo, hi] legal target for mag[m] on m = 0..127 (symmetric sgn*mag approx c34_ex):
mag_lo = np.zeros(128); mag_hi = np.zeros(128); mag_mid = np.zeros(128)
for mv in range(128):
    mk = leg & (M_bin == mv)
    vals = sgn[mk] * c34_ex[mk]
    mag_lo[mv] = vals.min(); mag_hi[mv] = vals.max()
    mag_mid[mv] = 0.5 * (vals.min() + vals.max())

# Note: max legal mag at mv=127: sq(8128) = 8068, so for ub=-1 (nocap), mag <= 62! For cap60, mag <= 60!
mag_exact = np.minimum(np.rint(mag_mid).astype(np.int64), 62)

# Check EXACT minimum ANDs for bit 5, bit 4, bit 3, bit 2, bit 1, bit 0 of mag_exact (allowing ±1.5 tolerance!!)!
idx = np.arange(128, dtype=np.int64)
m1 = (idx >> 6) & 1; m2 = (idx >> 5) & 1; m3 = (idx >> 4) & 1
m4 = (idx >> 3) & 1; m5 = (idx >> 2) & 1; m6 = (idx >> 1) & 1; m7 = idx & 1

# Watch this: top-down bit-by-bit synthesis WITH ERROR COMPENSATION!!
# Suppose we pick b5 (wt 32) FIRST! Any error on b5 (only happens if mag_mid is near 31.5!)
# is compensated by b4..b0 (which span 0..31)!
# Specifically: given chosen top bits `hi_val`, remaining target is `rem = mag_mid - hi_val`!
# To keep final error <= E (say E = 1.8), we ONLY need `hi_val` such that:
#   hi_val <= mag_lo + E   AND   hi_val + (2^b - 1) >= mag_hi - E!!
# OMG!! THAT GIVES **DON'T-CARE SETS** FOR EVERY SINGLE BIT b5, b4, b3, b2, b1, b0!!
# LET'S PRINT THE EXACT DON'T-CARE SET FOR b5, b4, b3, b2!!

def show_dc(bit, hi_val, tol=1.8):
    # bit k has weight W = 1 << bit; remaining bits below k span [0, W - 1]!
    W = 1 << bit
    # Can set bit=0 iff hi_val + (W - 1) >= mag_hi - tol  (and hi_val <= mag_lo + tol, already true!)
    # Can set bit=1 iff hi_val + W <= mag_lo + tol        (and hi_val + 2*W - 1 >= mag_hi - tol!)
    can0 = (hi_val + (W - 1) >= mag_hi - tol)
    can1 = (hi_val + W <= mag_lo + tol)
    forced0 = can0 & (~can1)
    forced1 = can1 & (~can0)
    dc = can0 & can1
    bad = (~can0) & (~can1)
    return forced0, forced1, dc, bad

f0, f1, dc, bad = show_dc(5, np.zeros(128), tol=1.8)
print(f"=== BIT 5 (wt 32, tol=1.8): forced0={f0.sum()}, forced1={f1.sum()}, DONT-CARE={dc.sum()}, bad={bad.sum()} ===")
print("  b5 MUST be 1 at m =", np.flatnonzero(f1)[:8], "...", np.flatnonzero(f1)[-4:])
print("  b5 DONT-CARE at m =", np.flatnonzero(dc))
# Check 2-AND b5 = m1 & m2 & (m3 | m4 | m5) vs 2-AND b5 = m1 & m2 & (m3 | m4):
q3 = m1 & m2
for nm, b5 in [
    ("q3&(m3|m4) [2 ANDs]",        q3 & (m3 | m4)),
    ("q3&(m3|m4|m5) [3 ANDs]",     q3 & (m3 | m4 | m5)),
    ("q3&(m3|m4|(m5&m6)) [4 ANDs]",q3 & (m3 | m4 | (m5 & m6))),
]:
    v0 = np.flatnonzero((b5 == 0) & f1)
    v1 = np.flatnonzero((b5 == 1) & f0)
    # Compute exact max unavoidable error with this b5:
    lo_b = 32 * b5; hi_b = 32 * b5 + 31
    err_unav = np.maximum(0.0, np.maximum(lo_b - mag_lo, mag_hi - hi_b)).max()
    print(f"  {nm:30s}: viol1={len(v0)}, viol0={len(v1)}, max_unavoidable_err={err_unav:.2f}")

# WHOA!! CHECK q3 & (m3 | m4)!! How big is max_unavoidable_err?!
# Let's run a GREEDY EXACT SHARED-AND SEARCH for ALL 6 BITS b5..b0 with DON'T-CARES!!
# Pool of cheap linear/AND candidates on m1..m7!
def synth_topdown(tol=1.8):
    print(f"\n=== TOP-DOWN DON'T-CARE BIT-BY-BIT ANALYSIS (tol={tol}) ===")
    # Try b5 = q3 & (m3 | m4 | m5) (3 ANDs: q3=m1&m2, c=~m4&~m5, b=~m3&c, qb=q3&b -> b5=q3^qb -> 4 ANDs!)
    # WAIT: Is q3 & (m3 | m4 | m5) 3 ANDs or 4 ANDs?!
    #   1. q3 = m1 & m2
    #   2. t1 = q3 & ~m3
    #   3. t2 = t1 & ~m4
    #   4. t3 = t2 & ~m5  -> b5 = q3 ^ t3!! (4 ANDs!)
    # Compare against b5 = q3 & (m3 | m4):
    #   1. q3 = m1 & m2
    #   2. t1 = q3 & ~m3
    #   3. t2 = t1 & ~m4  -> b5 = q3 ^ t2!! (3 ANDs!)
    for b5_name, b5 in [
        ("q3&(m3|m4)", q3 & (m3 | m4)),
        ("q3&(m3|m4|m5)", q3 & (m3 | m4 | m5)),
    ]:
        hi = 32 * b5
        f0, f1, dc, bad = show_dc(4, hi, tol=tol)
        print(f"\n  After b5 = {b5_name}:")
        print(f"    b4 (wt 16): forced0={f0.sum()}, forced1={f1.sum()}, DC={dc.sum()}, bad={bad.sum()}")
        # Print b4 forced1/forced0 by quarter q=0,1,2,3 (on m3,m4,m5):
        for qi in range(4):
            sl = slice(32*qi, 32*(qi+1))
            s = ""
            for k in range(8):
                # group by (m3, m4, m5) = 4 bins of (m6, m7):
                sub_f0 = f0[32*qi + 4*k : 32*qi + 4*k + 4]
                sub_f1 = f1[32*qi + 4*k : 32*qi + 4*k + 4]
                if np.all(sub_f0): ch = "0"
                elif np.all(sub_f1): ch = "1"
                elif not np.any(sub_f0) and not np.any(sub_f1): ch = "."
                elif np.any(sub_f0) and not np.any(sub_f1): ch = "o"
                elif np.any(sub_f1) and not np.any(sub_f0): ch = "i"
                else: ch = "?"
                s += ch
            print(f"      q={qi} (m3m4m5=000..111): {s}")

synth_topdown(tol=1.8)
synth_topdown(tol=2.1)
