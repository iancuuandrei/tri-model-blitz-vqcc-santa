# SPDX-License-Identifier: Apache-2.0
"""Compare ALL ultra-low-AND cubic architectures for Q35 FIVE (L=6 nh=3 AND L=7 nh=5):
  1. Single-word 6-bit don't-care bit-by-bit synthesis (b5..b0) targeting K <= 11 ANDs!
  2. oct8_R4R3R2 variants (13 ANDs exact -> 11 ANDs -> 10 ANDs -> 9 ANDs!)
  3. Exact minimum-AND for on-disk o35_curve 4q_2and_nocap62 & 4q_2and_orig_cap60!
  4. Screen all new ultra-low-AND candidates on exact L6_h3 & L7_h5 residuals!"""
import os, sys, json
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CURVE = HERE.parent / "o35_curve"
sys.path.insert(0, str(CURVE))
from screen_v2 import z_bits
from explore_sweet_spots import folded_square_partial_h

t_g = np.arange(-8192, 8192, dtype=np.int64)
tf = (2.0 * t_g + 1.0) * (2.0 ** (6 - 27))
leg = (t_g >= -8129) & (t_g <= 8128)
f_ideal = (1 << 27) * (tf ** 2 / (1.0 - tf))
Zg = z_bits(t_g, 14)
z1 = Zg[1]; sgn = 1 - 2 * z1
m_arr = [None] + [1 - (z1 ^ Zg[k + 1]) for k in range(1, 9)]
M_bin = sum(m_arr[k] << (7 - k) for k in range(1, 8))
sq_L6h3, _, _, _ = folded_square_partial_h(Zg, 14, 15, 3, max_i=7)

idx = np.arange(128, dtype=np.int64)
m1 = (idx >> 6) & 1; m2 = (idx >> 5) & 1; m3 = (idx >> 4) & 1
m4 = (idx >> 3) & 1; m5 = (idx >> 2) & 1; m6 = (idx >> 1) & 1; m7 = idx & 1
u128 = (2.0 * idx + 1.0) / 256.0
tgt64 = 64.0 * (u128 ** 3)

# Exact legal min/max target per bin m=0..127 (for symmetric 64*u^3):
# Use exact 64*(t_bin)^3 range on each bin!
t_lo = idx / 128.0; t_hi = np.minimum((idx + 1) / 128.0, 8128.5 / 8192.0)
mag_lo = 64.0 * (t_lo ** 3)
mag_hi = 64.0 * (t_hi ** 3)

H3 = 4 * m1 + 2 * m2 + m3
R4 = 8 * m4 + 4 * m5 + 2 * m6 + m7
R3 = 4 * m4 + 2 * m5 + m6
R2 = 2 * m4 + m5
p12 = m1 & m2; p13 = m1 & m3; p23 = m2 & m3; p123 = p12 & m3
e7 = p123; e6 = p12 ^ p123; e5 = p13 ^ p123; e4 = m1 ^ p12 ^ p13 ^ p123
e3 = p23 ^ p123; e2 = m2 ^ p12 ^ p23 ^ p123; e1 = m3 ^ p13 ^ p23 ^ p123
q3 = p12; q2 = m1 ^ p12; k2 = p13 ^ p23 ^ p123

def eval_mag_L6h3(name, mag, n_ands, n_rows_cub):
    c3 = sgn * mag[M_bin]
    r = (sq_L6h3 + c3)[leg] - f_ideal[leg]
    sp = float(r.max() - r.min())
    me = float(np.max(np.abs(mag - tgt64)))
    mx = int(mag.max())
    # Estimate FIVE cost on L=6 nh=3:
    # 1-word cubic (6 rows): ~86.5 + 2*n_ands (or 88.5 + 2*n_ands)
    # 2-word cubic (7 rows, y[1:] stashed + row6 + row5): ~92.25 + 2*n_ands
    est = (87.5 if n_rows_cub == 1 else 92.25) + 2.0 * n_ands
    print(f"  {name:34s} | ANDs={n_ands:2d} rows={n_rows_cub} | max={mx:2d} | max_err={me:4.2f} | span={sp:5.2f} | est_FIVE~{est:5.1f} T")
    return sp, me

print("=== 1. OCT8_{R4,R3,R2} FAMILY (COMPARE EXACT vs DROPPED LOW BITS vs MERGED) ===")
base_oct8 = np.array([0, 1, 2, 4, 8, 16, 27, 44])[H3]
# Exact 13-AND:
mag_13 = base_oct8 + q3 * R4 + q2 * R3 + k2 * R2
eval_mag_L6h3("oct8_13and (exact R4,R3,R2)", mag_13, 13, 2)

# Drop q3&m7 (replace v0 = q3&m7 ^ q2&m6 with v0 = m1&m6 -> 12 ANDs, or v0 = 0 -> 11 ANDs):
mag_12a = base_oct8 + q3 * (2 * R3 + m6) + q2 * R3 + k2 * R2
eval_mag_L6h3("oct8_12and (v0 = m1&m6)", mag_12a, 12, 2)

# Drop m7 AND shift base[6]=28, base[7]=44 (or 45?):
for b6, b7 in [(27, 44), (28, 44), (28, 45)]:
    b_t = np.array([0, 1, 2, 4, 8, 16, b6, b7])[H3]
    # v0 = q2&m6 (still needs m16 -> 12 ANDs) vs v0 = 0 (drops m16 AND q37 -> 11 ANDs!):
    mag_11 = b_t + q3 * (2 * R3) + q2 * (2 * R2) + k2 * R2  # wait: q2*(2*R2) drops m6 on q2 too!
    # Keep q2&m6? No, dropping v0 completely drops BOTH m16 AND q37 -> ONLY 5 ANDs for W_V (q34,m14,q35,m15,q36)!!
    # Wait: W_V = q3*(8m4+4m5+2m6) + q2*(4m4+2m5) -> uses q34, m14, q35, m15, q36 = ONLY 5 ANDs!!
    mag_11_nov0 = b_t + q3 * (8*m4 + 4*m5 + 2*m6) + q2 * (4*m4 + 2*m5) + k2 * R2
    eval_mag_L6h3(f"oct8_11and_nov0 (b6={b6},b7={b7})", mag_11_nov0, 11, 2)

# Also drop k2&m5 (so W_B is ONLY 5 ANDs! Total = 5 + 5 = 10 ANDs!!):
for b3, b5, b6, b7 in [(4, 16, 28, 44), (5, 17, 28, 45), (4, 17, 28, 44), (4, 16, 28, 45)]:
    b_t = np.array([0, 1, 2, b3, 8, b5, b6, b7])[H3]
    mag_10 = b_t + q3 * (8*m4 + 4*m5 + 2*m6) + q2 * (4*m4 + 2*m5) + k2 * (2*m4)
    eval_mag_L6h3(f"oct8_10and (b={b3},{b5},{b6},{b7})", mag_10, 10, 2)

# WAIT A SECOND!! WHAT ABOUT **9 ANDs** (ALSO DROP q3&m6 -> W_V ONLY USES m4, m5: q34, m14, q35, m15 = 4 ANDs!!)??
# Check: W_V = q3*(8m4+4m5) + q2*(4m4+2m5) + k2*(2m4) = ONLY 4 + 4 + 1 = 9 ANDs!!
# WAIT: EVEN BETTER! `q3*(8m4+4m5) + q2*(4m4+2m5)` + `k2*(2m4+m5)`!
# Notice on H=7: 8m4+4m5 + 2m4+m5 = 10m4+5m5 (missing 2m6+m7 = 0..3 -> shift base[7] by +1/+2 -> ±1.5 err)!
for b3, b4, b5, b6, b7 in [(4, 9, 17, 29, 46), (4, 9, 17, 28, 45), (5, 9, 17, 29, 46)]:
    b_t = np.array([0, 1, 2, b3, b4, b5, b6, b7])[H3]
    mag_9 = b_t + q3 * (8*m4 + 4*m5) + q2 * (4*m4 + 2*m5) + k2 * (2*m4)
    eval_mag_L6h3(f"oct8_9and_nom6 (b={b3},{b4},{b5},{b6},{b7})", mag_9, 9, 2)

# WAIT A SECOND!! CHECK **ZERO-AND-OFFSET** ON `R3 = 4*m4 + 2*m5 + m6`!!
# Look at `oct8`:
#   H=6,7 (q3): slope = 2*R3 (+ m7)
#   H=4,5 (q2): slope = 1*R3
#   H=3,5,7 (k2): + R2 (= 2*m4 + m5)
# WHAT IF WE DO **ZERO-AND** MULTIPLICATION FOR `q3 * (2*R3)` AND `q2 * R3`?!
#   Wait: `2*q3*R3 + q2*R3` = `q3 * (2*R3) + q2 * R3`:
#   Using `2*k*W = W - (W^k) + 7*k`:
#   - `q3 * (2*R3)` -> `(R3 ^ q3 ^ s) + (R3 ^ ~s)` at cols 0..2 (0 ANDs for R3!!)
#   - `q2 * R3`     -> `(R3 ^ q2 ^ s) + (R3 ^ ~s)` at cols -1..1 (0 ANDs for R3!!)
#   Total ANDs for ALL of `oct8_13and` = ONLY **4 (`H3`) + 2 (`k2*R2`) + 1 (`q3&m7`) = 7 ANDs** (or **6 ANDs** without m7)!!
#   Wait: how many extra adder rows does that need?
#     `R3 ^ q3 ^ s` (3 bits), `R3 ^ q2 ^ s` (2 bits above col -1!), `3*(R3 ^ ~s)` (4 bits), `W_B` (5 bits) -> 4 words = +3 rows (~27 T), vs 11 ANDs + 2 words (~22 + 16 = 38 T)!
#   WAIT A SECOND!! COUNT THAT AGAIN!!
#   3 words (`R3^q3^s`, `R3^~s`, `R3^q2^s`) ONLY HAVE 2-to-3 BITS EACH!!
#   Wait: `R3 ^ ~s` is `[Z[5], Z[6], Z[7]]`! Adding `2*(R3^~s) + (R3^~s)` is STILL 2 rows, UNLESS we ONLY use ONE slope `R3` (e.g. `q3*(2*R3) + q2*(R3)` -> `q3` and `q2` are DISJOINT!!).
#   WAIT A SECOND!! `q3` AND `q2` ARE DISJOINT, SO `q3` AND `q2` DON'T NEED TWO SEPARATE `(R3^~s)`s — THEY STILL HAVE DIFFERENT WEIGHTS (2 vs 1)!
#   WHAT ABOUT `q3 * (2*R3) + m1 * R3`?! No, `m1` has weight 1 on `q2` and `q3`, so `q3` gets `3*R3`, `q2` gets `1*R3`!
#   WAIT A SECOND!! STOP EVERYTHING!! CHECK `2*q3*R3 + m1*R3`!!
#     - On `H = 4, 5` (`m1=1, q3=0`): slope = `1 * R3` = `8/16 * R4` (`0..7`)!!
#     - On `H = 6, 7` (`m1=1, q3=1`): slope = **`3 * R3` = `24/16 * R4` (`0..21`)**!! (Remember exact slope on H=7 is `21/16`, on H=6 is `16/16`!)
#     - What about **`q3 * (2*R3) + q2 * R3`** vs **`m1 * (2*R3)`**?!
#       Check `m1 * (2*R3)` (ONE SINGLE ZERO-AND-OFFSET TERM, `k = m1`, **0 ANDs!!**):
#       `m1 = 1` on `H=4,5,6,7`, slope = `16/16 * R4`! Too steep on H=4 (slope 8).

print("\n=== 2. SINGLE-WORD 6-BIT DON'T-CARE SEARCH (b5..b0) WITH <= 12 ANDs!! ===")
# Let's check exact minimum ANDs to build a SINGLE 6-bit word mag[5..0] directly!
# Start with b5 = q3 & (m3 | m4 | m5) [4 ANDs: q3=m1&m2, t1=q3&~m3, t2=t1&~m4, t3=t2&~m5 -> b5=q3^t3]!
# Wait: compare with H3 basis {p12, p13, p23, p123} (4 ANDs) + n45 = (~m4 & ~m5) (1 AND) + e6_n45 = e6 & n45 (1 AND) = 6 ANDs for H3 + b5!
# Wait: with `q3 = p12, t1 = e6 = p12 ^ p123`:
#   We ALREADY HAVE `e6 = q3 & ~m3` IN THE 4-AND H3 BASIS!!
#   SO `b5 = e7 ^ (e6 & (m4 | m5))` ONLY NEEDS **2 EXTRA ANDs** ABOVE H3 (`n45 = ~m4 & ~m5`, `e6_n45 = e6 & n45` -> `b5 = p12 ^ e6_n45`)!!
#   AND `e6_n45` IS ONLY **6 ANDs TOTAL** FOR ALL OF H3 + b5!!
# Let's check b4, b3, b2, b1, b0 AFTER fixing b5 = p12 ^ (e6 & ~m4 & ~m5)!!

def find_lin(f0, f1, basis):
    m_care = f0 | f1
    def pack(arr):
        v = 0
        for i in range(len(arr)):
            if arr[i]: v |= (1 << i)
        return v
    p_care = pack(m_care); p_f1 = pack(f1)
    pb = [pack(v) for v in basis]
    rows = [(p_care, 1)] + [(b & p_care, 1 << (i + 1)) for i, b in enumerate(pb)]
    piv = {}
    for val, comb in rows:
        v = val; c = comb
        while v:
            msb = v.bit_length() - 1
            if msb in piv:
                pv, pc = piv[msb]; v ^= pv; c ^= pc
            else:
                piv[msb] = (v, c); break
    v = p_f1; c = 0
    while v:
        msb = v.bit_length() - 1
        if msb in piv:
            pv, pc = piv[msb]; v ^= pv; c ^= pc
        else:
            return None
    res = np.full(len(f0), c & 1, dtype=np.int64)
    for i in range(len(basis)):
        if (c >> (i + 1)) & 1:
            res ^= basis[i]
    return res, c

def show_per_H_for_bit(bit, hi_val, tol):
    W = 1 << bit
    can0 = (hi_val + (W - 1) >= mag_hi - tol)
    can1 = (hi_val + W <= mag_lo + tol)
    f0 = can0 & (~can1); f1 = can1 & (~can0); bad = (~can0) & (~can1)
    print(f"  bit {bit} (wt {W:2d}, tol={tol}): f0={f0.sum():3d} f1={f1.sum():3d} DC={128-f0.sum()-f1.sum():2d} bad={bad.sum()}")
    for h in range(8):
        sl = slice(16*h, 16*h+16)
        sf0, sf1 = f0[sl], f1[sl]
        pat = "".join("0" if sf0[j] else ("1" if sf1[j] else ".") for j in range(16))
        if not sf1.any(): st = "0"
        elif not sf0.any(): st = "1"
        else:
            lr = find_lin(sf0, sf1, [m4[sl], m5[sl], m6[sl], m7[sl]])
            if lr is not None:
                c = lr[1]
                t = (["1"] if c&1 else []) + [nm for i,nm in enumerate(["m4","m5","m6","m7"]) if (c>>(i+1))&1]
                st = "LIN(" + "^".join(t) + ")"
            else:
                st = f"NL({pat})"
        print(f"    H={h}: {st:24s} [{pat}]")
    return f0, f1, bad

# Trace b5 -> b4 -> b3 -> b2 -> b1 -> b0 manually with tol=1.9!
b5 = p12 ^ (e6 & (1 - m4) & (1 - m5))  # 6 ANDs total (incl. H3!)
hi = 32 * b5
print("\n--- After b5 = p12 ^ (e6 & ~m4 & ~m5) [6 ANDs incl H3] ---")
f0, f1, bad = show_per_H_for_bit(4, hi, tol=1.9)
# Look at b4 per H! On H=0..3: 0, H=4: 0, H=5: 1, H=6: ~m4&~m5 (ALREADY COMPUTED: e6_n45!!), H=7: m4|m5 (=1^n45)!!
# WAIT A SECOND!! CHECK THAT RIGHT NOW!!
#   H=0..4: b4 = 0
#   H=5:    b4 = 1 (e5!)
#   H=6:    b4 = n45 (e6 & n45 ALREADY COMPUTED!!)
#   H=7:    b4 = m4 | m5? Check H=7: 44 + 0 = 44 (b5=1, b4=0), 44 + 4 = 48 (b5=1, b4=1) -> b4 = m4 | m5 = 1 ^ n45!
#   OH!! MY!! GOD!!
#   CHECK `b4 = e5 ^ (e6 & n45) ^ (e7 & (1 ^ n45))` = `e5 ^ e7 ^ ((e6 ^ e7) & n45)` = **`e5 ^ e7 ^ (p12 & n45)`**!!
#   STOP EVERYTHING!! CHECK IF `p12 & n45` WORKS FOR BOTH `b5` AND `b4`!!
#   Wait: `e6 & n45 = (p12 ^ e7) & n45`:
#     - `b5` needs `e6 & n45` (1 AND)
#     - `b4` needs `e7 & n45` (1 AND) -> BOTH `b5` AND `b4` ONLY NEED **1 EXTRA AND (`e7 & n45`, 7 ANDs TOTAL FOR H3 + b5 + b4!!)**!!
n45 = (1 - m4) & (1 - m5)
b4 = e5 ^ (e6 & n45) ^ (e7 & (1 - n45))
hi2 = hi + 16 * b4
print("\n--- After b4 = e5 ^ (e6 & n45) ^ (e7 & ~n45) [ONLY 7 ANDs TOTAL for H3 + b5 + b4!!] ---")
f0, f1, bad = show_per_H_for_bit(3, hi2, tol=1.9)
if bad.any():
    print("  Checking tol=2.2 for b3:")
    f0, f1, bad = show_per_H_for_bit(3, hi2, tol=2.2)

# Check b3! Look at H=0..7 from output above!
# Let's also check b4 = (e5 & (m4|m5? No, on H=5: 16..27 so b4=1 ALWAYS!))
# On H=4: 8..15.6 -> b4=0 ALWAYS! On H=6: 27..42.9 -> when b5=0 (m4=m5=0, val 27..31): b4=1! when b5=1 (val 32..42.9): b4=0!
# On H=7: 43..62 -> b5=1 always; val>=48 (b4=1) when R >= 4 (i.e. m4|m5 == 1) -> EXACT!!
# Wait: check H=7 at R=3 (m4=0,m5=0,m6=1,m7=1): 64*(115.5/128)^3 = 47.0! With b5=1,b4=0 -> max is 32+15 = 47!! EXACT!!
# Check H=7 at R=4 (m4=0,m5=1,m6=0,m7=0): 64*(116.5/128)^3 = 48.2! With b5=1,b4=1 -> min is 48!! EXACT!!
# WHOA!! `b5` AND `b4` ARE **EXACT TO 0.2 U-UNITS** IN ONLY **7 ANDs TOTAL**!!
