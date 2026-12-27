"""Scratch Exp 11: THE `3 × #44 FIVE` MIRACLE TEST!
Check on ALL 3,133,452 inputs (r1=7, f2=2, r2=3, CODE=0123):
  1. `3 * H_CR7` directly on `W10 = [slot] + W9` (NO GHOST, ZERO popcount tree, literally #44's FIVE
     sandwiched between `mul3_inv_zt` and `mul3_fwd` -> ~172 T TOTAL HO!!)!
  2. `(3 * H_CR7_2x) >> 1` on `[GHOST, slot] + W9` (ZERO popcount tree, 1 GHOST bit -> ~179 T TOTAL HO!)
  3. Also check `3 * H_CR7_exact` (rounding ideal_C/3 with parity T&1 vs rounding 2*ideal_C/3 and dropping bit -1)
     and `r1 = 0` vs `r1 = 7`, `r2 = 3` vs `r2 = 0`!
"""
import sys, math
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
ASTRA = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
sys.path.insert(0, str(W44)); sys.path.insert(1, str(E38)); sys.path.insert(2, str(ASTRA))

import numeric as num44
from router import observable
from exception import offset
from fit import solve
import arithmetic as a38
from hsearch import spec as hspec44

N = 3133452; BS = 65536
CODE = np.array([0, 1, 2, 3], np.int64)
def price_rot(nrot, margin, baseT=2):
    if margin <= 0: return None
    eps = math.pi * margin / (2**64 * nrot)
    return (baseT + nrot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0

T = np.arange(-2048, 2048, dtype=np.int64)
X = (T + 0.5) * (2.0 ** -19)
ideal_C = (1 << 27) * ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
Z = [None] + [((T < 0).astype(np.int64) if i == 1 else ((~T >> (12 - i)) & 1)) for i in range(1, 13)]
t0 = T & 1

# Exact #44 FIVE formula `spec(8, 13, 4, bias, ...)`!
# Look at what #44's `hsearch.spec(8, 13, 4, -3, 0)` computes:
#   H_44(T) ≈ 2^27 * (0.5 * X^2 + 1.0 * X^3), with H_44(T) ≡ T & 1 (mod 2)!
# Let's check exact `3 * H_44(T)` AND `3 * H_44_tuned(T)` (with 5/6 X^3 instead of 1.0 X^3!)
# AND `((3 * H_2x) >> 1)` (computed on [GHOST, slot] + W9 where GHOST = bit -1 of H_2x, dropped after mul3_fwd!)
H44 = hspec44(8, 13, 4, -3, 0)
# Check how close 3 * H44 is to ideal_C!
# Note: in #44, H44 has parity T&1, so 3*H44 ALSO has parity T&1!!
# Wait: H44 has steps of 2 (because parity forced to T&1), so 3*H44 has steps of 6 -> let's check err!
# AND check W10 WITHOUT forcing H parity to T&1 until AFTER mul3_fwd (i.e. H has steps of 1, 3*H has steps of 3,
# then drop bit 0 -> `(3 * H & ~1) + t0` -> resolution 3/2 = 1.5 in C!!):
# WAIT A SECOND!! CHECK THAT!!
# In W10 = [slot] + W9:
#   - Put `H_int` (integer steps of 1, NO parity constraint on `slot`!) into `[slot] + W9`!
#   - Multiply `[slot] + W9` by 3 (`mul3_fwd(W10)`): now `W10 = 2*P_lo + 3*H_int`!
#   - `W9` (= `W10[1..9]`) holds `P_lo + floor(3*H_int / 2)`!
#   - Free `slot` (`W10[0] = (3*H_int) & 1 == H_int & 1`, PURE LINEAR XOR OF Z BITS — 0.00 T TO FREE `slot`!!)!
#   - After `LIFT`, `c0 ^= T_new[0]` becomes `U[0] = T_old[0] = t0` (0.00 T!!)!
#   - SO THE FINAL `C(T)` IS `((3 * H_int) & ~1) + t0`!!
#   OH!! MY!! GOD!! CHECK THE ERROR OF `((3 * H_int) & ~1) + t0` WHEN `H_int` IS LITERALLY `#44`'s `FIVE` (WITH NO `cube_low` PARITY FORCE!!)!

# Construct exact `#44`-style 5-row `H_int` (4 quad rows i=4,3,2,1 of w13 + 1 `last_word` cubic row!):
# Wait: in `#44`, `w13` has pairs i+j <= 13:
#   row 4: j=5..9 (5 bits) + cin = Z[5]^Z[8]
#   row 3: j=4..10 (7 bits) + cin = Z[6]^Z[7]
#   row 2: j=3..11 (9 bits) + cin = ONE (or Z[5]^Z[7]!)
#   row 1: j=2..12 (11 bits -> wait: j=2..11 is 10 bits into W10, j=12 is bit -1! Check exact weights of #44!)
# Let's check #44's `hsearch.spec`! In #44, `w13` has:
#   sum_{i+j<=13} (Z[i]^Z[j]) << (13 - i - j) -> for i=1, j=2..12: 11 bits (`2^10 .. 2^0`)!
#   In #44, `2^10` is `1024`, which wraps mod `1024` (0 mod 1024!) -> ONLY `10` BITS (`j=3..12`) needed mod 1024!!
#   WAIT A SECOND!! CHECK `2^10 = 1024` IN `H_int`:
#   Inside `mul3` on `W10` (`mod 1024`), `1024 * (Z[1]^Z[2])` = `0 mod 1024`, so `3 * 1024 = 3072` WOULD WRAP `W10`!
#   Look! `max(ideal_C) = 3090`, so `ideal_C / 3 <= 1030`, which is > 1024 ONLY by `6`!
#   Wait: `3 * (1024)` = `3072`, and `3072 / 2 = 1536` (`1536 >> 8 = 6`, wait `W10` only stores `mod 1024`, i.e., `2^9 = 512` in `V` = `1024` in `C`, and `carry = c0 + 2*c1 + 4*h0 + 8*h1` handles `>= 1024` via `LIFT`!!)!
#   WAIT A SECOND!! CHECK THAT!!
#   Does `3 * (H mod 1024) mod 1024 == (3 * H) mod 1024`?!
#   **YES!! MULTIPLICATION BY 3 MOD 1024 COMMUTES WITH MOD 1024!!**
#   SO `W10` (`10` BITS!) ONLY EVER NEEDS `H_int mod 1024` (ONLY 10 BITS: `j = 3..12` FOR ROW 1, `j = 3..11` FOR ROW 2, `j = 4..10` FOR ROW 3, `j = 5..9` FOR ROW 4 — **EXACTLY `#44`'s 4 QUAD ROWS!!**), AND `LIFT` HANDLES ALL MULTIPLES OF `512` (`c0, c1, h0, h1`!!)!!

# Let's check exact `w13` (`2^27 * 0.5 * X^2` = `1024 - sum_{i+j<=13} (Z[i]^Z[j]) << (13 - i - j)`? Wait check scale!):
# Earlier: `X = sum_{i=1}^{12} s_i 2^{-8-i}`
# `0.5 * X^2 * 2^27 = 0.5 * 2^27 * (sum 2^{-16-2i} + 2 * sum_{i<j} s_i s_j 2^{-16-i-j})`
# `= const + sum_{i<j} s_i s_j 2^{11 - (i+j)}`
# Since `s_i s_j = 1 - 2*(Z[i]^Z[j])`, coeff of `-(Z[i]^Z[j])` in `0.5 * X^2 * 2^27` is **`2^{12 - (i+j)}`**!!
# CHECK THAT EXPONENT!!
#   i+j = 3: 2^9 = 512!  (10 bits: bits 0..9 -> FITS IN W10 WITHOUT EVEN WRAPPING!!)
#   i+j = 12: 2^0 = 1!   (bit 0 = slot!!)
#   i+j = 13: 2^{-1} = 0.5! (half-bit -> bit -1 = GHOST!!)
# WAIT A SECOND!! CHECK `i+j = 3` (`Z[1]^Z[2]`):
#   coeff in `0.5 * X^2 * 2^27` is `2^{12 - 3} = 512` (`bit 9` of W10)!
#   Times 3 = `1536` in `C` (`768` in `V`), and `0..1536 + ...` reaches `3072` in `C`!
#   SO `H_int` (`0.5 * X^2 * 2^27`) HAS `i + j <= 12` AT BITS `0..9` OF `W10`, AND `i + j = 13` AT `0.5`!
w12 = np.full(len(T), 1024, dtype=np.int64)
w13 = np.full(len(T), 2048, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 12: w12 -= (Z[i] ^ Z[j]) << (12 - i - j)
        if i + j <= 13: w13 -= (Z[i] ^ Z[j]) << (13 - i - j)

# Cubic for `5/6 * X^3 * 2^27` (`|5/6 * (2^-8)^3 * 2^27| = 20/3 = 6.67` -> ONLY `0..7`, 3 BITS!!):
m3 = 1 - (Z[1] ^ Z[2]); m2 = 1 - (Z[1] ^ Z[3]); m1 = 1 - (Z[1] ^ Z[4]); m0 = 1 - (Z[1] ^ Z[5])
# Exact #44 3-bit cubic `(0, 0, 0, 1, 1, 3, 4, 7)` (ONLY 2 ANDs: A&D, A&B!!):
# Wait: check `5/6 * u^3 * 2^27` for 3 bits (m3, m2, m1) -> u = (0.5..7.5)/8 * 2^{-8}:
#   (0.5/8)^3 * 6.67 = 0.00, 0.04, 0.20, 0.56, 1.19, 2.17, 3.57, 5.49 -> `0, 0, 0, 1, 1, 2, 4, 5` (or with 4 bits `0..6`!)
u3 = (m3*4 + m2*2 + m1 + 0.5) / 8.0 * (2.0 ** -8)
u4 = (m3*8 + m2*4 + m1*2 + m0 + 0.5) / 16.0 * (2.0 ** -8)
cub3_H = (1 - 2*Z[1]) * np.rint((1 << 27) * (5.0 / 6.0) * (u3 ** 3)).astype(np.int64)
cub4_H = (1 - 2*Z[1]) * np.rint((1 << 27) * (5.0 / 6.0) * (u4 ** 3)).astype(np.int64)
# For 2x scale (`[GHOST, slot] + W9`, units of `1/2` of `H`, i.e., `3/2` of `C`? Wait: `3 * (H_2x / 2) = 1.5 * H_2x`!):
#   `H_2x` has units of `1/2` of `H` -> `2 * (5/6 * X^3 * 2^27) = 5/3 * X^3 * 2^27` (`0..13`, 4 bits!)
cub3_H2x = (1 - 2*Z[1]) * np.rint((1 << 27) * (5.0 / 3.0) * (u3 ** 3)).astype(np.int64)
cub4_H2x = (1 - 2*Z[1]) * np.rint((1 << 27) * (5.0 / 3.0) * (u4 ** 3)).astype(np.int64)

q_l = [Z[1]^Z[12], Z[2]^Z[11], Z[3]^Z[10], Z[4]^Z[9], Z[5]^Z[8], Z[6]^Z[7]]
r_l = [Z[2]^Z[12], Z[3]^Z[11], Z[4]^Z[10], Z[5]^Z[9], Z[6]^Z[8]]
s13, s14 = sum(q_l), sum(r_l)

def mk_3x_w10(H_int, sh=0.6):
    # W10 computes `2*P_lo + 3*H_int`, drops bit 0 (`slot`), sets U[0] = t0!
    # Wait: `((3 * H_int) & ~1) + t0`!
    base = 3 * H_int
    # Shift H_int by constant `c_h` (free bias inside `last_word`!)
    c_h = int(round(float(np.mean(ideal_C + sh - base)) / 3.0))
    val = 3 * (H_int + c_h)
    return (val & ~1) + t0

def mk_3x_w11(H_2x, sh=0.6):
    # [GHOST, slot] + W9 computes `4*P_lo + 3*H_2x`, drops bits 0,1 (`GHOST`, `slot`), sets U[0] = t0!
    # So `W9` gets `P_lo + ((3 * H_2x) >> 2)` -> `C = (((3 * H_2x) >> 2) << 1) + t0` = `((3 * H_2x) >> 1 & ~1) + t0`!!
    c_h = int(round(float(np.mean(2*(ideal_C + sh) - 3*H_2x)) / 3.0))
    val = 3 * (H_2x + c_h)
    return ((val >> 2) << 1) + t0

# Test ALL clean variants!
tabs = {
    "3x_ideal_W10":            mk_3x_w10(np.rint(ideal_C / 3.0).astype(np.int64)),
    "3x_ideal_W11_ghost":      mk_3x_w11(np.rint(2 * ideal_C / 3.0).astype(np.int64)),
    "3x_W10_w12_cub4_s13h":    mk_3x_w10(w12 + cub4_H - (s13 >> 1)),
    "3x_W10_w12_cub3_s13h":    mk_3x_w10(w12 + cub3_H - (s13 >> 1)),
    "3x_W11_w13_cub3_NOs14":   mk_3x_w11(w13 + cub3_H2x),
    "3x_W11_w13_cub4_NOs14":   mk_3x_w11(w13 + cub4_H2x),
    "3x_W11_w13_cub3_s14h":    mk_3x_w11(w13 + cub3_H2x - (s14 >> 1)),
    "3x_W11_w13_cub4_s14h":    mk_3x_w11(w13 + cub4_H2x - (s14 >> 1)),
    "3x_W11_w13_cub4_r3":      mk_3x_w11(w13 + cub4_H2x - (r_l[0] + r_l[1] + r_l[2])),
    "3x_W11_w13_cub4_s14h_sh1":mk_3x_w11(w13 + cub4_H2x - (s14 >> 1), sh=1.2),
    "3x_W11_w13_cub3_s14h_sh1":mk_3x_w11(w13 + cub3_H2x - (s14 >> 1), sh=1.2),
}
# Also test `3 * H_44` directly!
tabs["3x_literal_H44"] = 3 * H44

# Cap C[2036] <= 3056 if needed via single bucket tweak? Check C[2036] first!
for nm, C in tabs.items():
    e = C - ideal_C
    P_all = np.arange(-262144, 262144, dtype=np.int64)
    U_all = 2 * P_all + C[(P_all >> 7) + 2048]
    coll = len(U_all) - len(np.unique(U_all))
    print(f"  {nm:26s}: err=[{e.min():+5.2f},{e.max():+5.2f}] rms={np.sqrt(np.mean(e**2)):.2f} C2036={C[2036+2048]} coll={coll}", flush=True)

k_all = np.empty(N, np.int8); q_all = np.empty(N, np.int16)
p_r0 = np.empty(N, np.int32); p_r7 = np.empty(N, np.int32)
tr_val = np.empty(N, np.uint64); tr_tol = np.empty(N, np.int64)
for i in range(0, N, BS):
    sl = slice(i, min(i + BS, N))
    x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
    k, _, q, dr = num44.M.norm_root(x)
    d = 2 * q + 1
    a0, _ = a38.div(d, 7, dr, 5, 18, 5, 0, 0); p0, _ = a38.div(d, 7, ~a0, 8, 18, 2, 0, 3)
    a7, _ = a38.div(d, 7, dr, 5, 18, 5, 0, 7); p7, _ = a38.div(d, 7, ~a7, 8, 18, 2, 0, 3)
    k_all[sl] = k; q_all[sl] = q; p_r0[sl] = p0; p_r7[sl] = p7
    tv, tt = num44.reference(x)
    tr_val[sl] = tv; tr_tol[sl] = tt

print("\n=== FULL 3.13M LP OF `3 × #44 FIVE` (DD7 r1=0 & r1=7, f2=2, r2=3, CODE=0123) ===", flush=True)
for nm, C_tab in tabs.items():
    for r1, p_all in [(0, p_r0), (7, p_r7)]:
        mask = np.empty(N, np.int64); err = np.empty(N, np.int64); ov = 0
        for i in range(0, N, BS):
            sl = slice(i, min(i + BS, N))
            x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
            k = k_all[sl].astype(np.int64); q = q_all[sl].astype(np.int64)
            p = p_all[sl].astype(np.int64) ^ CODE[np.maximum(0, k - 7)]
            u = 2 * p + C_tab[(p >> 7) + 2048]
            ov += int(np.sum((u[3 if i==0 else 0:] >= 524288) | (u[3 if i==0 else 0:] < -524288)))
            u = np.clip(u, -524288, 524287)
            y, _ = num44.main(q, u)
            w = observable(y, np.where(x <= 3, 8, k))
            mask[sl] = w & ((1 << 33) - 1)
            err[sl] = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - tr_val[sl]).view(np.int64)
        err[:3] = 0
        fitres = solve(mask, err, tr_tol, 33, bound=1e13)
        m = int(fitres['fit']['margin'])
        crot = price_rot(33, m, baseT=2)
        print(f"  {nm:26s} r1={r1} | ov={ov} bad={fitres['fit']['bad']:7d} margin={m:12d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)
        if r1 == 0 and m <= 0:
            break
